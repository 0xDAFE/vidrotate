use anyhow::{bail, Context, Result};
use std::path::Path;
use tract_onnx::prelude::*;

pub const IMG_SIZE: usize = 384;
pub const RGB_FRAME_BYTES: usize = IMG_SIZE * IMG_SIZE * 3;

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Degrees of clockwise rotation needed for each model output class index.
/// Class 0 -> 0°, Class 1 -> 90° CW, Class 2 -> 180°, Class 3 -> 270° CW (90° CCW).
/// Verified empirically against the HuggingFace DuarteBarbosa/deep-image-orientation-detection ONNX model.
pub const CLASS_TO_CW_DEGREES: [u16; 4] = [0, 90, 180, 270];

type RunnableOrientationModel = std::sync::Arc<TypedRunnableModel>;

pub struct OrientationModel {
    plan: RunnableOrientationModel,
}

impl OrientationModel {
    pub fn load(onnx_path: &Path) -> Result<Self> {
        let model = tract_onnx::onnx()
            .model_for_path(onnx_path)
            .with_context(|| format!("failed to parse ONNX model at {}", onnx_path.display()))?
            .with_input_fact(
                0,
                InferenceFact::dt_shape(f32::datum_type(), tvec!(1, 3, IMG_SIZE, IMG_SIZE)),
            )
            .context("failed to set ONNX input shape [1, 3, 384, 384]")?
            .into_optimized()
            .context("failed to optimize ONNX graph in tract")?
            .into_runnable()
            .context("failed to build runnable ONNX execution plan")?;

        Ok(Self { plan: model })
    }

    /// Predict softmax probabilities [p_0, p_90, p_180, p_270] for a 384x384 RGB24 frame.
    pub fn predict_rgb(&self, rgb: &[u8]) -> Result<[f32; 4]> {
        if rgb.len() != RGB_FRAME_BYTES {
            bail!(
                "expected {} bytes for {}x{} RGB24 frame, got {}",
                RGB_FRAME_BYTES,
                IMG_SIZE,
                IMG_SIZE,
                rgb.len()
            );
        }

        let tensor = rgb_to_nchw_tensor(rgb);
        let outputs = self
            .plan
            .run(tvec!(tensor.into()))
            .context("ONNX inference failed")?;

        let logits = outputs[0]
            .to_plain_array_view::<f32>()
            .context("unexpected ONNX output tensor type")?;

        let slice = logits
            .as_slice()
            .context("ONNX output tensor is not contiguous")?;
        if slice.len() < 4 {
            bail!("expected 4 output logits, got {}", slice.len());
        }

        Ok(softmax4([slice[0], slice[1], slice[2], slice[3]]))
    }

    /// 4-way Test-Time Augmentation: run the frame at 0°, 90°, 180°, 270° CW
    /// and average the un-rotated probability distributions.
    pub fn predict_rgb_tta(&self, rgb: &[u8]) -> Result<[f32; 4]> {
        let mut accum = [0.0f32; 4];
        let mut rotated = vec![0u8; RGB_FRAME_BYTES];

        for k in 0..4usize {
            let probs = if k == 0 {
                self.predict_rgb(rgb)?
            } else {
                rotate_rgb_cw(rgb, &mut rotated, k);
                self.predict_rgb(&rotated)?
            };

            // If original needs c*90° CW, after rotating input by k*90° CW
            // the rotated input needs c' = (c - k) mod 4, so c = (c' + k) mod 4.
            for (c_prime, &p) in probs.iter().enumerate() {
                accum[(c_prime + k) % 4] += p * 0.25;
            }
        }

        Ok(accum)
    }
}

/// Convert packed HWC RGB24 [u8] into ImageNet-normalized NCHW [1, 3, 384, 384] f32 Tensor.
fn rgb_to_nchw_tensor(rgb: &[u8]) -> Tensor {
    let plane = IMG_SIZE * IMG_SIZE;
    let mut data = vec![0.0f32; 3 * plane];
    let (r_plane, gb) = data.split_at_mut(plane);
    let (g_plane, b_plane) = gb.split_at_mut(plane);

    let inv_255 = 1.0f32 / 255.0;
    let r_scale = inv_255 / IMAGENET_STD[0];
    let g_scale = inv_255 / IMAGENET_STD[1];
    let b_scale = inv_255 / IMAGENET_STD[2];
    let r_bias = -IMAGENET_MEAN[0] / IMAGENET_STD[0];
    let g_bias = -IMAGENET_MEAN[1] / IMAGENET_STD[1];
    let b_bias = -IMAGENET_MEAN[2] / IMAGENET_STD[2];

    for (i, px) in rgb.chunks_exact(3).enumerate() {
        r_plane[i] = px[0] as f32 * r_scale + r_bias;
        g_plane[i] = px[1] as f32 * g_scale + g_bias;
        b_plane[i] = px[2] as f32 * b_scale + b_bias;
    }

    Tensor::from_shape(&[1, 3, IMG_SIZE, IMG_SIZE], &data)
        .expect("static shape matches buffer length")
}

/// Rotate a square IMG_SIZE x IMG_SIZE RGB24 buffer by `quarter_turns_cw` (1=90°, 2=180°, 3=270° CW).
pub fn rotate_rgb_cw(src: &[u8], dst: &mut [u8], quarter_turns_cw: usize) {
    let n = IMG_SIZE;
    let k = quarter_turns_cw % 4;
    if k == 0 {
        dst.copy_from_slice(src);
        return;
    }

    for y in 0..n {
        for x in 0..n {
            let (nx, ny) = match k {
                1 => (n - 1 - y, x),
                2 => (n - 1 - x, n - 1 - y),
                3 => (y, n - 1 - x),
                _ => unreachable!(),
            };
            let s = (y * n + x) * 3;
            let d = (ny * n + nx) * 3;
            dst[d] = src[s];
            dst[d + 1] = src[s + 1];
            dst[d + 2] = src[s + 2];
        }
    }
}

pub fn softmax4(logits: [f32; 4]) -> [f32; 4] {
    let max_v = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let mut exps = [0.0f32; 4];
    let mut sum = 0.0f32;
    for i in 0..4 {
        exps[i] = (logits[i] - max_v).exp();
        sum += exps[i];
    }
    if sum > 0.0 {
        for e in &mut exps {
            *e /= sum;
        }
    }
    exps
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_softmax4() {
        let p = softmax4([0.0, 0.0, 0.0, 0.0]);
        for v in p {
            assert!((v - 0.25).abs() < 1e-6);
        }
        let p2 = softmax4([10.0, 0.0, 0.0, 0.0]);
        assert!(p2[0] > 0.999);
    }

    #[test]
    fn test_rotate_rgb_cw_roundtrip() {
        let mut img = vec![0u8; RGB_FRAME_BYTES];
        // Mark top-left pixel (0, 0) uniquely
        img[0] = 11;
        img[1] = 22;
        img[2] = 33;

        let mut rot90 = vec![0u8; RGB_FRAME_BYTES];
        rotate_rgb_cw(&img, &mut rot90, 1);
        // Should be at top-right (IMG_SIZE - 1, 0)
        let idx = (IMG_SIZE - 1) * 3;
        assert_eq!(&rot90[idx..idx + 3], &[11, 22, 33]);

        // Rotate 270 CW (90 CCW) back to original
        let mut back = vec![0u8; RGB_FRAME_BYTES];
        rotate_rgb_cw(&rot90, &mut back, 3);
        assert_eq!(&back[0..3], &[11, 22, 33]);
    }
}
