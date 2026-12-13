use crate::model::{IMG_SIZE, RGB_FRAME_BYTES};
use anyhow::{bail, Context, Result};
use std::path::Path;
use std::process::{Command, Stdio};

#[derive(Debug, Clone)]
pub struct SampledFrame {
    pub timestamp: f64,
    pub rgb: Vec<u8>,
    pub quality: FrameQuality,
    pub fingerprint: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct FrameQuality {
    pub mean_luma: f32,
    pub std_luma: f32,
    pub sharpness: f32,
}

impl FrameQuality {
    /// Reject nearly solid black, blown-out white, or completely flat frames.
    pub fn is_usable(&self) -> bool {
        self.mean_luma >= 8.0 && self.mean_luma <= 248.0 && self.std_luma >= 6.0
    }
}

/// Probe video duration in seconds via `ffprobe`. Returns `None` if unavailable.
pub fn probe_duration(video_path: &Path) -> Result<Option<f64>> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(video_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .context("failed to execute `ffprobe` (is ffmpeg installed and in PATH?)")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("ffprobe failed: {}", stderr.trim());
    }

    let text = String::from_utf8_lossy(&output.stdout);
    if let Ok(dur) = text.trim().parse::<f64>() {
        if dur.is_finite() && dur > 0.0 {
            return Ok(Some(dur));
        }
    }

    // Fallback: try first video stream duration
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(video_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output();

    if let Ok(out) = output {
        let text = String::from_utf8_lossy(&out.stdout);
        if let Ok(dur) = text.trim().parse::<f64>() {
            if dur.is_finite() && dur > 0.0 {
                return Ok(Some(dur));
            }
        }
    }

    Ok(None)
}

/// Generate a stratified Van der Corput sequence of timestamps inside [start, end],
/// so each progressive batch fills gaps evenly across the clip without repeating.
pub fn generate_candidate_timestamps(duration: f64, count: usize) -> Vec<f64> {
    if duration <= 0.1 || count == 0 {
        return vec![0.0];
    }

    // Skip first/last 8% on clips >= 3s to avoid pocket/fade/black frames
    let (start, end) = if duration >= 3.0 {
        (duration * 0.08, duration * 0.92)
    } else {
        (0.0, (duration - 0.05).max(0.0))
    };

    let span = (end - start).max(0.0);
    let mut out = Vec::with_capacity(count);
    for i in 1..=count {
        let u = van_der_corput_base2(i);
        out.push(start + u * span);
    }
    out
}

fn van_der_corput_base2(mut n: usize) -> f64 {
    let mut f = 0.5;
    let mut r = 0.0;
    while n > 0 {
        if (n & 1) == 1 {
            r += f;
        }
        n >>= 1;
        f *= 0.5;
    }
    r
}

/// Extract a single 384x384 RGB24 frame near `timestamp` directly to memory (zero disk I/O).
/// Uses `-noautorotate` so embedded container rotation does not distort raw sensor orientation.
/// When `keyframe_only` is true, tries `-skip_frame nokey` first and falls back to exact fast seek
/// if no keyframe exists after `timestamp`.
pub fn extract_frame_at(
    video_path: &Path,
    timestamp: f64,
    keyframe_only: bool,
) -> Result<Option<SampledFrame>> {
    if keyframe_only {
        if let Some(rgb) = run_ffmpeg_single_frame(video_path, timestamp, true)? {
            return Ok(Some(build_frame(timestamp, rgb)));
        }
    }
    if let Some(rgb) = run_ffmpeg_single_frame(video_path, timestamp, false)? {
        return Ok(Some(build_frame(timestamp, rgb)));
    }
    Ok(None)
}

fn run_ffmpeg_single_frame(
    video_path: &Path,
    timestamp: f64,
    keyframe_only: bool,
) -> Result<Option<Vec<u8>>> {
    let ts_str = format!("{:.3}", timestamp.max(0.0));
    let resize_dim = IMG_SIZE + 32; // Matches training/eval pipeline: Resize(416, 416) + CenterCrop(384)
    let vf = format!(
        "scale={0}:{0}:flags=bilinear,crop={1}:{1}",
        resize_dim, IMG_SIZE
    );

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error", "-noautorotate"]);
    cmd.args(["-ss", &ts_str]);
    if keyframe_only {
        cmd.args(["-skip_frame", "nokey"]);
    }
    cmd.arg("-i").arg(video_path);
    cmd.args([
        "-map",
        "0:v:0",
        "-frames:v",
        "1",
        "-vf",
        &vf,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]);
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let output = cmd
        .output()
        .context("failed to execute `ffmpeg` (is ffmpeg installed and in PATH?)")?;

    if output.stdout.len() >= RGB_FRAME_BYTES {
        let mut buf = output.stdout;
        buf.truncate(RGB_FRAME_BYTES);
        return Ok(Some(buf));
    }

    if !output.status.success() && !keyframe_only {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if !stderr.trim().is_empty() {
            bail!("ffmpeg frame extraction failed: {}", stderr.trim());
        }
    }

    Ok(None)
}

fn build_frame(timestamp: f64, rgb: Vec<u8>) -> SampledFrame {
    let quality = compute_frame_quality(&rgb);
    let fingerprint = compute_dhash(&rgb);
    SampledFrame {
        timestamp,
        rgb,
        quality,
        fingerprint,
    }
}

/// Fast luma statistics + Laplacian variance sharpness estimate on a strided grid (<0.2 ms).
fn compute_frame_quality(rgb: &[u8]) -> FrameQuality {
    let n = IMG_SIZE;
    let step = 4; // Sample 96x96 grid for speed
    let mut count = 0.0f64;
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut lap_sum_sq = 0.0f64;
    let mut lap_count = 0.0f64;

    let luma_at = |x: usize, y: usize| -> f64 {
        let idx = (y * n + x) * 3;
        0.299 * rgb[idx] as f64 + 0.587 * rgb[idx + 1] as f64 + 0.114 * rgb[idx + 2] as f64
    };

    for y in (step..n - step).step_by(step) {
        for x in (step..n - step).step_by(step) {
            let c = luma_at(x, y);
            sum += c;
            sum_sq += c * c;
            count += 1.0;

            let lap =
                4.0 * c - luma_at(x - 1, y) - luma_at(x + 1, y) - luma_at(x, y - 1) - luma_at(x, y + 1);
            lap_sum_sq += lap * lap;
            lap_count += 1.0;
        }
    }

    let mean = if count > 0.0 { sum / count } else { 0.0 };
    let var = if count > 0.0 {
        (sum_sq / count - mean * mean).max(0.0)
    } else {
        0.0
    };
    let sharpness = if lap_count > 0.0 {
        (lap_sum_sq / lap_count).sqrt()
    } else {
        0.0
    };

    FrameQuality {
        mean_luma: mean as f32,
        std_luma: var.sqrt() as f32,
        sharpness: sharpness as f32,
    }
}

/// 64-bit difference hash (dHash) over an 8x9 luma grid to detect duplicate frames
/// (e.g., when multiple seeks land on the same keyframe in a short clip).
fn compute_dhash(rgb: &[u8]) -> u64 {
    let n = IMG_SIZE;
    let mut hash = 0u64;
    let mut bit = 0u32;

    let luma_at = |gx: usize, gy: usize| -> u32 {
        let x = (gx * n) / 9 + n / 18;
        let y = (gy * n) / 8 + n / 16;
        let idx = (y * n + x) * 3;
        (rgb[idx] as u32 * 77 + rgb[idx + 1] as u32 * 150 + rgb[idx + 2] as u32 * 29) >> 8
    };

    for gy in 0..8 {
        for gx in 0..8 {
            if luma_at(gx, gy) > luma_at(gx + 1, gy) {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_van_der_corput_stratified() {
        let ts = generate_candidate_timestamps(100.0, 5);
        assert_eq!(ts.len(), 5);
        // Should stay inside [8.0, 92.0] and start at the midpoint (50.0)
        assert!((ts[0] - 50.0).abs() < 1e-6);
        for &t in &ts {
            assert!((8.0..=92.0).contains(&t));
        }
    }
}
