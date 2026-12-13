use crate::model::{OrientationModel, CLASS_TO_CW_DEGREES};
use crate::video::{extract_frame_at, generate_candidate_timestamps, probe_duration, SampledFrame};
use anyhow::{bail, Result};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug, Clone)]
pub struct DetectorConfig {
    pub initial_frames: usize,
    pub max_frames: usize,
    pub confidence_threshold: f32,
    pub agreement_threshold: f32,
    pub enable_tta: bool,
    pub jobs: usize,
    pub verbose: bool,
}

#[derive(Debug, Clone)]
pub struct DetectionOutcome {
    pub rotation_degrees: u16,
    pub confidence: f32,
    pub agreement: f32,
    pub frames_used: usize,
    pub tta_used: bool,
    pub confident: bool,
    pub pooled_probs: [f32; 4],
}

struct EvaluatedFrame {
    frame: SampledFrame,
    probs: [f32; 4],
    weight: f32,
}

pub fn detect_video_orientation(
    video_path: &Path,
    model: &OrientationModel,
    cfg: &DetectorConfig,
) -> Result<DetectionOutcome> {
    let duration = probe_duration(video_path)?.unwrap_or(0.0);
    if cfg.verbose {
        eprintln!(
            "vidrotate: probing {} (duration: {:.2}s)",
            video_path.display(),
            duration
        );
    }

    // Oversample candidate timestamps so we still hit max_frames if some frames are dark/flat
    let candidate_cap = (cfg.max_frames * 3).max(15);
    let candidates = generate_candidate_timestamps(duration, candidate_cap);

    let mut evaluated: Vec<EvaluatedFrame> = Vec::with_capacity(cfg.max_frames);
    let mut fallback_frames: Vec<SampledFrame> = Vec::new();
    let mut seen_hashes: Vec<u64> = Vec::new();
    let mut cand_idx = 0usize;
    let mut keyframe_only = true;
    let mut keyframe_dup_streak = 0usize;

    // Progressive batch targets: e.g. 5 -> 10 -> 20 -> max_frames
    let batch_targets = build_batch_schedule(cfg.initial_frames, cfg.max_frames);

    for target_count in batch_targets {
        let mut batch_frames: Vec<SampledFrame> = Vec::new();
        let needed = target_count.saturating_sub(evaluated.len());

        while batch_frames.len() < needed && cand_idx < candidates.len() {
            let ts = candidates[cand_idx];
            cand_idx += 1;

            let mut frame_opt = extract_frame_at(video_path, ts, keyframe_only)?;

            // On long-GOP videos, keyframe-only seeking may repeatedly land on the same I-frame.
            // If so, immediately fall back to exact fast seek for this timestamp (and switch off
            // keyframe_only after 2 consecutive keyframe collisions).
            if let Some(ref f) = frame_opt {
                if is_duplicate(f.fingerprint, &seen_hashes) && keyframe_only {
                    keyframe_dup_streak += 1;
                    if keyframe_dup_streak >= 2 {
                        keyframe_only = false;
                        if cfg.verbose {
                            eprintln!(
                                "vidrotate:   long-GOP detected; switching to fast exact frame seek"
                            );
                        }
                    }
                    frame_opt = extract_frame_at(video_path, ts, false)?;
                } else {
                    keyframe_dup_streak = 0;
                }
            }

            let Some(frame) = frame_opt else {
                continue;
            };

            if is_duplicate(frame.fingerprint, &seen_hashes) {
                if cfg.verbose {
                    eprintln!("vidrotate:   t={:6.2}s skipped (duplicate frame)", ts);
                }
                continue;
            }
            seen_hashes.push(frame.fingerprint);

            if !frame.quality.is_usable() {
                if cfg.verbose {
                    eprintln!(
                        "vidrotate:   t={:6.2}s skipped (low quality: luma={:.1}, std={:.1})",
                        ts, frame.quality.mean_luma, frame.quality.std_luma
                    );
                }
                if fallback_frames.len() < cfg.initial_frames {
                    fallback_frames.push(frame);
                }
                continue;
            }

            batch_frames.push(frame);
        }

        if !batch_frames.is_empty() {
            let batch_probs = run_batch_inference(model, &batch_frames, cfg.jobs)?;
            for (frame, probs) in batch_frames.into_iter().zip(batch_probs.into_iter()) {
                let weight = compute_frame_weight(&frame);
                if cfg.verbose {
                    let (cls, p) = argmax4(&probs);
                    eprintln!(
                        "vidrotate:   t={:6.2}s -> {:3}° (p={:.3}, sharp={:.1}, probs=[{:.2},{:.2},{:.2},{:.2}])",
                        frame.timestamp,
                        CLASS_TO_CW_DEGREES[cls],
                        p,
                        frame.quality.sharpness,
                        probs[0],
                        probs[1],
                        probs[2],
                        probs[3]
                    );
                }
                evaluated.push(EvaluatedFrame {
                    frame,
                    probs,
                    weight,
                });
            }
        }

        if evaluated.is_empty() {
            break;
        }

        let summary = aggregate(&evaluated, cfg.confidence_threshold, cfg.agreement_threshold);
        if summary.confident {
            return Ok(summary);
        }

        if cand_idx >= candidates.len() {
            break;
        }
    }

    // If all sampled frames failed the quality gate (e.g., very dark night clip), try fallbacks
    if evaluated.is_empty() && !fallback_frames.is_empty() {
        let probs_vec = run_batch_inference(model, &fallback_frames, cfg.jobs)?;
        for (frame, probs) in fallback_frames.into_iter().zip(probs_vec.into_iter()) {
            evaluated.push(EvaluatedFrame {
                frame,
                probs,
                weight: 1.0,
            });
        }
    }

    if evaluated.is_empty() {
        bail!(
            "could not decode any video frames from {}",
            video_path.display()
        );
    }

    let mut summary = aggregate(&evaluated, cfg.confidence_threshold, cfg.agreement_threshold);

    // Escalation: if still below threshold, apply 4-way TTA on top 3 sharpest frames
    if !summary.confident && cfg.enable_tta {
        if cfg.verbose {
            eprintln!(
                "vidrotate: confidence {:.3} < {:.3} (agreement {:.0}%) after {} frames; running 4-way TTA on sharpest frames...",
                summary.confidence,
                cfg.confidence_threshold,
                summary.agreement * 100.0,
                evaluated.len()
            );
        }

        let mut indices: Vec<usize> = (0..evaluated.len()).collect();
        indices.sort_by(|&a, &b| {
            evaluated[b]
                .frame
                .quality
                .sharpness
                .total_cmp(&evaluated[a].frame.quality.sharpness)
        });

        for &idx in indices.iter().take(3) {
            let tta_probs = model.predict_rgb_tta(&evaluated[idx].frame.rgb)?;
            if cfg.verbose {
                let (cls, p) = argmax4(&tta_probs);
                eprintln!(
                    "vidrotate:   TTA t={:6.2}s -> {:3}° (p={:.3}, probs=[{:.2},{:.2},{:.2},{:.2}])",
                    evaluated[idx].frame.timestamp,
                    CLASS_TO_CW_DEGREES[cls],
                    p,
                    tta_probs[0],
                    tta_probs[1],
                    tta_probs[2],
                    tta_probs[3]
                );
            }
            evaluated[idx].probs = tta_probs;
            evaluated[idx].weight *= 1.5;
        }

        summary = aggregate(&evaluated, cfg.confidence_threshold, cfg.agreement_threshold);
        summary.tta_used = true;
    }

    Ok(summary)
}

fn is_duplicate(hash: u64, seen: &[u64]) -> bool {
    seen.iter().any(|&h| (h ^ hash).count_ones() <= 2)
}

fn run_batch_inference(
    model: &OrientationModel,
    frames: &[SampledFrame],
    jobs: usize,
) -> Result<Vec<[f32; 4]>> {
    let workers = jobs.max(1).min(frames.len().max(1));
    if workers == 1 || frames.len() <= 1 {
        let mut out = Vec::with_capacity(frames.len());
        for f in frames {
            out.push(model.predict_rgb(&f.rgb)?);
        }
        return Ok(out);
    }

    let next_idx = AtomicUsize::new(0);
    let mut results: Vec<Option<Result<[f32; 4]>>> = (0..frames.len()).map(|_| None).collect();

    std::thread::scope(|s| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                let next_idx = &next_idx;
                s.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let i = next_idx.fetch_add(1, Ordering::Relaxed);
                        if i >= frames.len() {
                            break;
                        }
                        local.push((i, model.predict_rgb(&frames[i].rgb)));
                    }
                    local
                })
            })
            .collect();

        for h in handles {
            if let Ok(items) = h.join() {
                for (i, res) in items {
                    results[i] = Some(res);
                }
            }
        }
    });

    let mut out = Vec::with_capacity(frames.len());
    for slot in results {
        let res = slot.expect("all batch items processed")?;
        out.push(res);
    }
    Ok(out)
}

fn build_batch_schedule(initial: usize, max_frames: usize) -> Vec<usize> {
    let initial = initial.max(1).min(max_frames.max(1));
    let max_frames = max_frames.max(initial);
    let mut schedule = vec![initial];
    let mut current = initial;
    while current < max_frames {
        let next = (current * 2).min(max_frames);
        if next == current {
            break;
        }
        schedule.push(next);
        current = next;
    }
    schedule
}

/// Mild sharpness weighting in [0.5, 1.5] so crisp keyframes count more than motion-blurred ones
/// without letting a single outlier dominate the pool.
fn compute_frame_weight(frame: &SampledFrame) -> f32 {
    let norm = (frame.quality.sharpness / 25.0).clamp(0.0, 1.0);
    0.5 + norm
}

fn aggregate(
    evaluated: &[EvaluatedFrame],
    confidence_threshold: f32,
    agreement_threshold: f32,
) -> DetectionOutcome {
    let mut weighted_probs = [0.0f32; 4];
    let mut weight_sum = 0.0f32;

    for ef in evaluated {
        for c in 0..4 {
            weighted_probs[c] += ef.probs[c] * ef.weight;
        }
        weight_sum += ef.weight;
    }

    if weight_sum > 0.0 {
        for p in &mut weighted_probs {
            *p /= weight_sum;
        }
    }

    let (best_cls, best_prob) = argmax4(&weighted_probs);
    let agreeing = evaluated
        .iter()
        .filter(|ef| argmax4(&ef.probs).0 == best_cls)
        .count();
    let agreement = agreeing as f32 / evaluated.len() as f32;

    let confident = best_prob >= confidence_threshold && agreement >= agreement_threshold;

    DetectionOutcome {
        rotation_degrees: CLASS_TO_CW_DEGREES[best_cls],
        confidence: best_prob,
        agreement,
        frames_used: evaluated.len(),
        tta_used: false,
        confident,
        pooled_probs: weighted_probs,
    }
}

fn argmax4(v: &[f32; 4]) -> (usize, f32) {
    let mut best_i = 0usize;
    let mut best_v = v[0];
    for (i, &val) in v.iter().enumerate().skip(1) {
        if val > best_v {
            best_v = val;
            best_i = i;
        }
    }
    (best_i, best_v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_batch_schedule() {
        assert_eq!(build_batch_schedule(5, 25), vec![5, 10, 20, 25]);
        assert_eq!(build_batch_schedule(5, 5), vec![5]);
        assert_eq!(build_batch_schedule(3, 10), vec![3, 6, 10]);
    }
}
