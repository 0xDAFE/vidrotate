mod detector;
mod download;
mod metadata;
mod model;
mod video;

use anyhow::Result;
use clap::Parser;
use detector::{detect_video_orientation, DetectionOutcome, DetectorConfig};
use download::resolve_model_path;
use metadata::{probe_existing_metadata, ExistingMetadata, MetadataSource};
use model::OrientationModel;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

/// Detect clockwise rotation (0, 90, 180, 270) needed to orient a video upright.
///
/// Metadata-aware by default: inspects embedded container rotation and sidecar `.xmp` files
/// and only prints an absolute target angle when the detected orientation differs from the
/// file's existing metadata (preventing unnecessary file rewrites in downstream tools).
///
/// Single video (prints bare degree integer when a change is needed, exits 3 if already correct):
///   if rot=$(vidrotate clip.mp4); then exiftool -Rotation="$rot" -overwrite_original clip.mp4; fi
///
/// Multiple videos (loads the ONNX model once, prints `<degrees>\t<path>` only for files needing updates):
///   vidrotate *.mp4 *.mov | while IFS=$'\t' read -r rot file; do
///     exiftool -Rotation="$rot" -overwrite_original "$file"
///   done
///
/// Exit codes:
///   0 - Confident orientation detected (and change needed in single-file mode, or batch succeeded)
///   1 - Runtime or usage error
///   2 - One or more videos had ambiguous / low-confidence orientation
///   3 - Single-file mode only: video is already correctly oriented (no change needed)
#[derive(Parser, Debug)]
#[command(name = "vidrotate", version, about)]
struct Cli {
    /// One or more video files to inspect
    #[arg(required = true)]
    videos: Vec<PathBuf>,

    /// Path to the ONNX orientation model file
    #[arg(short, long, env = "VIDROTATE_MODEL")]
    model: Option<PathBuf>,

    /// Do not download the ONNX model automatically if missing from cache
    #[arg(long)]
    no_download: bool,

    /// Output rotation for all confident videos, including already-correct ones
    #[arg(short = 'a', long)]
    all: bool,

    /// Skip visual ONNX inference for videos that already have explicit rotation metadata
    /// (non-zero container rotation or sidecar .xmp orientation)
    #[arg(long)]
    trust_metadata: bool,

    /// Initial number of keyframes to sample before checking confidence
    #[arg(long, default_value_t = 5)]
    initial_frames: usize,

    /// Maximum number of keyframes to sample on uncertain videos
    #[arg(long, default_value_t = 25)]
    max_frames: usize,

    /// Minimum pooled probability required for a confident result (model uses 0.1 label smoothing, ceiling ~0.925; 4/5 confident frames yield ~0.745)
    #[arg(short, long, default_value_t = 0.70)]
    confidence: f32,

    /// Minimum fraction of sampled frames that must agree on the winning orientation
    #[arg(long, default_value_t = 0.80)]
    agreement: f32,

    /// Parallel inference worker threads (defaults to min(cores, 4); use 1 for lowest RAM)
    #[arg(short = 'j', long)]
    jobs: Option<usize>,

    /// Disable 4-way Test-Time Augmentation fallback on uncertain videos
    #[arg(long)]
    no_tta: bool,

    /// Output best guess with exit code 0 even when below confidence threshold
    #[arg(short, long)]
    force: bool,

    /// Output structured JSON instead of bare degree integers
    #[arg(long)]
    json: bool,

    /// Print per-frame diagnostics and timing to stderr
    #[arg(short, long)]
    verbose: bool,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("vidrotate: error: {:#}", err);
            ExitCode::from(1)
        }
    }
}

fn run(cli: Cli) -> Result<ExitCode> {
    let t_start = Instant::now();

    for v in &cli.videos {
        if !v.exists() {
            anyhow::bail!("video file not found: {}", v.display());
        }
    }

    let default_jobs = std::thread::available_parallelism()
        .map(|n| n.get().min(4))
        .unwrap_or(2);
    let jobs = cli.jobs.unwrap_or(default_jobs).max(1);

    let cfg = DetectorConfig {
        initial_frames: cli.initial_frames.max(1),
        max_frames: cli.max_frames.max(cli.initial_frames.max(1)),
        confidence_threshold: cli.confidence.clamp(0.0, 1.0),
        agreement_threshold: cli.agreement.clamp(0.0, 1.0),
        enable_tta: !cli.no_tta,
        jobs,
        verbose: cli.verbose,
    };

    // Lazy-loaded so `--trust-metadata` avoids model loading when all files are already tagged.
    let mut loaded_model: Option<OrientationModel> = None;

    let multi = cli.videos.len() > 1;
    let mut any_ambiguous = false;
    let mut single_unchanged = false;

    for video in &cli.videos {
        let t_vid = Instant::now();
        let existing = probe_existing_metadata(video)?;

        if cli.verbose {
            match &existing.source {
                MetadataSource::None => {
                    eprintln!(
                        "vidrotate: {} existing metadata: none (0°)",
                        video.display()
                    );
                }
                MetadataSource::Container => {
                    eprintln!(
                        "vidrotate: {} existing metadata: {}° (container)",
                        video.display(),
                        existing.rotation_degrees
                    );
                }
                MetadataSource::SidecarXmp(p) => {
                    eprintln!(
                        "vidrotate: {} existing metadata: {}° (xmp: {})",
                        video.display(),
                        existing.rotation_degrees,
                        p.display()
                    );
                }
            }
        }

        let (outcome, skipped_inference) = if cli.trust_metadata && existing.has_explicit_metadata()
        {
            (trusted_outcome(existing.rotation_degrees), true)
        } else {
            let model = ensure_model_loaded(
                &mut loaded_model,
                cli.model.as_deref(),
                !cli.no_download,
                cli.verbose,
            )?;
            (detect_video_orientation(video, model, &cfg)?, false)
        };

        let needs_change = outcome.rotation_degrees != existing.rotation_degrees;

        if cli.verbose {
            eprintln!(
                "vidrotate: {} -> {}° (existing={}°, needs_change={}, skipped_inference={}) confidence={:.3} agreement={:.0}% frames={} tta={} time={:.0} ms",
                video.display(),
                outcome.rotation_degrees,
                existing.rotation_degrees,
                needs_change,
                skipped_inference,
                outcome.confidence,
                outcome.agreement * 100.0,
                outcome.frames_used,
                outcome.tta_used,
                t_vid.elapsed().as_secs_f64() * 1000.0
            );
        }

        if !outcome.confident && !cli.force {
            any_ambiguous = true;
            eprintln!(
                "vidrotate: ambiguous orientation for {} (best={}°, existing={}°, confidence={:.3}, agreement={:.0}%, frames={})",
                video.display(),
                outcome.rotation_degrees,
                existing.rotation_degrees,
                outcome.confidence,
                outcome.agreement * 100.0,
                outcome.frames_used
            );
            if cli.json {
                print_json(video, &outcome, &existing, needs_change, skipped_inference);
            }
            continue;
        }

        if !needs_change && !cli.all {
            if !multi {
                single_unchanged = true;
            }
            if cli.json {
                print_json(video, &outcome, &existing, needs_change, skipped_inference);
            }
            continue;
        }

        if cli.json {
            print_json(video, &outcome, &existing, needs_change, skipped_inference);
        } else if multi {
            println!("{}\t{}", outcome.rotation_degrees, video.display());
        } else {
            println!("{}", outcome.rotation_degrees);
        }
    }

    if cli.verbose && multi {
        eprintln!(
            "vidrotate: processed {} videos in {:.0} ms",
            cli.videos.len(),
            t_start.elapsed().as_secs_f64() * 1000.0
        );
    }

    if any_ambiguous {
        Ok(ExitCode::from(2))
    } else if single_unchanged {
        Ok(ExitCode::from(3))
    } else {
        Ok(ExitCode::SUCCESS)
    }
}

fn ensure_model_loaded<'a>(
    slot: &'a mut Option<OrientationModel>,
    explicit_model: Option<&Path>,
    allow_download: bool,
    verbose: bool,
) -> Result<&'a OrientationModel> {
    if slot.is_none() {
        let model_path = resolve_model_path(explicit_model, allow_download, verbose)?;
        let t_load = Instant::now();
        let model = OrientationModel::load(&model_path)?;
        if verbose {
            eprintln!(
                "vidrotate: loaded ONNX model {} in {:.0} ms",
                model_path.display(),
                t_load.elapsed().as_secs_f64() * 1000.0
            );
        }
        *slot = Some(model);
    }
    Ok(slot.as_ref().expect("model initialized"))
}

fn trusted_outcome(rotation_degrees: u16) -> DetectionOutcome {
    let mut probs = [0.0f32; 4];
    let idx = ((rotation_degrees / 90) % 4) as usize;
    probs[idx] = 1.0;
    DetectionOutcome {
        rotation_degrees,
        confidence: 1.0,
        agreement: 1.0,
        frames_used: 0,
        tta_used: false,
        confident: true,
        pooled_probs: probs,
    }
}

fn print_json(
    video: &Path,
    o: &DetectionOutcome,
    existing: &ExistingMetadata,
    needs_change: bool,
    skipped_inference: bool,
) {
    let escaped = video
        .to_string_lossy()
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
    println!(
        "{{\"file\":\"{}\",\"rotation\":{},\"existing_rotation\":{},\"metadata_source\":\"{}\",\"needs_change\":{},\"skipped_inference\":{},\"confidence\":{:.4},\"agreement\":{:.4},\"frames_used\":{},\"tta_used\":{},\"confident\":{},\"probs\":[{:.4},{:.4},{:.4},{:.4}]}}",
        escaped,
        o.rotation_degrees,
        existing.rotation_degrees,
        existing.source.as_str(),
        needs_change,
        skipped_inference,
        o.confidence,
        o.agreement,
        o.frames_used,
        o.tta_used,
        o.confident,
        o.pooled_probs[0],
        o.pooled_probs[1],
        o.pooled_probs[2],
        o.pooled_probs[3]
    );
}
