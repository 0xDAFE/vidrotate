mod detector;
mod download;
mod model;
mod video;

use anyhow::Result;
use clap::Parser;
use detector::{detect_video_orientation, DetectionOutcome, DetectorConfig};
use download::resolve_model_path;
use model::OrientationModel;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

/// Detect clockwise rotation (0, 90, 180, 270) needed to orient a video upright.
///
/// For a single video, prints only the degree integer to stdout for direct UNIX piping:
///   exiftool -Rotation=$(vidrotate clip.mp4) clip.mp4
///
/// For multiple videos, loads the ONNX model once and prints `<degrees>\t<path>` per file.
///
/// Exit codes:
///   0 - Confident orientation detected for all inputs
///   1 - Runtime or usage error
///   2 - One or more videos had ambiguous / low-confidence orientation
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

    let model_path = resolve_model_path(cli.model.as_deref(), !cli.no_download, cli.verbose)?;

    let t_load = Instant::now();
    let model = OrientationModel::load(&model_path)?;
    if cli.verbose {
        eprintln!(
            "vidrotate: loaded ONNX model {} in {:.0} ms",
            model_path.display(),
            t_load.elapsed().as_secs_f64() * 1000.0
        );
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

    let multi = cli.videos.len() > 1;
    let mut any_ambiguous = false;

    for video in &cli.videos {
        let t_vid = Instant::now();
        let outcome = detect_video_orientation(video, &model, &cfg)?;

        if cli.verbose {
            eprintln!(
                "vidrotate: {} -> {}° confidence={:.3} agreement={:.0}% frames={} tta={} time={:.0} ms",
                video.display(),
                outcome.rotation_degrees,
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
                "vidrotate: ambiguous orientation for {} (best={}°, confidence={:.3}, agreement={:.0}%, frames={})",
                video.display(),
                outcome.rotation_degrees,
                outcome.confidence,
                outcome.agreement * 100.0,
                outcome.frames_used
            );
            if cli.json {
                print_json(video, &outcome);
            }
            continue;
        }

        if cli.json {
            print_json(video, &outcome);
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
    } else {
        Ok(ExitCode::SUCCESS)
    }
}

fn print_json(video: &Path, o: &DetectionOutcome) {
    let escaped = video
        .to_string_lossy()
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
    println!(
        "{{\"file\":\"{}\",\"rotation\":{},\"confidence\":{:.4},\"agreement\":{:.4},\"frames_used\":{},\"tta_used\":{},\"confident\":{},\"probs\":[{:.4},{:.4},{:.4},{:.4}]}}",
        escaped,
        o.rotation_degrees,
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
