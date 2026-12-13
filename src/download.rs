use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};
use std::env;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

pub const MODEL_FILENAME: &str = "orientation_model_v2_0.9882.onnx";
pub const MODEL_URL: &str =
    "https://huggingface.co/DuarteBarbosa/deep-image-orientation-detection/resolve/main/orientation_model_v2_0.9882.onnx";
pub const MODEL_SHA256: &str = "cffe911c1dff47fbfbbd90110aaab9c07134645c460d35b3ae8832079bea91ba";

/// Determine default XDG cache path for the ONNX model.
pub fn default_model_path() -> PathBuf {
    if let Ok(xdg) = env::var("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("vidrotate").join(MODEL_FILENAME);
        }
    }
    if let Ok(home) = env::var("HOME") {
        if !home.is_empty() {
            return PathBuf::from(home)
                .join(".cache")
                .join("vidrotate")
                .join(MODEL_FILENAME);
        }
    }
    PathBuf::from(MODEL_FILENAME)
}

/// Resolve the ONNX model path, downloading from HuggingFace if missing and allowed.
pub fn resolve_model_path(
    explicit_path: Option<&Path>,
    allow_download: bool,
    verbose: bool,
) -> Result<PathBuf> {
    if let Some(p) = explicit_path {
        if !p.exists() {
            bail!("specified ONNX model does not exist: {}", p.display());
        }
        return Ok(p.to_path_buf());
    }

    // Check local directory first as a convenience
    let local = PathBuf::from(MODEL_FILENAME);
    if local.exists() {
        return Ok(local);
    }

    let cache_path = default_model_path();
    if cache_path.exists() {
        return Ok(cache_path);
    }

    if !allow_download {
        bail!(
            "ONNX model not found at {} (and --no-download was set). Download from:\n  {}",
            cache_path.display(),
            MODEL_URL
        );
    }

    download_model(&cache_path, verbose)?;
    Ok(cache_path)
}

fn download_model(dest: &Path, verbose: bool) -> Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create cache directory {}", parent.display()))?;
    }

    eprintln!(
        "vidrotate: downloading ONNX model to {} ...",
        dest.display()
    );

    let resp = ureq::get(MODEL_URL)
        .call()
        .with_context(|| format!("failed to download ONNX model from {}", MODEL_URL))?;

    let tmp_path = dest.with_extension("onnx.part");
    let mut reader = resp.into_reader();
    let mut file = File::create(&tmp_path)
        .with_context(|| format!("failed to create {}", tmp_path.display()))?;

    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total: u64 = 0;

    loop {
        let n = reader
            .read(&mut buf)
            .context("error reading model stream")?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])
            .context("error writing model file")?;
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    file.flush()?;
    drop(file);

    let digest = format!("{:x}", hasher.finalize());
    if digest != MODEL_SHA256 {
        let _ = fs::remove_file(&tmp_path);
        bail!(
            "SHA-256 mismatch for downloaded ONNX model!\n  expected: {}\n  got:      {}",
            MODEL_SHA256,
            digest
        );
    }

    fs::rename(&tmp_path, dest).with_context(|| {
        format!(
            "failed to move {} to {}",
            tmp_path.display(),
            dest.display()
        )
    })?;

    if verbose {
        eprintln!(
            "vidrotate: downloaded {:.1} MB (sha256 verified)",
            total as f64 / (1024.0 * 1024.0)
        );
    } else {
        let _ = io::stderr().flush();
    }

    Ok(())
}
