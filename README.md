# vidrotate

A small UNIX-style CLI tool (statically compiled Rust binary) that detects how many degrees clockwise (`0`, `90`, `180`, or `270`) a video needs to be losslessly rotated to appear upright.

It streams resized keyframes directly from `ffmpeg` into memory (zero temporary disk writes) and runs CPU inference on the ONNX export of [`DuarteBarbosa/deep-image-orientation-detection`](https://huggingface.co/DuarteBarbosa/deep-image-orientation-detection) (`orientation_model_v2_0.9882.onnx`) via pure-Rust [`tract-onnx`](https://github.com/sonos/tract) — no PyTorch, no pickle, and no shared-library runtime dependencies.

---

## Installation

### 1. Runtime Prerequisites

`vidrotate` requires `ffmpeg` and `ffprobe` in `PATH` (and `exiftool` if you want to apply lossless rotation metadata):

```bash
# Debian / Ubuntu
sudo apt-get update && sudo apt-get install -y ffmpeg libimage-exiftool-perl

# macOS (Homebrew)
brew install ffmpeg exiftool

# Arch Linux
sudo pacman -S ffmpeg perl-image-exiftool
```

### 2. Build & Install a Static Linux Binary (Recommended)

Install the Rust toolchain (via [rustup](https://rustup.rs)) and `musl-tools`, then compile a fully static binary:

```bash
# Debian / Ubuntu build dependency for musl static linking
sudo apt-get install -y musl-tools

# Add the static musl target
rustup target add x86_64-unknown-linux-musl

# Clone and build
git clone https://github.com/0xDAFE/vidrotate.git
cd vidrotate
CC_x86_64_unknown_linux_musl=musl-gcc cargo build --release --target x86_64-unknown-linux-musl

# Install to your PATH
install -m 755 target/x86_64-unknown-linux-musl/release/vidrotate ~/.local/bin/vidrotate
# Or system-wide:
# sudo install -m 755 target/x86_64-unknown-linux-musl/release/vidrotate /usr/local/bin/vidrotate
```

### Alternative: Standard Build with Cargo

If you don't need a static `musl` binary (e.g., on macOS or local glibc Linux):

```bash
cargo install --path .
```

### 3. ONNX Model Setup

On first run, `vidrotate` automatically downloads `orientation_model_v2_0.9882.onnx` (~77 MB) from HuggingFace into `$XDG_CACHE_HOME/vidrotate/` (or `~/.cache/vidrotate/`) and verifies its SHA-256 checksum.

For offline environments or explicit model management, download the ONNX file manually and pass `--model` (or set `VIDROTATE_MODEL`):

```bash
mkdir -p ~/.cache/vidrotate
curl -fSL -o ~/.cache/vidrotate/orientation_model_v2_0.9882.onnx \
  https://huggingface.co/DuarteBarbosa/deep-image-orientation-detection/resolve/main/orientation_model_v2_0.9882.onnx

# Verify or pass explicitly with --no-download
export VIDROTATE_MODEL=~/.cache/vidrotate/orientation_model_v2_0.9882.onnx
vidrotate --no-download clip.mp4
```

Model lookup order:
1. `--model <PATH>` / `VIDROTATE_MODEL`
2. `./orientation_model_v2_0.9882.onnx`
3. `$XDG_CACHE_HOME/vidrotate/orientation_model_v2_0.9882.onnx` (falling back to `$HOME/.cache/vidrotate/...`)

---

## Usage

### Single Video

For a single file, `vidrotate` prints only the clockwise rotation angle (`0`, `90`, `180`, or `270`) to `stdout` so it composes directly in shell pipelines:

```bash
# Print required clockwise rotation
vidrotate clip.mp4
# 90

# Losslessly tag orientation metadata with exiftool (skips automatically if ambiguous)
if rot=$(vidrotate clip.mp4) && [ "$rot" != "0" ]; then
  exiftool -Rotation="$rot" -overwrite_original clip.mp4
fi
```

### Batch Processing a Directory

Passing multiple files loads the ONNX model **once** and prints tab-separated `<degrees>\t<path>` lines to `stdout` (significantly faster than invoking `vidrotate` in a loop):

```bash
vidrotate *.mp4 | while IFS=$'\t' read -r rot file; do
  [ "$rot" = "0" ] && continue
  exiftool -Rotation="$rot" -overwrite_original "$file"
done
```

> **Tip:** Ambiguous clips (e.g., top-down shots or videos rotated mid-recording) are omitted from `stdout`, logged to `stderr`, and cause `vidrotate` to exit with code `2` so batch pipelines never silently mis-tag uncertain files.

### Diagnostics & JSON Output

```bash
# Verbose per-frame probabilities, sharpness, and timing on stderr
vidrotate -v clip.mp4

# Structured JSON output for scripting
vidrotate --json clip.mp4
# {"file":"clip.mp4","rotation":90,"confidence":0.9261,"agreement":1.0000,"frames_used":5,"tta_used":false,"confident":true,"probs":[0.0241,0.9261,0.0252,0.0246]}
```

### Tuning Speed, Memory, and Thresholds

```bash
# Minimize memory usage (single inference thread)
vidrotate -j 1 clip.mp4

# Faster fallback on uncertain clips (skip 4-way TTA)
vidrotate --no-tta --max-frames 12 clip.mp4

# Always emit best guess with exit code 0 even if below confidence threshold
vidrotate --force clip.mp4
```

---

## CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-m, --model <PATH>` | Cache path | Path to ONNX model (also reads `VIDROTATE_MODEL`) |
| `--no-download` | `false` | Fail instead of auto-downloading the ONNX model if missing |
| `--initial-frames <N>` | `5` | Initial keyframes sampled before checking early-stop criteria |
| `--max-frames <N>` | `25` | Maximum frames sampled on uncertain videos |
| `-c, --confidence <FLOAT>` | `0.70` | Minimum pooled probability (`0.0`–`1.0`); the upstream model uses `0.1` label smoothing (ceiling ~`0.925`, so 4/5 confident frames yield ~`0.745`) |
| `--agreement <FLOAT>` | `0.80` | Minimum fraction of sampled frames agreeing on the winning angle |
| `-j, --jobs <N>` | `min(cores, 4)` | Parallel inference worker threads (use `-j 1` for lowest RAM) |
| `--no-tta` | `false` | Disable 4-way Test-Time Augmentation fallback on uncertain clips |
| `-f, --force` | `false` | Output best guess and exit `0` even when below confidence threshold |
| `--json` | `false` | Output JSON instead of bare degree integers |
| `-v, --verbose` | `false` | Print per-frame diagnostics and timing to `stderr` |
| `-h, --help` | — | Print help |
| `-V, --version` | — | Print version |

## Exit Codes

| Code | Meaning |
| :--- | :--- |
| `0` | Confident orientation detected for all input videos |
| `1` | Runtime or usage error (missing file, `ffmpeg`/`ffprobe` error, model load failure) |
| `2` | One or more videos had ambiguous / low-confidence orientation (omitted from non-JSON `stdout` unless `--force` is set) |

---

## Validation

Run unit tests offline:

```bash
cargo test
```

Run the end-to-end validation suite (downloads public-domain clips into a temporary directory outside the repository, tests all 4 rotations + ambiguous edge cases + `exiftool` round-trip, and cleans up on exit):

```bash
./scripts/validate.sh
```
