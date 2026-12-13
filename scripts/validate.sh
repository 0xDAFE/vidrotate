#!/usr/bin/env bash
# End-to-end validation suite for vidrotate using public-domain / open-licensed videos.
# Downloads and generates all media inside a temporary directory outside the repository.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

find_bin() {
  if [[ -n "${VIDROTATE_BIN:-}" ]]; then
    echo "$VIDROTATE_BIN"
  elif [[ -x "$REPO_ROOT/target/x86_64-unknown-linux-musl/release/vidrotate" ]]; then
    echo "$REPO_ROOT/target/x86_64-unknown-linux-musl/release/vidrotate"
  elif [[ -x "$REPO_ROOT/target/release/vidrotate" ]]; then
    echo "$REPO_ROOT/target/release/vidrotate"
  elif command -v vidrotate >/dev/null 2>&1; then
    command -v vidrotate
  else
    echo "error: vidrotate binary not found (build release or set VIDROTATE_BIN)" >&2
    exit 1
  fi
}

for dep in ffmpeg ffprobe exiftool curl; do
  if ! command -v "$dep" >/dev/null 2>&1; then
    echo "error: required tool '$dep' not found in PATH" >&2
    exit 1
  fi
done

BIN="$(find_bin)"
echo "Using binary: $BIN"

if [[ -n "${VIDROTATE_VALIDATE_DIR:-}" ]]; then
  WORKDIR="$VIDROTATE_VALIDATE_DIR"
  mkdir -p "$WORKDIR"
  CLEANUP=0
else
  WORKDIR="$(mktemp -d -t vidrotate-validate-XXXXXX)"
  CLEANUP=1
  trap 'rm -rf "$WORKDIR"' EXIT
fi

SRC="$WORKDIR/sources"
OUT="$WORKDIR/rotated"
mkdir -p "$SRC" "$OUT"
echo "Working directory (outside repo): $WORKDIR"

# 1. Fetch public-domain / open-licensed source clips if not already present
if [[ ! -f "$SRC/bbb.mp4" ]]; then
  echo "Downloading Big Buck Bunny (10s 720p)..."
  curl -fsSL --max-time 60 -o "$SRC/bbb.mp4" \
    "https://test-videos.co.uk/vids/bigbuckbunny/mp4/h264/720/Big_Buck_Bunny_720_10s_5MB.mp4"
fi

if [[ ! -f "$SRC/sintel.mp4" ]]; then
  echo "Downloading Sintel (10s)..."
  curl -fsSL --max-time 60 -o "$SRC/sintel.mp4" \
    "https://test-videos.co.uk/vids/sintel/mp4/h264/360/Sintel_360_10s_2MB.mp4"
fi

if [[ ! -f "$SRC/tos_live.mov" ]]; then
  echo "Fetching Tears of Steel live-action indoor scene (15s)..."
  ffmpeg -y -hide_banner -loglevel error -ss 240 \
    -i "https://download.blender.org/demo/movies/ToS/tears_of_steel_720p.mov" \
    -t 15 -c copy "$SRC/tos_live.mov"
fi

# 2. Generate 4 physical pixel rotations (0, 90, 180, 270 CW needed) with zero orientation metadata
make_rotations() {
  local name="$1"
  local input="$2"
  [[ -f "$OUT/${name}_need0.mp4" ]] || \
    ffmpeg -y -hide_banner -loglevel error -i "$input" -an -c:v libx264 -preset ultrafast -crf 28 -metadata:s:v:0 rotate=0 "$OUT/${name}_need0.mp4"
  [[ -f "$OUT/${name}_need90.mp4" ]] || \
    ffmpeg -y -hide_banner -loglevel error -i "$input" -an -vf "transpose=2" -c:v libx264 -preset ultrafast -crf 28 -metadata:s:v:0 rotate=0 "$OUT/${name}_need90.mp4"
  [[ -f "$OUT/${name}_need180.mp4" ]] || \
    ffmpeg -y -hide_banner -loglevel error -i "$input" -an -vf "hflip,vflip" -c:v libx264 -preset ultrafast -crf 28 -metadata:s:v:0 rotate=0 "$OUT/${name}_need180.mp4"
  [[ -f "$OUT/${name}_need270.mp4" ]] || \
    ffmpeg -y -hide_banner -loglevel error -i "$input" -an -vf "transpose=1" -c:v libx264 -preset ultrafast -crf 28 -metadata:s:v:0 rotate=0 "$OUT/${name}_need270.mp4"
}

echo "Generating rotated test matrix..."
make_rotations "bbb" "$SRC/bbb.mp4"
make_rotations "sintel" "$SRC/sintel.mp4"
make_rotations "tos_live" "$SRC/tos_live.mov"

# Edge cases
[[ -f "$OUT/edge_short1s_need90.mp4" ]] || \
  ffmpeg -y -hide_banner -loglevel error -ss 2 -i "$SRC/bbb.mp4" -t 1.2 -an -vf "transpose=2" -c:v libx264 -preset ultrafast -crf 28 "$OUT/edge_short1s_need90.mp4"

[[ -f "$OUT/edge_midflip_ambiguous.mp4" ]] || \
  ffmpeg -y -hide_banner -loglevel error -i "$OUT/bbb_need0.mp4" -i "$OUT/bbb_need180.mp4" \
    -filter_complex "[0:v]trim=0:5,setpts=PTS-STARTPTS[v0];[1:v]trim=0:5,setpts=PTS-STARTPTS[v1];[v0][v1]concat=n=2:v=1:a=0[v]" \
    -map "[v]" -c:v libx264 -preset ultrafast -crf 28 "$OUT/edge_midflip_ambiguous.mp4"

[[ -f "$OUT/edge_noise_ambiguous.mp4" ]] || \
  ffmpeg -y -hide_banner -loglevel error -f lavfi -i "nullsrc=s=640x360:d=5,geq=random(1)*255:128:128" \
    -c:v libx264 -preset ultrafast -crf 28 "$OUT/edge_noise_ambiguous.mp4"

PASS=0
FAIL=0

check_case() {
  local label="$1" expected="$2" got="$3" rc="$4" expected_rc="$5"
  if [[ "$rc" -eq "$expected_rc" && "$got" == "$expected" ]]; then
    printf "PASS  %-34s expected=%-9s got=%-9s rc=%d\n" "$label" "$expected" "$got" "$rc"
    PASS=$((PASS + 1))
  else
    printf "FAIL  %-34s expected=%-9s got=%-9s rc=%d (expected rc=%d)\n" "$label" "$expected" "$got" "$rc" "$expected_rc"
    FAIL=$((FAIL + 1))
  fi
}

echo ""
echo "=== 1. Batch rotation matrix with --all (13 confident clips) ==="
BATCH_FILES=()
declare -A EXPECTED_BY_NAME=()
for name in bbb sintel tos_live; do
  for deg in 0 90 180 270; do
    f="$OUT/${name}_need${deg}.mp4"
    BATCH_FILES+=("$f")
    EXPECTED_BY_NAME["$(basename "$f")"]="$deg"
  done
done
BATCH_FILES+=("$OUT/edge_short1s_need90.mp4")
EXPECTED_BY_NAME["edge_short1s_need90.mp4"]="90"

BATCH_RC=0
BATCH_OUT="$("$BIN" --all "${BATCH_FILES[@]}")" || BATCH_RC=$?
if [[ "$BATCH_RC" -ne 0 ]]; then
  echo "FAIL  batch --all invocation returned rc=$BATCH_RC"
  FAIL=$((FAIL + 1))
fi

declare -A GOT_BY_NAME=()
while IFS=$'\t' read -r rot file; do
  [[ -z "$file" ]] && continue
  GOT_BY_NAME["$(basename "$file")"]="$rot"
done <<< "$BATCH_OUT"

for f in "${BATCH_FILES[@]}"; do
  base="$(basename "$f")"
  exp="${EXPECTED_BY_NAME[$base]}"
  if [[ -n "${GOT_BY_NAME[$base]+x}" ]]; then
    check_case "$base" "$exp" "${GOT_BY_NAME[$base]}" 0 0
  else
    check_case "$base" "$exp" "(omitted)" 2 0
  fi
done

echo ""
echo "=== 2. Metadata-aware behavior (iPhone-like tagged MOV, XMP sidecar, wrong tag, mixed batch) ==="
# 2a. Already-correct vertical video (pixels need 90, container Rotation=90) -> rc=3, empty stdout
IPHONE_OK="$WORKDIR/iphone_vertical_ok.mov"
cp "$OUT/tos_live_need90.mp4" "$IPHONE_OK"
exiftool -Rotation=90 -overwrite_original -q "$IPHONE_OK"
rc=0; out="$("$BIN" "$IPHONE_OK")" || rc=$?
check_case "iphone_vertical_ok (visual)" "" "$out" "$rc" 3

# 2b. --trust-metadata fast-skip (rc=3, skipped_inference=true in JSON)
rc=0; out="$("$BIN" --trust-metadata "$IPHONE_OK")" || rc=$?
check_case "iphone_vertical_ok (trust)" "" "$out" "$rc" 3
rc=0; json_out="$("$BIN" --trust-metadata --json "$IPHONE_OK")" || rc=$?
if [[ "$rc" -eq 3 && "$json_out" == *'"existing_rotation":90'* && "$json_out" == *'"needs_change":false'* && "$json_out" == *'"skipped_inference":true'* ]]; then
  printf "PASS  %-34s json verified (rc=3, skipped_inference=true)\n" "iphone_vertical_ok (json)"
  PASS=$((PASS + 1))
else
  printf "FAIL  %-34s rc=%d json=%s\n" "iphone_vertical_ok (json)" "$rc" "$json_out"
  FAIL=$((FAIL + 1))
fi

# 2c. Sidecar XMP orientation (<tiff:Orientation>6</tiff:Orientation> == 90° CW) -> rc=3, empty stdout
XMP_CLIP="$WORKDIR/xmp_tagged.mp4"
cp "$OUT/bbb_need90.mp4" "$XMP_CLIP"
cat > "${XMP_CLIP}.xmp" <<'XMP'
<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description xmlns:tiff="http://ns.adobe.com/tiff/1.0/">
      <tiff:Orientation>6</tiff:Orientation>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>
XMP
rc=0; out="$("$BIN" "$XMP_CLIP")" || rc=$?
check_case "xmp_sidecar_ok (visual)" "" "$out" "$rc" 3
rc=0; json_xmp="$("$BIN" --trust-metadata --json "$XMP_CLIP")" || rc=$?
if [[ "$rc" -eq 3 && "$json_xmp" == *'"metadata_source":"xmp"'* && "$json_xmp" == *'"existing_rotation":90'* && "$json_xmp" == *'"skipped_inference":true'* ]]; then
  printf "PASS  %-34s xmp metadata_source & fast-skip verified\n" "xmp_sidecar_ok (trust+json)"
  PASS=$((PASS + 1))
else
  printf "FAIL  %-34s rc=%d json=%s\n" "xmp_sidecar_ok (trust+json)" "$rc" "$json_xmp"
  FAIL=$((FAIL + 1))
fi

# 2d. Wrong container metadata (tagged 270, pixels actually need 90) -> default visual check catches it!
WRONG_TAG="$WORKDIR/wrong_tag.mp4"
cp "$OUT/bbb_need90.mp4" "$WRONG_TAG"
exiftool -Rotation=270 -overwrite_original -q "$WRONG_TAG"
rc=0; out="$("$BIN" "$WRONG_TAG")" || rc=$?
check_case "wrong_tag (270 -> 90)" "90" "$out" "$rc" 0

# 2e. Mixed batch (upright 0° + tagged iPhone 90° + untagged sideways 90°) -> only untagged sideways emitted, rc=0
rc=0; mix_out="$("$BIN" "$OUT/bbb_need0.mp4" "$IPHONE_OK" "$OUT/bbb_need90.mp4")" || rc=$?
expected_mix="$(printf "90\t%s" "$OUT/bbb_need90.mp4")"
check_case "mixed_batch (only changed)" "$expected_mix" "$mix_out" "$rc" 0

echo ""
echo "=== 3. Ambiguous edge cases (expect rc=2 and empty stdout) ==="
for amb in edge_midflip_ambiguous.mp4 edge_noise_ambiguous.mp4; do
  rc=0
  out="$("$BIN" "$OUT/$amb" 2>/dev/null)" || rc=$?
  check_case "$amb" "" "$out" "$rc" 2
done

echo ""
echo "=== 4. End-to-end exiftool round-trip (detect -> exiftool -> re-check rc=3 & player render -> 0°) ==="
for pair in "tos_live_need90.mp4:90" "sintel_need180.mp4:180" "bbb_need270.mp4:270"; do
  fname="${pair%%:*}"
  exp="${pair##*:}"
  work="$WORKDIR/exif_$fname"
  rendered="$WORKDIR/rendered_$fname"
  cp "$OUT/$fname" "$work"

  det="$("$BIN" "$work")"
  exiftool "-Rotation=$det" -overwrite_original -q "$work"
  tag="$(exiftool -s3 -Rotation "$work")"
  # Re-running vidrotate on the newly tagged file must now say "no change needed" (rc=3, empty stdout)!
  recheck_rc=0; recheck_out="$("$BIN" "$work")" || recheck_rc=$?
  ffmpeg -y -hide_banner -loglevel error -i "$work" -t 5 -an -c:v libx264 -preset ultrafast -crf 28 "$rendered"
  post="$("$BIN" --all "$rendered")"

  if [[ "$det" == "$exp" && "$tag" == "$exp" && "$recheck_rc" -eq 3 && -z "$recheck_out" && "$post" == "0" ]]; then
    printf "PASS  exiftool %-20s detected=%3s° -> tag=%3s° -> recheck=rc3 -> rendered=%s°\n" "$fname" "$det" "$tag" "$post"
    PASS=$((PASS + 1))
  else
    printf "FAIL  exiftool %-20s detected=%3s° (exp %s°) -> tag=%3s° -> recheck=(rc=%d,out=%s) -> rendered=%s°\n" "$fname" "$det" "$exp" "$tag" "$recheck_rc" "$recheck_out" "$post"
    FAIL=$((FAIL + 1))
  fi
  rm -f "$work" "$rendered"
done

echo ""
echo "Summary: $PASS passed, $FAIL failed"
if [[ "$CLEANUP" -eq 1 ]]; then
  echo "Temporary validation media will be removed on exit."
fi
[[ "$FAIL" -eq 0 ]]
