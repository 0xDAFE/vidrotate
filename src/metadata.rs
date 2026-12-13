use anyhow::{Context, Result};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MetadataSource {
    None,
    Container,
    SidecarXmp(PathBuf),
}

impl MetadataSource {
    pub fn as_str(&self) -> &'static str {
        match self {
            MetadataSource::None => "none",
            MetadataSource::Container => "container",
            MetadataSource::SidecarXmp(_) => "xmp",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExistingMetadata {
    /// Existing clockwise display rotation in degrees (0, 90, 180, or 270).
    pub rotation_degrees: u16,
    pub source: MetadataSource,
}

impl ExistingMetadata {
    /// True when the file carries explicit orientation metadata (either a sidecar `.xmp`
    /// orientation tag, or a non-zero embedded container display rotation).
    pub fn has_explicit_metadata(&self) -> bool {
        !matches!(self.source, MetadataSource::None)
    }
}

/// Inspect existing orientation metadata for a video file.
///
/// Precedence:
/// 1. Sidecar `.xmp` file (`<video>.xmp`, `<video>.XMP`, `<stem>.xmp`, `<stem>.XMP`)
/// 2. Embedded container rotation via `ffprobe` (`displaymatrix` side data, then legacy `rotate` tag)
/// 3. Default `0°` (`MetadataSource::None`)
pub fn probe_existing_metadata(video_path: &Path) -> Result<ExistingMetadata> {
    if let Some((deg, xmp_path)) = read_sidecar_xmp_rotation(video_path) {
        return Ok(ExistingMetadata {
            rotation_degrees: deg,
            source: MetadataSource::SidecarXmp(xmp_path),
        });
    }

    if let Some(deg) = probe_container_rotation(video_path)? {
        return Ok(ExistingMetadata {
            rotation_degrees: deg,
            source: MetadataSource::Container,
        });
    }

    Ok(ExistingMetadata {
        rotation_degrees: 0,
        source: MetadataSource::None,
    })
}

/// Probe embedded rotation from the primary video stream via `ffprobe`.
/// Returns `Some(90 | 180 | 270)` if non-zero container rotation is present, or `None` if unset/0°.
fn probe_container_rotation(video_path: &Path) -> Result<Option<u16>> {
    // 1. Modern FFmpeg/QuickTime display matrix (`stream_side_data=rotation`).
    //    FFmpeg reports display-matrix rotation in counter-clockwise degrees
    //    (e.g. -90 == 90° CW, -180 == 180°, +90 == 270° CW).
    if let Some(raw) = ffprobe_video_field(video_path, "stream_side_data=rotation")? {
        if let Some(deg) = parse_ccw_degrees_to_cw_nonzero(&raw) {
            return Ok(Some(deg));
        }
    }

    // 2. Legacy stream `rotate` tag (reported in clockwise degrees).
    if let Some(raw) = ffprobe_video_field(video_path, "stream_tags=rotate")? {
        if let Some(deg) = parse_cw_degrees_nonzero(&raw) {
            return Ok(Some(deg));
        }
    }

    Ok(None)
}

fn ffprobe_video_field(video_path: &Path, entry: &str) -> Result<Option<String>> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            entry,
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(video_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .context("failed to execute `ffprobe` (is ffmpeg installed and in PATH?)")?;

    if !output.status.success() {
        return Ok(None);
    }

    let text = String::from_utf8_lossy(&output.stdout);
    for line in text.lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() && trimmed != "N/A" {
            return Ok(Some(trimmed.to_string()));
        }
    }
    Ok(None)
}

/// Convert FFmpeg display-matrix CCW degrees (e.g. -90 -> 90 CW, 90 -> 270 CW) to {90, 180, 270}.
fn parse_ccw_degrees_to_cw_nonzero(raw: &str) -> Option<u16> {
    let val: f64 = raw.trim().parse().ok()?;
    if !val.is_finite() {
        return None;
    }
    let snapped = ((-val / 90.0).round() as i32 * 90).rem_euclid(360) as u16;
    match snapped {
        90 | 180 | 270 => Some(snapped),
        _ => None,
    }
}

/// Convert CW degrees (e.g. 90, 180, 270, -90 -> 270) to {90, 180, 270}.
fn parse_cw_degrees_nonzero(raw: &str) -> Option<u16> {
    let val: f64 = raw.trim().parse().ok()?;
    if !val.is_finite() {
        return None;
    }
    let snapped = ((val / 90.0).round() as i32 * 90).rem_euclid(360) as u16;
    match snapped {
        90 | 180 | 270 => Some(snapped),
        _ => None,
    }
}

/// Candidate sidecar XMP paths for a video file.
pub fn sidecar_xmp_candidates(video_path: &Path) -> Vec<PathBuf> {
    let mut candidates = Vec::with_capacity(4);
    let raw = video_path.as_os_str();

    // <video>.xmp and <video>.XMP (e.g. clip.mov.xmp)
    for ext in [".xmp", ".XMP"] {
        let mut s = raw.to_os_string();
        s.push(ext);
        candidates.push(PathBuf::from(s));
    }

    // <stem>.xmp and <stem>.XMP (e.g. clip.xmp)
    if video_path.extension().is_some() {
        for ext in ["xmp", "XMP"] {
            let candidate = video_path.with_extension(ext);
            if !candidates.contains(&candidate) {
                candidates.push(candidate);
            }
        }
    }

    candidates
}

fn read_sidecar_xmp_rotation(video_path: &Path) -> Option<(u16, PathBuf)> {
    for candidate in sidecar_xmp_candidates(video_path) {
        if let Ok(contents) = fs::read_to_string(&candidate) {
            if let Some(deg) = parse_xmp_orientation(&contents) {
                return Some((deg, candidate));
            }
        }
    }
    None
}

/// Extract clockwise rotation degrees (0, 90, 180, 270) from XMP XML content.
///
/// Supports standard EXIF/TIFF orientation tags (`tiff:Orientation`, `exif:Orientation`) in both
/// element (`<tiff:Orientation>6</tiff:Orientation>`) and attribute (`tiff:Orientation="6"`) forms,
/// as well as explicit degree rotation tags (`Rotation="90"`, `<...:Rotation>90</...:Rotation>`).
pub fn parse_xmp_orientation(xml: &str) -> Option<u16> {
    for tag in ["tiff:Orientation", "exif:Orientation"] {
        if let Some(raw) = extract_xml_value(xml, tag) {
            if let Some(deg) = exif_orientation_to_cw_degrees(&raw) {
                return Some(deg);
            }
        }
    }

    for tag in ["QuickTime:Rotation", "xmp:Rotation", "Rotation"] {
        if let Some(raw) = extract_xml_value(xml, tag) {
            if let Some(deg) = parse_cw_degrees_any(&raw) {
                return Some(deg);
            }
        }
    }

    None
}

/// Map EXIF/TIFF Orientation integer (1..=8) to clockwise display rotation in degrees.
fn exif_orientation_to_cw_degrees(raw: &str) -> Option<u16> {
    match raw.trim().parse::<u16>().ok()? {
        1 | 2 => Some(0),
        3 | 4 => Some(180),
        5 | 6 => Some(90),
        7 | 8 => Some(270),
        _ => None,
    }
}

fn parse_cw_degrees_any(raw: &str) -> Option<u16> {
    let val: f64 = raw.trim().parse().ok()?;
    if !val.is_finite() {
        return None;
    }
    let snapped = ((val / 90.0).round() as i32 * 90).rem_euclid(360) as u16;
    match snapped {
        0 | 90 | 180 | 270 => Some(snapped),
        _ => None,
    }
}

/// Lightweight, dependency-free extractor for an XML tag's text content or attribute value.
fn extract_xml_value(xml: &str, name: &str) -> Option<String> {
    // 1. Element form: <name ...>VALUE</name>
    let open_prefix = format!("<{name}");
    let close_tag = format!("</{name}>");
    let mut search_from = 0usize;
    while let Some(rel) = xml[search_from..].find(&open_prefix) {
        let start = search_from + rel;
        let after_name = start + open_prefix.len();
        let next_ch = xml[after_name..].chars().next();
        if matches!(
            next_ch,
            Some('>') | Some(' ') | Some('\t') | Some('\n') | Some('\r')
        ) {
            if let Some(gt_rel) = xml[after_name..].find('>') {
                let body_start = after_name + gt_rel + 1;
                if let Some(end_rel) = xml[body_start..].find(&close_tag) {
                    let val = xml[body_start..body_start + end_rel].trim();
                    if !val.is_empty() {
                        return Some(val.to_string());
                    }
                }
            }
        }
        search_from = after_name;
    }

    // 2. Attribute form: name="VALUE" or name='VALUE' (must be preceded by whitespace or '<')
    let mut attr_search = 0usize;
    while let Some(rel) = xml[attr_search..].find(name) {
        let pos = attr_search + rel;
        let preceded_ok = pos == 0
            || xml[..pos]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_whitespace() || c == '<');
        let after = pos + name.len();
        if preceded_ok {
            let rest = xml[after..].trim_start();
            if let Some(after_eq) = rest.strip_prefix('=') {
                let val_rest = after_eq.trim_start();
                if let Some(quote) = val_rest.chars().next().filter(|&c| c == '"' || c == '\'') {
                    let inner = &val_rest[quote.len_utf8()..];
                    if let Some(end_q) = inner.find(quote) {
                        let val = inner[..end_q].trim();
                        if !val.is_empty() {
                            return Some(val.to_string());
                        }
                    }
                }
            }
        }
        attr_search = after;
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ffprobe_ccw_to_cw_conversion() {
        assert_eq!(parse_ccw_degrees_to_cw_nonzero("-90"), Some(90));
        assert_eq!(parse_ccw_degrees_to_cw_nonzero("-180"), Some(180));
        assert_eq!(parse_ccw_degrees_to_cw_nonzero("180"), Some(180));
        assert_eq!(parse_ccw_degrees_to_cw_nonzero("90"), Some(270));
        assert_eq!(parse_ccw_degrees_to_cw_nonzero("0"), None);
        assert_eq!(parse_ccw_degrees_to_cw_nonzero("-0"), None);
    }

    #[test]
    fn test_parse_xmp_element_orientation() {
        let xmp = r#"
        <rdf:Description xmlns:tiff="http://ns.adobe.com/tiff/1.0/">
          <tiff:Orientation>6</tiff:Orientation>
        </rdf:Description>
        "#;
        assert_eq!(parse_xmp_orientation(xmp), Some(90));

        let xmp_upright = "<tiff:Orientation>1</tiff:Orientation>";
        assert_eq!(parse_xmp_orientation(xmp_upright), Some(0));

        let xmp_ccw = "<tiff:Orientation>8</tiff:Orientation>";
        assert_eq!(parse_xmp_orientation(xmp_ccw), Some(270));
    }

    #[test]
    fn test_parse_xmp_attribute_orientation() {
        let xmp = r#"<rdf:Description rdf:about="" tiff:Orientation="3" />"#;
        assert_eq!(parse_xmp_orientation(xmp), Some(180));

        let xmp_single = r#"<rdf:Description tiff:Orientation='6'/>"#;
        assert_eq!(parse_xmp_orientation(xmp_single), Some(90));
    }

    #[test]
    fn test_parse_xmp_rotation_fallback_and_none() {
        let xmp = r#"<rdf:Description QuickTime:Rotation="270" />"#;
        assert_eq!(parse_xmp_orientation(xmp), Some(270));

        let empty = r#"<rdf:Description xmp:CreatorTool="Camera" />"#;
        assert_eq!(parse_xmp_orientation(empty), None);
    }

    #[test]
    fn test_sidecar_xmp_candidates() {
        let c = sidecar_xmp_candidates(Path::new("/tmp/IMG_001.MOV"));
        assert_eq!(
            c,
            vec![
                PathBuf::from("/tmp/IMG_001.MOV.xmp"),
                PathBuf::from("/tmp/IMG_001.MOV.XMP"),
                PathBuf::from("/tmp/IMG_001.xmp"),
                PathBuf::from("/tmp/IMG_001.XMP"),
            ]
        );
    }
}
