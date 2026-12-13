use anyhow::{Context, Result};
use std::fmt;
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

impl fmt::Display for ExistingMetadata {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.source {
            MetadataSource::None => write!(f, "none (0°)"),
            MetadataSource::Container => write!(f, "{}° (container)", self.rotation_degrees),
            MetadataSource::SidecarXmp(p) => {
                write!(f, "{}° (xmp: {})", self.rotation_degrees, p.display())
            }
        }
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
        if let Some(deg) = parse_cw_degrees(&raw, true).filter(|&d| d != 0) {
            return Ok(Some(deg));
        }
    }

    // 2. Legacy stream `rotate` tag (reported in clockwise degrees).
    if let Some(raw) = ffprobe_video_field(video_path, "stream_tags=rotate")? {
        if let Some(deg) = parse_cw_degrees(&raw, false).filter(|&d| d != 0) {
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

/// Parse a numeric degree string and snap to `{0, 90, 180, 270}` clockwise.
/// Set `invert_sign = true` for counter-clockwise inputs such as FFmpeg's `displaymatrix`.
fn parse_cw_degrees(raw: &str, invert_sign: bool) -> Option<u16> {
    let val: f64 = raw.trim().parse().ok()?;
    if !val.is_finite() {
        return None;
    }
    let directed = if invert_sign { -val } else { val };
    let snapped = ((directed / 90.0).round() as i32 * 90).rem_euclid(360) as u16;
    match snapped {
        0 | 90 | 180 | 270 => Some(snapped),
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
/// as well as explicit degree rotation tags under any XML namespace (`<...:Rotation>90</...:Rotation>`
/// or `...:Rotation="90"`).
pub fn parse_xmp_orientation(xml: &str) -> Option<u16> {
    for tag in ["tiff:Orientation", "exif:Orientation"] {
        if let Some(raw) = extract_xml_value(xml, tag, false) {
            if let Some(deg) = exif_orientation_to_cw_degrees(&raw) {
                return Some(deg);
            }
        }
    }

    if let Some(raw) = extract_xml_value(xml, "Rotation", true) {
        if let Some(deg) = parse_cw_degrees(&raw, false) {
            return Some(deg);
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

fn is_xml_prefix_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.')
}

/// Walk backwards from `name_start` to capture an optional `prefix:` XML namespace.
/// Returns `(full_name_start, prefix_is_valid)` where the character immediately before
/// `full_name_start` must satisfy `is_boundary`.
fn find_qualified_name_start(
    xml: &str,
    name_start: usize,
    allow_any_namespace: bool,
    is_boundary: impl Fn(char) -> bool,
) -> Option<usize> {
    let prev = xml[..name_start].chars().next_back();
    if prev.is_none_or(&is_boundary) {
        return Some(name_start);
    }

    if !allow_any_namespace || prev != Some(':') {
        return None;
    }

    let colon_pos = name_start - 1;
    let mut prefix_start = colon_pos;
    for (idx, ch) in xml[..colon_pos].char_indices().rev() {
        if is_xml_prefix_char(ch) {
            prefix_start = idx;
        } else {
            break;
        }
    }

    if prefix_start == colon_pos {
        return None;
    }

    if xml[..prefix_start]
        .chars()
        .next_back()
        .is_none_or(is_boundary)
    {
        Some(prefix_start)
    } else {
        None
    }
}

/// Lightweight, dependency-free extractor for an XML tag's text content or attribute value.
/// When `allow_any_namespace` is true, matches both bare `name` and `<prefix>:<name>` for any
/// valid XML namespace prefix.
fn extract_xml_value(xml: &str, name: &str, allow_any_namespace: bool) -> Option<String> {
    // 1. Element form: <[prefix:]name ...>VALUE</[prefix:]name>
    let mut search_from = 0usize;
    while let Some(rel) = xml[search_from..].find(name) {
        let name_start = search_from + rel;
        let after_name = name_start + name.len();
        let next_ch = xml[after_name..].chars().next();
        if matches!(
            next_ch,
            Some('>') | Some(' ') | Some('\t') | Some('\n') | Some('\r')
        ) {
            if let Some(full_start) =
                find_qualified_name_start(xml, name_start, allow_any_namespace, |c| c == '<')
            {
                if full_start > 0 && xml.as_bytes()[full_start - 1] == b'<' {
                    let full_name = &xml[full_start..after_name];
                    let close_tag = format!("</{full_name}>");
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
            }
        }
        search_from = after_name;
    }

    // 2. Attribute form: [prefix:]name="VALUE" or [prefix:]name='VALUE'
    let mut attr_search = 0usize;
    while let Some(rel) = xml[attr_search..].find(name) {
        let name_start = attr_search + rel;
        let after_name = name_start + name.len();
        if find_qualified_name_start(xml, name_start, allow_any_namespace, |c| {
            c.is_whitespace() || c == '<'
        })
        .is_some()
        {
            let rest = xml[after_name..].trim_start();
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
        attr_search = after_name;
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ffprobe_ccw_to_cw_conversion() {
        assert_eq!(parse_cw_degrees("-90", true).filter(|&d| d != 0), Some(90));
        assert_eq!(
            parse_cw_degrees("-180", true).filter(|&d| d != 0),
            Some(180)
        );
        assert_eq!(parse_cw_degrees("180", true).filter(|&d| d != 0), Some(180));
        assert_eq!(parse_cw_degrees("90", true).filter(|&d| d != 0), Some(270));
        assert_eq!(parse_cw_degrees("0", true).filter(|&d| d != 0), None);
        assert_eq!(parse_cw_degrees("-0", true).filter(|&d| d != 0), None);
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
    fn test_parse_xmp_rotation_any_namespace_and_none() {
        let xmp_qt = r#"<rdf:Description QuickTime:Rotation="270" />"#;
        assert_eq!(parse_xmp_orientation(xmp_qt), Some(270));

        let xmp_dm_elem =
            r#"<rdf:Description><xmpDM:Rotation>90</xmpDM:Rotation></rdf:Description>"#;
        assert_eq!(parse_xmp_orientation(xmp_dm_elem), Some(90));

        let xmp_dm_attr = r#"<rdf:Description xmpDM:Rotation="180" />"#;
        assert_eq!(parse_xmp_orientation(xmp_dm_attr), Some(180));

        let xmp_bare = r#"<Rotation>90</Rotation>"#;
        assert_eq!(parse_xmp_orientation(xmp_bare), Some(90));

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
