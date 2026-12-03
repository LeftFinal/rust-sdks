//! A session description cut down to what the other side cannot derive, and rebuilt from it.
//!
//! A direct link's offer or answer travels in one ephemeral gateway message (4 KiB, MLS-encrypted),
//! where a session description as libwebrtc writes it (10 KiB and more for audio and two videos)
//! does not fit. Both ends run this same library, so everything but the transport's credentials,
//! the candidates and the media sections in use is the same on both and is written back from here.
//!
//! The form, one line each, fields apart by single spaces:
//!
//! ```text
//! P1 <o|a> <ice-ufrag> <ice-pwd> <setup> <fingerprint>
//! m <a|v> <mid> <sr|so|ro|in|x> <label|-> <ssrc|-> <rtx-ssrc|-> <codecs|-> <extensions|->
//! c <foundation> <u|t> <priority> <address> <port> <h|s|p|r> [<a|p|s>]
//! ```
//!
//! A fingerprint is its digest in hex, prefixed with `<algorithm>=` unless it is sha-256. A codec is
//! `<pt>|<rtpmap>|<fmtp>|<rtcp-fb bits>` and they are apart by commas; an extension is
//! `<id>=<index in EXTENSIONS>`. Codecs or extensions the same as the previous section's of the same
//! kind are `^`: a camera and a screen share have the same. Candidates are component 1 only (RTP and RTCP share it), without the
//! related address, which ICE does not use.

use std::{collections::HashMap, fmt::Write as _};

pub const VERSION: &str = "P1";

/// The header extensions a blob can name, by their place here: one not listed is left out of the
/// session, as if the sender had not offered it. Append only, never reorder.
const EXTENSIONS: &[&str] = &[
    "urn:ietf:params:rtp-hdrext:sdes:mid",
    "http://www.ietf.org/id/draft-holmer-rmcat-transport-wide-cc-extensions-01",
    "http://www.webrtc.org/experiments/rtp-hdrext/abs-send-time",
    "urn:ietf:params:rtp-hdrext:ssrc-audio-level",
    "urn:3gpp:video-orientation",
    "urn:ietf:params:rtp-hdrext:toffset",
    "http://www.webrtc.org/experiments/rtp-hdrext/playout-delay",
    "http://www.webrtc.org/experiments/rtp-hdrext/video-content-type",
    "http://www.webrtc.org/experiments/rtp-hdrext/video-timing",
    "http://www.webrtc.org/experiments/rtp-hdrext/color-space",
    "urn:ietf:params:rtp-hdrext:sdes:rtp-stream-id",
    "urn:ietf:params:rtp-hdrext:sdes:repaired-rtp-stream-id",
    "https://aomediacodec.github.io/av1-rtp-spec/#dependency-descriptor-rtp-header-extension",
    "http://www.webrtc.org/experiments/rtp-hdrext/video-layers-allocation00",
    "http://www.webrtc.org/experiments/rtp-hdrext/abs-capture-time",
    "http://www.webrtc.org/experiments/rtp-hdrext/generic-frame-descriptor-00",
    "urn:ietf:params:rtp-hdrext:csrc-audio-level",
];

/// Kept in EXTENSIONS for its place, but never named, whichever side wrote the blob: negotiated, a
/// phone's camera went with the sensor's turn in a header and came out lying on its side, as the
/// receiving side's frames are drawn as they are. Left out, the sender turns the picture before
/// encoding it, as it does through the media server, which has no such extension.
const LEFT_OUT: &[&str] = &["urn:3gpp:video-orientation"];

/// Whether a blob may name the extension at `index` in EXTENSIONS.
fn named(index: usize) -> bool {
    EXTENSIONS.get(index).is_some_and(|uri| !LEFT_OUT.contains(uri))
}

/// The RTCP feedback a codec can carry, by bit. Append only.
const FEEDBACK: &[&str] = &["goog-remb", "transport-cc", "ccm fir", "nack", "nack pli"];

/// The codecs a blob keeps, each section's first of these that the description has, with its
/// retransmission codec: what every build of this library can encode and decode in software. The
/// rest would only lengthen the blob, and an answer can choose among these alone.
const KEPT_AUDIO: &[&str] = &["opus"];
const KEPT_VIDEO: &[&str] = &["VP8"];

/// The stream every track of a link is in, so that the far side keeps one link's audio and video in sync.
pub const STREAM: &str = "polar";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Offer,
    Answer,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Codec {
    pub pt: u8,
    pub rtpmap: String,
    pub fmtp: String,
    pub feedback: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Section {
    pub video: bool,
    pub mid: String,
    /// sr, so, ro, in, or x for a section rejected (port 0).
    pub direction: String,
    pub label: Option<String>,
    pub ssrc: Option<u32>,
    pub rtx_ssrc: Option<u32>,
    pub codecs: Vec<Codec>,
    pub extensions: Vec<(u8, u8)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Blob {
    pub kind: Kind,
    pub ufrag: String,
    pub pwd: String,
    pub setup: String,
    pub fingerprint_algorithm: String,
    pub fingerprint: Vec<u8>,
    pub sections: Vec<Section>,
    pub candidates: Vec<String>,
}

fn direction_token(attribute: &str) -> Option<&'static str> {
    match attribute {
        "sendrecv" => Some("sr"),
        "sendonly" => Some("so"),
        "recvonly" => Some("ro"),
        "inactive" => Some("in"),
        _ => None,
    }
}

fn direction_attribute(token: &str) -> Option<&'static str> {
    match token {
        "sr" => Some("sendrecv"),
        "so" => Some("sendonly"),
        "ro" => Some("recvonly"),
        "in" | "x" => Some("inactive"),
        _ => None,
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::with_capacity(bytes.len() * 2), |mut out, b| {
        let _ = write!(out, "{:02X}", b);
        out
    })
}

fn unhex(text: &str) -> Option<Vec<u8>> {
    if text.len() % 2 != 0 || text.is_empty() {
        return None;
    }
    (0..text.len()).step_by(2).map(|i| u8::from_str_radix(text.get(i..i + 2)?, 16).ok()).collect()
}

/// A token is safe to carry when it holds no separator of the blob's own.
fn plain(token: &str) -> bool {
    !token.is_empty() && !token.contains([' ', '\n', '\r', ',', '|'])
}

/// The ICE username fragment a candidate line names, if any.
pub fn candidate_ufrag(candidate: &str) -> Option<&str> {
    let mut words = candidate.split_whitespace();
    while let Some(word) = words.next() {
        if word == "ufrag" {
            return words.next();
        }
    }
    None
}

/// One candidate as libwebrtc writes it (`candidate:...`), compacted; None for RTCP's component or
/// one this form cannot hold.
pub fn compact_candidate(candidate: &str) -> Option<String> {
    let candidate = candidate.trim().trim_start_matches("a=").trim_start_matches("candidate:");
    let words: Vec<&str> = candidate.split_whitespace().collect();
    if words.len() < 8 || words[1] != "1" || words[6] != "typ" {
        return None;
    }
    let protocol = match words[2].to_ascii_lowercase().as_str() {
        "udp" => "u",
        "tcp" => "t",
        _ => return None,
    };
    let kind = match words[7] {
        "host" => "h",
        "srflx" => "s",
        "prflx" => "p",
        "relay" => "r",
        _ => return None,
    };
    let (foundation, priority, address, port) = (words[0], words[3], words[4], words[5]);
    if !plain(foundation)
        || !plain(address)
        || priority.parse::<u32>().is_err()
        || port.parse::<u16>().is_err()
    {
        return None;
    }
    let mut out = format!("{} {} {} {} {} {}", foundation, protocol, priority, address, port, kind);
    if protocol == "t" {
        let tcp_type = words.windows(2).find(|pair| pair[0] == "tcptype").map(|pair| pair[1]);
        match tcp_type {
            Some("active") => out.push_str(" a"),
            Some("passive") => out.push_str(" p"),
            Some("so") => out.push_str(" s"),
            _ => return None,
        }
    }
    Some(out)
}

fn expand_candidate(compact: &str) -> Option<String> {
    let words: Vec<&str> = compact.split(' ').collect();
    if words.len() < 6 {
        return None;
    }
    let protocol = match words[1] {
        "u" => "udp",
        "t" => "tcp",
        _ => return None,
    };
    let kind = match words[5] {
        "h" => "host",
        "s" => "srflx",
        "p" => "prflx",
        "r" => "relay",
        _ => return None,
    };
    words[2].parse::<u32>().ok()?;
    words[4].parse::<u16>().ok()?;
    let mut out = format!(
        "candidate:{} 1 {} {} {} {} typ {}",
        words[0], protocol, words[2], words[3], words[4], kind
    );
    if protocol == "tcp" {
        let tcp_type = match words.get(6).copied() {
            Some("a") => "active",
            Some("p") => "passive",
            Some("s") => "so",
            _ => return None,
        };
        let _ = write!(out, " tcptype {}", tcp_type);
    }
    out.push_str(" generation 0");
    Some(out)
}

#[derive(Default)]
struct ParsedSection {
    video: bool,
    rejected: bool,
    mid: String,
    direction: Option<&'static str>,
    label: Option<String>,
    pts: Vec<u8>,
    rtpmaps: Vec<(u8, String)>,
    fmtps: Vec<(u8, String)>,
    feedback: Vec<(u8, u8)>,
    extensions: Vec<(u8, u8)>,
    ssrcs: Vec<u32>,
    fid: Option<(u32, u32)>,
}

impl ParsedSection {
    fn codec_name(&self, pt: u8) -> Option<&str> {
        self.rtpmaps
            .iter()
            .find(|(p, _)| *p == pt)
            .map(|(_, map)| map.split('/').next().unwrap_or(""))
    }

    fn fmtp(&self, pt: u8) -> &str {
        self.fmtps.iter().find(|(p, _)| *p == pt).map(|(_, f)| f.as_str()).unwrap_or("")
    }

    /// The payload types kept: the first preferred codec found, and the retransmission codec that
    /// repairs it; every codec when none of the preferred is there, so that nothing is lost.
    fn kept(&self) -> Vec<u8> {
        let preferred = if self.video { KEPT_VIDEO } else { KEPT_AUDIO };
        let primary = preferred.iter().find_map(|name| {
            self.pts
                .iter()
                .copied()
                .find(|pt| self.codec_name(*pt).is_some_and(|n| n.eq_ignore_ascii_case(name)))
        });
        let Some(primary) = primary else {
            return self.pts.clone();
        };
        let mut kept = vec![primary];
        let apt = format!("apt={}", primary);
        if let Some(rtx) = self.pts.iter().copied().find(|pt| {
            self.codec_name(*pt).is_some_and(|n| n.eq_ignore_ascii_case("rtx"))
                && self.fmtp(*pt) == apt
        }) {
            kept.push(rtx);
        }
        kept
    }
}

/// Cuts a session description libwebrtc wrote down to a blob, with the candidates gathered for it
/// (as `candidate:` lines; those of another ICE generation are left out by the caller).
///
/// A section's label is what `labels` names its media id, the sender's own track; else its msid's, which
/// for a section that was received in before it was sent in is the transceiver's random id.
pub fn compact(
    sdp: &str,
    kind: Kind,
    candidates: &[String],
    labels: &HashMap<String, String>,
) -> Result<String, String> {
    let mut ufrag = None;
    let mut pwd = None;
    let mut setup = None;
    let mut fingerprint = None;
    let mut sections: Vec<ParsedSection> = Vec::new();

    for line in sdp.lines().map(str::trim_end) {
        if let Some(media) = line.strip_prefix("m=") {
            let words: Vec<&str> = media.split(' ').collect();
            if words.len() < 3 {
                return Err(format!("unreadable media line: {}", line));
            }
            let video = match words[0] {
                "audio" => false,
                "video" => true,
                // A data channel or anything else is not what a direct link carries.
                other => return Err(format!("a {} section cannot be carried", other)),
            };
            sections.push(ParsedSection {
                video,
                rejected: words[1] == "0",
                pts: words[3..].iter().filter_map(|pt| pt.parse().ok()).collect(),
                ..Default::default()
            });
            continue;
        }
        let Some(attribute) = line.strip_prefix("a=") else { continue };
        let (name, value) = attribute.split_once(':').unwrap_or((attribute, ""));
        // Transport attributes are the same in every bundled section: the first of each is taken.
        match name {
            "ice-ufrag" => {
                ufrag.get_or_insert_with(|| value.to_string());
                continue;
            }
            "ice-pwd" => {
                pwd.get_or_insert_with(|| value.to_string());
                continue;
            }
            "setup" => {
                setup.get_or_insert_with(|| value.to_string());
                continue;
            }
            "fingerprint" => {
                if fingerprint.is_none() {
                    let (algorithm, digest) =
                        value.split_once(' ').ok_or("unreadable fingerprint")?;
                    let bytes = unhex(&digest.replace(':', "")).ok_or("unreadable fingerprint")?;
                    fingerprint = Some((algorithm.to_ascii_lowercase(), bytes));
                }
                continue;
            }
            _ => {}
        }
        let Some(section) = sections.last_mut() else { continue };
        if let Some(direction) = direction_token(name) {
            section.direction = Some(direction);
            continue;
        }
        match name {
            "mid" => section.mid = value.to_string(),
            "msid" => {
                section.label = value.split(' ').nth(1).map(str::to_string);
            }
            "rtpmap" => {
                if let Some((pt, map)) = value.split_once(' ') {
                    if let Ok(pt) = pt.parse() {
                        section.rtpmaps.push((pt, map.to_string()));
                    }
                }
            }
            "fmtp" => {
                if let Some((pt, parameters)) = value.split_once(' ') {
                    if let Ok(pt) = pt.parse() {
                        section.fmtps.push((pt, parameters.to_string()));
                    }
                }
            }
            "rtcp-fb" => {
                if let Some((pt, feedback)) = value.split_once(' ') {
                    if let (Ok(pt), Some(bit)) =
                        (pt.parse::<u8>(), FEEDBACK.iter().position(|f| *f == feedback))
                    {
                        match section.feedback.iter_mut().find(|(p, _)| *p == pt) {
                            Some((_, bits)) => *bits |= 1 << bit,
                            None => section.feedback.push((pt, 1 << bit)),
                        }
                    }
                }
            }
            "extmap" => {
                let mut words = value.split(' ');
                let id = words
                    .next()
                    .and_then(|id| id.split('/').next())
                    .and_then(|id| id.parse::<u8>().ok());
                let uri = words.next();
                if let (Some(id), Some(uri)) = (id, uri) {
                    if let Some(index) = EXTENSIONS.iter().position(|known| *known == uri) {
                        if named(index) {
                            section.extensions.push((id, index as u8));
                        }
                    }
                }
            }
            "ssrc-group" => {
                let words: Vec<&str> = value.split(' ').collect();
                if words.len() == 3 && words[0] == "FID" {
                    if let (Ok(primary), Ok(rtx)) = (words[1].parse(), words[2].parse()) {
                        section.fid = Some((primary, rtx));
                    }
                }
            }
            "ssrc" => {
                if let Some(ssrc) = value.split(' ').next().and_then(|s| s.parse::<u32>().ok()) {
                    if !section.ssrcs.contains(&ssrc) {
                        section.ssrcs.push(ssrc);
                    }
                }
            }
            _ => {}
        }
    }

    let ufrag = ufrag.ok_or("no ICE username fragment")?;
    let pwd = pwd.ok_or("no ICE password")?;
    let setup = setup.ok_or("no DTLS setup role")?;
    let (algorithm, digest) = fingerprint.ok_or("no DTLS fingerprint")?;
    for token in [&ufrag, &pwd, &setup, &algorithm] {
        if !plain(token) || token.contains('=') {
            return Err("an ICE or DTLS attribute this form cannot hold".into());
        }
    }

    let mut out = String::with_capacity(1024);
    let mut previous: [Option<(String, String)>; 2] = [None, None];
    let _ = write!(
        out,
        "{} {} {} {} {} {}{}",
        VERSION,
        if kind == Kind::Offer { "o" } else { "a" },
        ufrag,
        pwd,
        setup,
        if algorithm == "sha-256" { String::new() } else { format!("{}=", algorithm) },
        hex(&digest)
    );

    for section in &sections {
        if !plain(&section.mid) {
            return Err(format!("a media id this form cannot hold: {:?}", section.mid));
        }
        let direction = if section.rejected { "x" } else { section.direction.unwrap_or("sr") };
        let label = labels
            .get(&section.mid)
            .map(String::as_str)
            .or(section.label.as_deref())
            .filter(|label| plain(label))
            .unwrap_or("-");
        let (ssrc, rtx_ssrc) = match section.fid {
            Some((primary, rtx)) => (Some(primary), Some(rtx)),
            None => (section.ssrcs.first().copied(), None),
        };
        let kept = section.kept();
        let mut codecs = Vec::new();
        for pt in kept {
            let Some((_, map)) = section.rtpmaps.iter().find(|(p, _)| *p == pt) else { continue };
            let fmtp = section.fmtp(pt);
            if !plain(map) || fmtp.contains([' ', ',', '|']) {
                continue;
            }
            let feedback =
                section.feedback.iter().find(|(p, _)| *p == pt).map(|(_, bits)| *bits).unwrap_or(0);
            codecs.push(format!("{}|{}|{}|{}", pt, map, fmtp, feedback));
        }
        let extensions: Vec<String> =
            section.extensions.iter().map(|(id, index)| format!("{}={}", id, index)).collect();
        let codecs = if codecs.is_empty() { "-".to_string() } else { codecs.join(",") };
        let extensions = if extensions.is_empty() { "-".to_string() } else { extensions.join(",") };
        let last = &mut previous[section.video as usize];
        let repeat = |now: &str, before: Option<&str>| {
            if before == Some(now) {
                "^".to_string()
            } else {
                now.to_string()
            }
        };
        let codecs_out = repeat(&codecs, last.as_ref().map(|(c, _)| c.as_str()));
        let extensions_out = repeat(&extensions, last.as_ref().map(|(_, e)| e.as_str()));
        let number =
            |value: Option<u32>| value.map(|v| v.to_string()).unwrap_or_else(|| "-".into());
        let _ = write!(
            out,
            "\nm {} {} {} {} {} {} {} {}",
            if section.video { "v" } else { "a" },
            section.mid,
            direction,
            label,
            number(ssrc),
            number(rtx_ssrc),
            codecs_out,
            extensions_out,
        );
        *last = Some((codecs, extensions));
    }

    // libwebrtc names a TCP candidate that only connects out once for every section it gathered
    // for; and an address the OS gave itself for want of DHCP (169.254/16) reaches no other device.
    let mut written: Vec<String> = Vec::new();
    for candidate in candidates.iter().filter_map(|c| compact_candidate(c)) {
        let link_local = candidate.split(' ').nth(3).is_some_and(|a| a.starts_with("169.254."));
        if link_local || written.contains(&candidate) {
            continue;
        }
        let _ = write!(out, "\nc {}", candidate);
        written.push(candidate);
    }
    Ok(out)
}

/// Reads a blob; an error says what in it was not understood.
pub fn parse(blob: &str) -> Result<Blob, String> {
    let mut lines = blob.lines();
    let header: Vec<&str> = lines.next().ok_or("an empty blob")?.split(' ').collect();
    if header.len() != 6 || header[0] != VERSION {
        return Err("not a direct link's blob, or of another version".into());
    }
    let kind = match header[1] {
        "o" => Kind::Offer,
        "a" => Kind::Answer,
        _ => return Err("neither an offer nor an answer".into()),
    };
    let (fingerprint_algorithm, digest) = match header[5].split_once('=') {
        Some((algorithm, digest)) => (algorithm.to_string(), digest),
        None => ("sha-256".to_string(), header[5]),
    };
    let mut blob = Blob {
        kind,
        ufrag: header[2].to_string(),
        pwd: header[3].to_string(),
        setup: header[4].to_string(),
        fingerprint_algorithm,
        fingerprint: unhex(digest).ok_or("unreadable fingerprint")?,
        sections: Vec::new(),
        candidates: Vec::new(),
    };

    let mut previous: [Option<(&str, &str)>; 2] = [None, None];
    for line in lines {
        if let Some(candidate) = line.strip_prefix("c ") {
            blob.candidates.push(
                expand_candidate(candidate)
                    .ok_or_else(|| format!("unreadable candidate: {}", line))?,
            );
            continue;
        }
        let Some(media) = line.strip_prefix("m ") else {
            return Err(format!("unreadable line: {}", line));
        };
        let mut words: Vec<&str> = media.split(' ').collect();
        if words.len() != 8 || direction_attribute(words[2]).is_none() {
            return Err(format!("unreadable media line: {}", line));
        }
        let video = match words[0] {
            "a" => false,
            "v" => true,
            _ => return Err(format!("unreadable media line: {}", line)),
        };
        let last = &mut previous[video as usize];
        for index in [6, 7] {
            if words[index] == "^" {
                let Some((codecs, extensions)) = *last else {
                    return Err(format!("a repeat with nothing before it: {}", line));
                };
                words[index] = if index == 6 { codecs } else { extensions };
            }
        }
        *last = Some((words[6], words[7]));
        let number = |word: &str| -> Result<Option<u32>, String> {
            if word == "-" {
                Ok(None)
            } else {
                word.parse().map(Some).map_err(|_| format!("unreadable number: {}", word))
            }
        };
        let mut codecs = Vec::new();
        if words[6] != "-" {
            for codec in words[6].split(',') {
                let parts: Vec<&str> = codec.split('|').collect();
                if parts.len() != 4 {
                    return Err(format!("unreadable codec: {}", codec));
                }
                codecs.push(Codec {
                    pt: parts[0].parse().map_err(|_| format!("unreadable codec: {}", codec))?,
                    rtpmap: parts[1].to_string(),
                    fmtp: parts[2].to_string(),
                    feedback: parts[3]
                        .parse()
                        .map_err(|_| format!("unreadable codec: {}", codec))?,
                });
            }
        }
        let mut extensions = Vec::new();
        if words[7] != "-" {
            for extension in words[7].split(',') {
                let (id, index) = extension
                    .split_once('=')
                    .ok_or_else(|| format!("unreadable extension: {}", extension))?;
                let (Ok(id), Ok(index)) = (id.parse::<u8>(), index.parse::<u8>()) else {
                    return Err(format!("unreadable extension: {}", extension));
                };
                // One added to EXTENSIONS by a newer build is left out, as an unknown one is when compacting,
                // and so is one an older build still names.
                if named(index as usize) {
                    extensions.push((id, index));
                }
            }
        }
        blob.sections.push(Section {
            video,
            mid: words[1].to_string(),
            direction: words[2].to_string(),
            label: (words[3] != "-").then(|| words[3].to_string()),
            ssrc: number(words[4])?,
            rtx_ssrc: number(words[5])?,
            codecs,
            extensions,
        });
    }
    if blob.sections.is_empty() {
        return Err("a blob without media".into());
    }
    Ok(blob)
}

impl Blob {
    /// The session description the blob was cut from, as far as this side needs it. `version` goes
    /// up with every description of the same far side, as a session's own would.
    pub fn to_sdp(&self, version: u64) -> String {
        let mut out = String::with_capacity(4096);
        let bundle: Vec<&str> =
            self.sections.iter().filter(|s| s.direction != "x").map(|s| s.mid.as_str()).collect();
        let fingerprint =
            self.fingerprint.iter().map(|b| format!("{:02X}", b)).collect::<Vec<_>>().join(":");
        let _ = write!(out, "v=0\r\no=- 1 {} IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\n", version);
        if !bundle.is_empty() {
            let _ = write!(out, "a=group:BUNDLE {}\r\n", bundle.join(" "));
        }
        let _ = write!(out, "a=extmap-allow-mixed\r\na=msid-semantic: WMS {}\r\n", STREAM);

        let mut first = true;
        for section in &self.sections {
            let rejected = section.direction == "x";
            let pts: Vec<String> = section.codecs.iter().map(|c| c.pt.to_string()).collect();
            let _ = write!(
                out,
                "m={} {} UDP/TLS/RTP/SAVPF {}\r\nc=IN IP4 0.0.0.0\r\na=rtcp:9 IN IP4 0.0.0.0\r\n",
                if section.video { "video" } else { "audio" },
                if rejected { 0 } else { 9 },
                if pts.is_empty() {
                    (if section.video { "96" } else { "111" }).to_string()
                } else {
                    pts.join(" ")
                },
            );
            if !rejected {
                // Bundled: the transport is the first section's, and its candidates are all there are.
                if first {
                    for candidate in &self.candidates {
                        let _ = write!(out, "a={}\r\n", candidate);
                    }
                    out.push_str("a=end-of-candidates\r\n");
                    first = false;
                }
                let _ = write!(
                    out,
                    "a=ice-ufrag:{}\r\na=ice-pwd:{}\r\na=fingerprint:{} {}\r\na=setup:{}\r\n",
                    self.ufrag, self.pwd, self.fingerprint_algorithm, fingerprint, self.setup
                );
            }
            let _ = write!(out, "a=mid:{}\r\n", section.mid);
            for (id, index) in &section.extensions {
                let _ = write!(out, "a=extmap:{} {}\r\n", id, EXTENSIONS[*index as usize]);
            }
            let direction = direction_attribute(&section.direction).unwrap_or("inactive");
            let _ = write!(out, "a={}\r\n", direction);
            let sends = matches!(section.direction.as_str(), "sr" | "so");
            if let (true, Some(label)) = (sends, &section.label) {
                let _ = write!(out, "a=msid:{} {}\r\n", STREAM, label);
            }
            out.push_str("a=rtcp-mux\r\n");
            if section.video {
                out.push_str("a=rtcp-rsize\r\n");
            }
            for codec in &section.codecs {
                let _ = write!(out, "a=rtpmap:{} {}\r\n", codec.pt, codec.rtpmap);
                for (bit, feedback) in FEEDBACK.iter().enumerate() {
                    if codec.feedback & (1 << bit) != 0 {
                        let _ = write!(out, "a=rtcp-fb:{} {}\r\n", codec.pt, feedback);
                    }
                }
                if !codec.fmtp.is_empty() {
                    let _ = write!(out, "a=fmtp:{} {}\r\n", codec.pt, codec.fmtp);
                }
            }
            if let (true, Some(ssrc)) = (sends, section.ssrc) {
                let label = section.label.as_deref().unwrap_or("-");
                if let Some(rtx) = section.rtx_ssrc {
                    let _ = write!(out, "a=ssrc-group:FID {} {}\r\n", ssrc, rtx);
                }
                for ssrc in std::iter::once(ssrc).chain(section.rtx_ssrc) {
                    let _ = write!(
                        out,
                        "a=ssrc:{} cname:{}\r\na=ssrc:{} msid:{} {}\r\n",
                        ssrc, STREAM, ssrc, STREAM, label
                    );
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OFFER: &str = "v=0\r\no=- 4611731400430051336 2 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\n\
a=group:BUNDLE 0 1\r\na=extmap-allow-mixed\r\na=msid-semantic: WMS polar\r\n\
m=audio 9 UDP/TLS/RTP/SAVPF 111 63 9\r\nc=IN IP4 0.0.0.0\r\na=rtcp:9 IN IP4 0.0.0.0\r\n\
a=ice-ufrag:Ab3d\r\na=ice-pwd:abcdefghijklmnopqrstuvwx\r\na=ice-options:trickle\r\n\
a=fingerprint:sha-256 0A:1B:2C:3D:4E:5F:60:71:82:93:A4:B5:C6:D7:E8:F9:0A:1B:2C:3D:4E:5F:60:71:82:93:A4:B5:C6:D7:E8:F9\r\n\
a=setup:actpass\r\na=mid:0\r\na=extmap:1 urn:ietf:params:rtp-hdrext:ssrc-audio-level\r\n\
a=extmap:4 urn:ietf:params:rtp-hdrext:sdes:mid\r\na=extmap:9 urn:example:unknown\r\na=sendrecv\r\n\
a=msid:polar audio\r\na=rtcp-mux\r\na=rtpmap:111 opus/48000/2\r\na=rtcp-fb:111 transport-cc\r\n\
a=fmtp:111 minptime=10;useinbandfec=1\r\na=rtpmap:63 red/48000/2\r\na=fmtp:63 111/111\r\n\
a=rtpmap:9 G722/8000\r\na=ssrc:1234 cname:x\r\na=ssrc:1234 msid:polar audio\r\n\
m=video 9 UDP/TLS/RTP/SAVPF 96 97 98 99\r\nc=IN IP4 0.0.0.0\r\na=rtcp:9 IN IP4 0.0.0.0\r\n\
a=ice-ufrag:Ab3d\r\na=ice-pwd:abcdefghijklmnopqrstuvwx\r\n\
a=fingerprint:sha-256 0A:1B:2C:3D:4E:5F:60:71:82:93:A4:B5:C6:D7:E8:F9:0A:1B:2C:3D:4E:5F:60:71:82:93:A4:B5:C6:D7:E8:F9\r\n\
a=setup:actpass\r\na=mid:1\r\na=extmap:4 urn:ietf:params:rtp-hdrext:sdes:mid\r\na=sendrecv\r\n\
a=msid:polar camera\r\na=rtcp-mux\r\na=rtcp-rsize\r\na=rtpmap:96 VP8/90000\r\n\
a=rtcp-fb:96 goog-remb\r\na=rtcp-fb:96 nack\r\na=rtcp-fb:96 nack pli\r\na=rtpmap:97 rtx/90000\r\n\
a=fmtp:97 apt=96\r\na=rtpmap:98 VP9/90000\r\na=rtpmap:99 rtx/90000\r\na=fmtp:99 apt=98\r\n\
a=ssrc-group:FID 555 666\r\na=ssrc:555 cname:x\r\na=ssrc:666 cname:x\r\n";

    #[test]
    fn compacts_and_rebuilds() {
        let candidates = vec![
            "candidate:1467250027 1 udp 2122260223 192.168.1.20 50000 typ host generation 0 ufrag Ab3d network-id 1".to_string(),
            "candidate:1467250027 2 udp 2122260222 192.168.1.20 50001 typ host generation 0 ufrag Ab3d".to_string(),
            "candidate:435653019 1 tcp 1845501695 2001:db8::1 9 typ host tcptype active generation 0".to_string(),
            "candidate:435653019 1 tcp 1845501695 2001:db8::1 9 typ host tcptype active generation 0".to_string(),
            "candidate:796120592 1 udp 2122194687 169.254.29.206 50002 typ host generation 0".to_string(),
            "candidate:842163049 1 udp 1677729535 203.0.113.7 61000 typ srflx raddr 192.168.1.20 rport 50000 generation 0".to_string(),
        ];
        let blob = compact(OFFER, Kind::Offer, &candidates, &HashMap::new()).unwrap();
        assert!(blob.len() < 600, "{} bytes: {}", blob.len(), blob);
        assert!(!blob.contains("raddr"));
        let parsed = parse(&blob).unwrap();
        assert_eq!(parsed.kind, Kind::Offer);
        assert_eq!(parsed.ufrag, "Ab3d");
        assert_eq!(parsed.fingerprint.len(), 32);
        assert_eq!(parsed.candidates.len(), 3);
        assert_eq!(parsed.sections[0].codecs.len(), 1);
        assert_eq!(parsed.sections[0].extensions, vec![(1, 3), (4, 0)]);
        assert_eq!(
            parsed.sections[1].codecs.iter().map(|c| c.pt).collect::<Vec<_>>(),
            vec![96, 97]
        );
        assert_eq!(parsed.sections[1].codecs[0].feedback, 1 | 8 | 16);
        assert_eq!((parsed.sections[1].ssrc, parsed.sections[1].rtx_ssrc), (Some(555), Some(666)));
        assert_eq!(parsed.sections[1].label.as_deref(), Some("camera"));

        let sdp = parsed.to_sdp(3);
        assert!(sdp.contains("a=group:BUNDLE 0 1\r\n"));
        assert!(sdp.contains("a=fingerprint:sha-256 0A:1B:2C"));
        assert!(sdp.contains("a=candidate:435653019 1 tcp 1845501695 2001:db8::1 9 typ host tcptype active generation 0\r\n"));
        assert!(sdp.contains("a=ssrc-group:FID 555 666\r\n"));
        // Compacting the rebuilt description gives the same blob, save the candidates it carries anew.
        let again = compact(&sdp, Kind::Offer, &[], &HashMap::new()).unwrap();
        assert_eq!(parse(&again).unwrap().sections, parsed.sections);
    }

    #[test]
    fn leaves_video_orientation_out() {
        // Offered by this side's library: not named in the blob.
        let offer = OFFER.replace(
            "a=mid:1\r\na=extmap:4 urn:ietf:params:rtp-hdrext:sdes:mid\r\n",
            "a=mid:1\r\na=extmap:4 urn:ietf:params:rtp-hdrext:sdes:mid\r\na=extmap:13 urn:3gpp:video-orientation\r\n",
        );
        let blob = compact(&offer, Kind::Offer, &[], &HashMap::new()).unwrap();
        assert_eq!(parse(&blob).unwrap().sections[1].extensions, vec![(4, 0)]);
        // Named by an older build's blob: not put in the description this side's library is given.
        let orientation =
            EXTENSIONS.iter().position(|uri| *uri == "urn:3gpp:video-orientation").unwrap();
        let older = blob
            .lines()
            .map(|line| match line.starts_with("m v") {
                true => line.replacen(" 4=0", &format!(" 4=0,13={}", orientation), 1),
                false => line.to_string(),
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert_ne!(older, blob);
        let parsed = parse(&older).unwrap();
        assert_eq!(parsed.sections[1].extensions, vec![(4, 0)]);
        assert!(!parsed.to_sdp(3).contains("video-orientation"));
    }

    #[test]
    fn refuses_what_it_cannot_read() {
        assert!(parse("").is_err());
        assert!(parse("P2 o a b c 00").is_err());
        assert!(parse("P1 o a b actpass 0A").is_err());
        assert!(parse(
            "P1 o a b actpass 0A\nm a 0 sr - - - 111|opus/48000/2||0 -\nc 1 u 1 1.2.3.4 99999 h"
        )
        .is_err());
    }
}
