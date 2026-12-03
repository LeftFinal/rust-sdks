//! Direct links: a peer connection between two devices, with no media server between them, for
//! Polar's calls of two (LeftFinal/Polar#936). Plain C exports beside the four the .NET wrapper
//! calls, because that wrapper is generated from `livekit-ffi/protocol`, which stays LiveKit's own.
//!
//! A link sends tracks made from the audio and video sources the wrapper already created (by their
//! FFI handles), each behind a frame cryptor on a key provider of the link's own, keyed by
//! participant identity and key index as a room's are. What arrives is handed back as an FFI track
//! handle, which the wrapper's `AudioStream` and `VideoStream` read as they read a room's.
//!
//! Signalling is one compact blob a side ([`blob`]): every candidate is gathered before it is given
//! out. Everything else comes back through one callback per link:
//!
//! | kind | value | data |
//! |---|---|---|
//! | 1 connection state | 0 new, 1 connecting, 2 connected, 3 disconnected, 4 failed, 5 closed | - |
//! | 2 ICE state | 0 new, 1 checking, 2 connected, 3 completed, 4 failed, 5 disconnected, 6 closed | - |
//! | 3 gathered | 1 offer, 2 answer | the blob, UTF-8 |
//! | 4 track | the FFI track handle, the caller's to drop | `<a\|v> <mid> <label>` |
//! | 5 cryptor | 0 new, 1 ok, 2 encryption failed, 3 decryption failed, 4 missing key, 5 key ratcheted, 6 internal error | `<s\|r> <mid> <identity>` |
//! | 6 stats | the request id | a [`PolarDirectStats`] |
//! | 7 error | 0 | a message, UTF-8 |
//!
//! Every export may be called from any thread, never panics across the boundary, and logs no key.
//! The callback is called on the library's threads: it must not block, and must not call back into
//! a link synchronously except to close it.

pub mod blob;

use std::{
    collections::{HashMap, HashSet},
    ffi::{c_char, CStr},
    panic::{self, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, LazyLock,
    },
    time::Duration,
};

use livekit::{
    e2ee::key_provider::{
        DEFAULT_KEY_DERIVATION_ALGORITHM, DEFAULT_KEY_RING_SIZE, DEFAULT_RATCHET_SALT,
    },
    prelude::*,
    rtc_engine::lk_runtime::LkRuntime,
    webrtc::{
        audio_source::RtcAudioSource,
        media_stream_track::MediaStreamTrack,
        native::frame_cryptor::{
            EncryptionAlgorithm, EncryptionState, FrameCryptor, KeyProvider, KeyProviderOptions,
        },
        peer_connection::{
            AnswerOptions, BitrateSettings, IceConnectionState, IceGatheringState, OfferOptions,
            PeerConnection, PeerConnectionState,
        },
        peer_connection_factory::{
            native::PeerConnectionFactoryExt, ContinualGatheringPolicy, IceServer, RtcConfiguration,
        },
        rtp_parameters::DegradationPreference,
        rtp_sender::RtpSender,
        rtp_transceiver::{RtpTransceiverDirection, RtpTransceiverInit},
        session_description::{SdpType, SessionDescription},
        stats::{
            CandidatePairStats, IceCandidatePairState, IceCandidateType, QualityLimitationReason,
            RtcStats,
        },
        video_source::RtcVideoSource,
        MediaType,
    },
};
use parking_lot::Mutex;

use crate::{
    server::{
        audio_source::FfiAudioSource,
        room::{FfiRoom, FfiTrack},
        video_source::FfiVideoSource,
    },
    FfiHandleId, FFI_SERVER,
};

/// # Safety
/// Called on the library's threads, at any time until the link is closed: it must be thread-safe
/// and must not block. `data` is valid for the call only.
pub type PolarDirectCallback =
    unsafe extern "C" fn(link: u64, kind: i32, value: i64, data: *const u8, len: usize);

const EVENT_CONNECTION: i32 = 1;
const EVENT_ICE: i32 = 2;
const EVENT_GATHERED: i32 = 3;
const EVENT_TRACK: i32 = 4;
const EVENT_CRYPTOR: i32 = 5;
const EVENT_STATS: i32 = 6;
const EVENT_ERROR: i32 = 7;

const OK: i32 = 0;
const ERR_NO_LINK: i32 = -1;
const ERR_ARGUMENT: i32 = -2;
const ERR_FAILED: i32 = -3;
const ERR_PANIC: i32 = -4;

/// How long a side waits for its candidates before it gives out what it has: STUN that does not
/// answer must not hold a call up for ever.
const GATHERING_PATIENCE: Duration = Duration::from_secs(10);

/// The selected candidate pair, as the stats event carries it. Times are milliseconds; -1 is unknown.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct PolarDirectStats {
    pub round_trip_ms: f64,
    pub packets_sent: u64,
    pub packets_received: u64,
    /// Lost on the way here, as the receiving side counts them (inbound RTP).
    pub packets_lost_inbound: i64,
    /// Lost on the way there, as the far side reported them (remote inbound RTP).
    pub packets_lost_outbound: i64,
    pub bytes_sent: u64,
    pub bytes_received: u64,
    /// 0 unknown, 1 host, 2 server reflexive, 3 peer reflexive, 4 relayed.
    pub local_kind: i32,
    pub remote_kind: i32,
    /// 0 unknown, 1 UDP, 2 TCP.
    pub local_protocol: i32,
    pub remote_protocol: i32,
    /// RTP packets received on every track together: what tells media still comes, apart from RTCP and checks.
    pub rtp_packets_received: u64,
    /// What the bandwidth estimator lets the path carry now, in bits a second; -1 unknown.
    pub available_outgoing_bitrate: f64,
    /// The largest video sent now, and what its encoder aims for in bits a second (0 where no video goes).
    pub video_width: u32,
    pub video_height: u32,
    pub video_target_bitrate: f64,
    /// What holds that video back: 0 nothing, 1 the CPU, 2 the bandwidth, 3 something else.
    pub video_limitation: i32,
    /// Frames a second of the largest video sent.
    pub video_fps: f64,
    /// The largest video received now and its frames a second (0 where none comes).
    pub video_in_width: u32,
    pub video_in_height: u32,
    pub video_in_fps: f64,
}

struct Pending {
    kind: blob::Kind,
    sdp: String,
    round: u64,
}

#[derive(Default)]
struct State {
    senders: Vec<(String, RtpSender, FrameCryptor)>,
    receivers: HashMap<String, FrameCryptor>,
    key_index: i32,
    // Labels whose track was taken off its sender, which keeps its section for the same label to come back to.
    idle: HashSet<String>,
    // By media id, the label sent in it, kept once known: a label keeps its section for the link's life.
    section_labels: HashMap<String, String>,
    // Whether the link's senders send nothing for now: a call measures the path before it moves its media onto it.
    paused: bool,
    local_ufrag: Option<String>,
    candidates: Vec<String>,
    gathering_complete: bool,
    pending: Option<Pending>,
    remote_labels: HashMap<String, String>,
    remote_version: u64,
    // This side's offer is out and its answer not yet taken.
    awaiting_answer: bool,
    // An offer asked for meanwhile, made once the answer is in: two at once, the first answer was taken for the
    // second offer and the second refused, and an answer with fewer sections than its offer fails (Polar #951).
    offer_again: bool,
}

struct Link {
    id: u64,
    callback: PolarDirectCallback,
    // Held so that the factory the tracks and cryptors were made with lives as long as they do:
    // LiveKit keeps it only while something holds it.
    runtime: Arc<LkRuntime>,
    pc: PeerConnection,
    keys: KeyProvider,
    local_identity: String,
    remote_identity: String,
    closed: AtomicBool,
    rounds: AtomicU64,
    negotiation: tokio::sync::Mutex<()>,
    state: Mutex<State>,
    /// Held while a track is put on, taken off or has its sender's parameters changed, from whatever thread asks.
    /// Two adds of one label at once both found it absent and made two senders, two sections under one msid that the
    /// far side refused whole; and a sender's parameters read on one thread were set after another's, which libwebrtc
    /// refuses (Polar #951). Never taken on the signaling thread, whose callbacks take `state`.
    tracks: Mutex<()>,
}

static LINKS: LazyLock<Mutex<HashMap<u64, Arc<Link>>>> = LazyLock::new(Default::default);

fn link(id: u64) -> Option<Arc<Link>> {
    LINKS.lock().get(&id).cloned()
}

fn guarded(body: impl FnOnce() -> i32) -> i32 {
    panic::catch_unwind(AssertUnwindSafe(body)).unwrap_or_else(|_| {
        log::error!("panic in a direct link's call");
        ERR_PANIC
    })
}

/// # Safety
/// A pointer that is not null must be a NUL-terminated string, valid for the call.
unsafe fn text(pointer: *const c_char) -> Option<String> {
    if pointer.is_null() {
        return None;
    }
    CStr::from_ptr(pointer).to_str().ok().map(str::to_string)
}

/// # Safety
/// A pointer that is not null must be valid for `len` bytes for as long as the slice is used.
unsafe fn bytes<'a>(pointer: *const u8, len: usize) -> Option<&'a [u8]> {
    if pointer.is_null() && len != 0 {
        return None;
    }
    Some(if len == 0 { &[] } else { std::slice::from_raw_parts(pointer, len) })
}

/// ICE servers as text: one a line, `<url>[,<url>...][\t<username>\t<password>]`.
fn ice_servers(text: &str) -> Vec<IceServer> {
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let mut fields = line.split('\t');
            IceServer {
                urls: fields
                    .next()
                    .unwrap_or("")
                    .split(',')
                    .map(|u| u.trim().to_string())
                    .collect(),
                username: fields.next().unwrap_or("").to_string(),
                password: fields.next().unwrap_or("").to_string(),
            }
        })
        .collect()
}

fn connection_value(state: PeerConnectionState) -> i64 {
    match state {
        PeerConnectionState::New => 0,
        PeerConnectionState::Connecting => 1,
        PeerConnectionState::Connected => 2,
        PeerConnectionState::Disconnected => 3,
        PeerConnectionState::Failed => 4,
        PeerConnectionState::Closed => 5,
    }
}

fn ice_value(state: IceConnectionState) -> i64 {
    match state {
        IceConnectionState::New => 0,
        IceConnectionState::Checking => 1,
        IceConnectionState::Connected => 2,
        IceConnectionState::Completed => 3,
        IceConnectionState::Failed => 4,
        IceConnectionState::Disconnected => 5,
        IceConnectionState::Closed | IceConnectionState::Max => 6,
    }
}

fn cryptor_value(state: EncryptionState) -> i64 {
    match state {
        EncryptionState::New => 0,
        EncryptionState::Ok => 1,
        EncryptionState::EncryptionFailed => 2,
        EncryptionState::DecryptionFailed => 3,
        EncryptionState::MissingKey => 4,
        EncryptionState::KeyRatcheted => 5,
        EncryptionState::InternalError => 6,
    }
}

fn ufrag_of(sdp: &str) -> Option<String> {
    sdp.lines().find_map(|line| line.trim_end().strip_prefix("a=ice-ufrag:").map(str::to_string))
}

impl Link {
    fn emit(&self, kind: i32, value: i64, data: &[u8]) {
        if self.closed.load(Ordering::Acquire) {
            return;
        }
        // SAFETY: the callback was given at creation for the link's lifetime, and `data` lives
        // through the call, which is all the callback may hold it for.
        unsafe { (self.callback)(self.id, kind, value, data.as_ptr(), data.len()) };
    }

    fn fail(&self, message: &str) {
        log::warn!("direct link {}: {}", self.id, message);
        self.emit(EVENT_ERROR, 0, message.as_bytes());
    }

    fn watch(self: &Arc<Self>) {
        let weak = Arc::downgrade(self);
        self.pc.on_connection_state_change(Some(Box::new({
            let weak = weak.clone();
            move |state| {
                if let Some(link) = weak.upgrade() {
                    link.emit(EVENT_CONNECTION, connection_value(state), &[]);
                }
            }
        })));
        self.pc.on_ice_connection_state_change(Some(Box::new({
            let weak = weak.clone();
            move |state| {
                if let Some(link) = weak.upgrade() {
                    link.emit(EVENT_ICE, ice_value(state), &[]);
                }
            }
        })));
        self.pc.on_ice_candidate(Some(Box::new({
            let weak = weak.clone();
            move |candidate| {
                if let Some(link) = weak.upgrade() {
                    link.state.lock().candidates.push(candidate.candidate());
                }
            }
        })));
        self.pc.on_ice_gathering_state_change(Some(Box::new({
            let weak = weak.clone();
            move |state| {
                if let Some(link) = weak.upgrade() {
                    let complete = state == IceGatheringState::Complete;
                    link.state.lock().gathering_complete = complete;
                    if complete {
                        link.send_blob(None);
                    }
                }
            }
        })));
        self.pc.on_track(Some(Box::new(move |event| {
            if let Some(link) = weak.upgrade() {
                link.track_arrived(
                    event.transceiver.mid().unwrap_or_default(),
                    event.track,
                    event.receiver,
                );
            }
        })));
    }

    fn track_arrived(
        self: &Arc<Self>,
        mid: String,
        track: MediaStreamTrack,
        receiver: livekit::webrtc::rtp_receiver::RtpReceiver,
    ) {
        let label = self.state.lock().remote_labels.get(&mid).cloned().unwrap_or_default();
        let Ok(sid) = TrackSid::try_from(format!("TR_direct{}_{}", self.id, mid)) else { return };
        let (kind, track) = match track {
            MediaStreamTrack::Audio(track) => {
                ("a", Track::RemoteAudio(RemoteAudioTrack::new(sid, label.clone(), track)))
            }
            MediaStreamTrack::Video(track) => {
                ("v", Track::RemoteVideo(RemoteVideoTrack::new(sid, label.clone(), track)))
            }
        };

        // A receiver keeps its cryptor across renegotiations: the transceiver is the same one.
        if !self.state.lock().receivers.contains_key(&mid) {
            let cryptor = FrameCryptor::new_for_rtp_receiver(
                self.runtime.pc_factory(),
                self.remote_identity.clone(),
                EncryptionAlgorithm::AesGcm,
                self.keys.clone(),
                receiver,
            );
            self.watch_cryptor(&cryptor, 'r', &mid);
            cryptor.set_enabled(true);
            self.state.lock().receivers.insert(mid.clone(), cryptor);
        }

        let handle: FfiHandleId = FFI_SERVER.next_id();
        FFI_SERVER.store_handle(handle, FfiTrack { handle, track, room_handle: None });
        let label = if label.is_empty() { "-".to_string() } else { label };
        self.emit(EVENT_TRACK, handle as i64, format!("{} {} {}", kind, mid, label).as_bytes());
    }

    fn watch_cryptor(self: &Arc<Self>, cryptor: &FrameCryptor, direction: char, mid: &str) {
        let weak = Arc::downgrade(self);
        let tag = format!("{} {} ", direction, mid);
        cryptor.on_state_change(Some(Box::new(move |identity, state| {
            if let Some(link) = weak.upgrade() {
                link.emit(
                    EVENT_CRYPTOR,
                    cryptor_value(state),
                    format!("{}{}", tag, identity).as_bytes(),
                );
            }
        })));
    }

    /// Gives out the pending description once its candidates are all in; `round` forces out a
    /// round's description that waited long enough, with what it has.
    /// By media id, the label of the track this side sends in it: a track that took over a section it
    /// only received in keeps that section's random sender id as its msid, which says nothing.
    /// A section whose track is off for now keeps the label it had, from what was learnt while it was on.
    fn sender_labels(&self) -> HashMap<String, String> {
        let ours: Vec<String> =
            self.state.lock().senders.iter().map(|(label, _, _)| label.clone()).collect();
        let now: Vec<(String, String)> = self
            .pc
            .transceivers()
            .into_iter()
            .filter_map(|transceiver| {
                let mid = transceiver.mid()?;
                let id = transceiver.sender().track()?.id();
                ours.contains(&id).then_some((mid, id))
            })
            .collect();
        let mut state = self.state.lock();
        state.section_labels.extend(now);
        state.section_labels.clone()
    }

    fn send_blob(&self, round: Option<u64>) {
        let mut state = self.state.lock();
        let Some(pending) = state.pending.as_ref() else { return };
        let ufrag = ufrag_of(&pending.sdp);
        let candidates: Vec<String> = state
            .candidates
            .iter()
            .filter(|c| blob::candidate_ufrag(c).is_none_or(|u| Some(u) == ufrag.as_deref()))
            .cloned()
            .collect();
        let ready = state.gathering_complete && !candidates.is_empty();
        if !ready && round != Some(pending.round) {
            return;
        }
        let pending = state.pending.take().expect("checked above");
        drop(state);

        match blob::compact(&pending.sdp, pending.kind, &candidates, &self.sender_labels()) {
            Ok(blob) => self.emit(
                EVENT_GATHERED,
                if pending.kind == blob::Kind::Offer { 1 } else { 2 },
                blob.as_bytes(),
            ),
            Err(error) => self.fail(&format!("the description could not be compacted: {}", error)),
        }
    }

    /// Sets a description of this side's and waits for its candidates (a new ICE generation's when
    /// the credentials changed).
    async fn set_local(
        self: &Arc<Self>,
        description: SessionDescription,
        kind: blob::Kind,
    ) -> Result<(), String> {
        let sdp = description.to_string();
        let round = self.rounds.fetch_add(1, Ordering::Relaxed) + 1;
        {
            let mut state = self.state.lock();
            let ufrag = ufrag_of(&sdp);
            if ufrag != state.local_ufrag {
                // Gathering starts in set_local_description, so nothing of the new generation is here yet.
                state.candidates.clear();
                state.gathering_complete = false;
                state.local_ufrag = ufrag;
            }
            state.pending = Some(Pending { kind, sdp, round });
        }
        self.pc.set_local_description(description).await.map_err(|e| e.to_string())?;
        self.send_blob(None);
        let weak = Arc::downgrade(self);
        FFI_SERVER.async_runtime.spawn(async move {
            tokio::time::sleep(GATHERING_PATIENCE).await;
            if let Some(link) = weak.upgrade() {
                link.send_blob(Some(round));
            }
        });
        Ok(())
    }

    async fn offer(self: Arc<Self>, ice_restart: bool) {
        let _turn = self.negotiation.lock().await;
        // A new try (an ICE restart) goes at once: it is what follows an answer that never came.
        {
            let mut state = self.state.lock();
            if state.awaiting_answer && !ice_restart {
                state.offer_again = true;
                return;
            }
        }
        let result = async {
            let options = OfferOptions {
                ice_restart,
                offer_to_receive_audio: None,
                offer_to_receive_video: None,
            };
            let offer = self.pc.create_offer(options).await.map_err(|e| e.to_string())?;
            self.set_local(offer, blob::Kind::Offer).await
        }
        .await;
        match result {
            Ok(()) => self.state.lock().awaiting_answer = true,
            Err(error) => self.fail(&format!("the offer failed: {}", error)),
        }
    }

    async fn accept(self: Arc<Self>, remote: blob::Blob) {
        let _turn = self.negotiation.lock().await;
        let result = async {
            let sdp = {
                let mut state = self.state.lock();
                for section in &remote.sections {
                    if let Some(label) = &section.label {
                        state.remote_labels.insert(section.mid.clone(), label.clone());
                    }
                }
                state.remote_version += 1;
                remote.to_sdp(state.remote_version)
            };
            let kind =
                if remote.kind == blob::Kind::Offer { SdpType::Offer } else { SdpType::Answer };
            let description = SessionDescription::parse(&sdp, kind).map_err(|e| e.to_string())?;
            self.pc.set_remote_description(description).await.map_err(|e| e.to_string())?;
            if remote.kind == blob::Kind::Offer {
                let answer = self
                    .pc
                    .create_answer(AnswerOptions::default())
                    .await
                    .map_err(|e| e.to_string())?;
                self.set_local(answer, blob::Kind::Answer).await?;
            }
            Ok::<(), String>(())
        }
        .await;
        if let Err(error) = result {
            self.fail(&format!("the far side's description failed: {}", error));
            return;
        }
        if remote.kind == blob::Kind::Answer {
            let again = {
                let mut state = self.state.lock();
                state.awaiting_answer = false;
                std::mem::take(&mut state.offer_again)
            };
            if again {
                FFI_SERVER.async_runtime.spawn(self.clone().offer(false));
            }
        }
    }

    async fn stats(self: Arc<Self>, request: u64) {
        let stats = match self.pc.get_stats().await {
            Ok(stats) => stats,
            Err(error) => return self.fail(&format!("stats failed: {}", error)),
        };
        let stats = selected_pair(&stats);
        // SAFETY: PolarDirectStats is repr(C) plain data; the slice lives no longer than `stats`.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&stats as *const PolarDirectStats).cast::<u8>(),
                std::mem::size_of::<PolarDirectStats>(),
            )
        };
        self.emit(EVENT_STATS, request as i64, bytes);
    }

    fn add_track(self: &Arc<Self>, label: &str, track: MediaStreamTrack) -> i32 {
        // Said once the lock is let go: failing calls back into the app, which may change the link's tracks.
        let result = {
            let _tracks = self.tracks.lock();
            self.add_track_locked(label, track)
        };
        result.unwrap_or_else(|error| {
            self.fail(&error);
            ERR_FAILED
        })
    }

    fn add_track_locked(
        self: &Arc<Self>,
        label: &str,
        track: MediaStreamTrack,
    ) -> Result<i32, String> {
        // A label sent before goes back onto its own sender and section, which the other side already reads as
        // that label: no new description, and a section is never taken over by another label.
        let again = {
            let state = self.state.lock();
            match state.senders.iter().find(|(l, _, _)| l == label) {
                Some((_, sender, _)) if state.idle.contains(label) => Some(sender.clone()),
                Some(_) => return Ok(ERR_ARGUMENT),
                None => None,
            }
        };
        if let Some(sender) = again {
            sender
                .set_track(Some(track))
                .map_err(|error| format!("putting {} back failed: {}", label, error))?;
            let paused = {
                let mut state = self.state.lock();
                state.idle.remove(label);
                state.paused
            };
            set_active(&sender, !paused);
            return Ok(OK);
        }
        let sender = self
            .pc
            .add_track(track, &[blob::STREAM])
            .map_err(|error| format!("adding {} failed: {}", label, error))?;
        let cryptor = FrameCryptor::new_for_rtp_sender(
            self.runtime.pc_factory(),
            self.local_identity.clone(),
            EncryptionAlgorithm::AesGcm,
            self.keys.clone(),
            sender.clone(),
        );
        self.watch_cryptor(&cryptor, 's', label);
        let paused = {
            let mut state = self.state.lock();
            cryptor.set_key_index(state.key_index);
            cryptor.set_enabled(true);
            state.senders.push((label.to_string(), sender.clone(), cryptor));
            state.paused
        };
        if paused {
            set_active(&sender, false);
        }
        Ok(OK)
    }

    fn set_sending(&self, sending: bool) -> i32 {
        let _tracks = self.tracks.lock();
        let senders: Vec<RtpSender> = {
            let mut state = self.state.lock();
            state.paused = !sending;
            // One whose track is off stays off until its label comes back.
            state
                .senders
                .iter()
                .filter(|(label, _, _)| !sending || !state.idle.contains(label))
                .map(|(_, sender, _)| sender.clone())
                .collect()
        };
        // Outside the lock: a sender's parameters are set on the signaling thread, whose callbacks take it.
        if senders.iter().all(|sender| set_active(sender, sending)) {
            OK
        } else {
            ERR_FAILED
        }
    }

    fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.pc.on_connection_state_change(None);
        self.pc.on_ice_connection_state_change(None);
        self.pc.on_ice_candidate(None);
        self.pc.on_ice_gathering_state_change(None);
        self.pc.on_track(None);
        let (senders, receivers) = {
            let mut state = self.state.lock();
            state.pending = None;
            (std::mem::take(&mut state.senders), std::mem::take(&mut state.receivers))
        };
        for (_, _, cryptor) in &senders {
            cryptor.on_state_change(None);
            cryptor.set_enabled(false);
        }
        for cryptor in receivers.values() {
            cryptor.on_state_change(None);
            cryptor.set_enabled(false);
        }
        self.pc.close();
    }
}

/// Turns a sender's encodings on or off: off, nothing goes out on it and the track stays negotiated,
/// so that turning it back on needs no new description.
fn set_active(sender: &RtpSender, active: bool) -> bool {
    let mut parameters = sender.parameters();
    for encoding in parameters.encodings.iter_mut() {
        encoding.active = active;
    }
    match sender.set_parameters(parameters) {
        Ok(()) => true,
        Err(error) => {
            log::warn!(
                "a direct link's sender could not be turned {}: {}",
                if active { "on" } else { "off" },
                error
            );
            false
        }
    }
}

fn candidate_kind(kind: Option<IceCandidateType>) -> i32 {
    match kind {
        Some(IceCandidateType::Host) => 1,
        Some(IceCandidateType::Srflx) => 2,
        Some(IceCandidateType::Prflx) => 3,
        Some(IceCandidateType::Relay) => 4,
        None => 0,
    }
}

fn protocol(name: &str) -> i32 {
    match name.to_ascii_lowercase().as_str() {
        "udp" => 1,
        "tcp" => 2,
        _ => 0,
    }
}

fn selected_pair(stats: &[RtcStats]) -> PolarDirectStats {
    let mut out = PolarDirectStats {
        round_trip_ms: -1.0,
        available_outgoing_bitrate: -1.0,
        ..Default::default()
    };
    let selected = stats.iter().find_map(|s| match s {
        RtcStats::Transport(t) if !t.transport.selected_candidate_pair_id.is_empty() => {
            Some(t.transport.selected_candidate_pair_id.clone())
        }
        _ => None,
    });
    let pairs: Vec<&CandidatePairStats> = stats
        .iter()
        .filter_map(|s| match s {
            RtcStats::CandidatePair(p) => Some(p),
            _ => None,
        })
        .collect();
    // The pair the transport names; else, of those that work, the one that last brought a packet. After an ICE
    // restart, and where UDP and TCP pairs both connected, the first nominated pair was often one the media had left.
    let pair = pairs.iter().copied().find(|p| Some(&p.rtc.id) == selected.as_ref()).or_else(|| {
        pairs
            .iter()
            .copied()
            .filter(|p| {
                p.candidate_pair.nominated
                    || p.candidate_pair.state == Some(IceCandidatePairState::Succeeded)
            })
            .max_by(|a, b| {
                let a = (
                    &a.candidate_pair.last_packet_received_timestamp,
                    a.candidate_pair.bytes_received,
                );
                let b = (
                    &b.candidate_pair.last_packet_received_timestamp,
                    b.candidate_pair.bytes_received,
                );
                a.0.total_cmp(b.0).then(a.1.cmp(&b.1))
            })
    });
    if let Some(pair) = pair {
        let pair = &pair.candidate_pair;
        // A path inside one machine answers in under the millisecond the current figure is kept
        // in, which then reads 0: the mean over every answer is the better figure there.
        if pair.current_round_trip_time > 0.0 {
            out.round_trip_ms = pair.current_round_trip_time * 1000.0;
        } else if pair.responses_received > 0 {
            out.round_trip_ms =
                pair.total_round_trip_time * 1000.0 / pair.responses_received as f64;
        }
        if pair.available_outgoing_bitrate > 0.0 {
            out.available_outgoing_bitrate = pair.available_outgoing_bitrate;
        }
        out.packets_sent = pair.packets_sent;
        out.packets_received = pair.packets_received;
        out.bytes_sent = pair.bytes_sent;
        out.bytes_received = pair.bytes_received;
        for s in stats {
            match s {
                RtcStats::LocalCandidate(c) if c.rtc.id == pair.local_candidate_id => {
                    out.local_kind = candidate_kind(c.local_candidate.candidate_type);
                    out.local_protocol = protocol(&c.local_candidate.protocol);
                }
                RtcStats::RemoteCandidate(c) if c.rtc.id == pair.remote_candidate_id => {
                    out.remote_kind = candidate_kind(c.remote_candidate.candidate_type);
                    out.remote_protocol = protocol(&c.remote_candidate.protocol);
                }
                _ => {}
            }
        }
    }
    for s in stats {
        match s {
            RtcStats::InboundRtp(r) => {
                out.packets_lost_inbound += r.received.packets_lost;
                out.rtp_packets_received += r.received.packets_received;
                if r.stream.kind == "video" && r.inbound.frame_width >= out.video_in_width {
                    out.video_in_width = r.inbound.frame_width;
                    out.video_in_height = r.inbound.frame_height;
                    out.video_in_fps = r.inbound.frames_per_second;
                }
            }
            RtcStats::RemoteInboundRtp(r) => out.packets_lost_outbound += r.received.packets_lost,
            RtcStats::OutboundRtp(r)
                if r.stream.kind == "video" && r.outbound.frame_width >= out.video_width =>
            {
                out.video_width = r.outbound.frame_width;
                out.video_height = r.outbound.frame_height;
                out.video_target_bitrate = r.outbound.target_bitrate;
                out.video_fps = r.outbound.frames_per_second;
                out.video_limitation = match r.outbound.quality_limitation_reason {
                    QualityLimitationReason::None => 0,
                    QualityLimitationReason::Cpu => 1,
                    QualityLimitationReason::Bandwidth => 2,
                    QualityLimitationReason::Other => 3,
                };
            }
            _ => {}
        }
    }
    out
}

/// Makes a link. `ice_servers` is UTF-8 text, one server a line: `<url>[,<url>...][\t<user>\t<password>]`.
/// `min_port` and `max_port` bound the local ports ICE binds for UDP and TCP (0 for either is the
/// OS's choice; both the same for one forwarded port). The identities are the ones keys are set
/// for: this side's encrypts what it sends, the far side's decrypts what arrives.
/// Returns the link's id, or 0 when it could not be made.
///
/// # Safety
/// The pointers must be valid for the call; the identities NUL-terminated UTF-8.
#[no_mangle]
pub unsafe extern "C" fn polar_direct_link_create(
    ice_servers_text: *const u8,
    ice_servers_len: usize,
    min_port: u16,
    max_port: u16,
    local_identity: *const c_char,
    remote_identity: *const c_char,
    callback: Option<PolarDirectCallback>,
) -> u64 {
    let result = panic::catch_unwind(AssertUnwindSafe(|| {
        let (Some(callback), Some(local_identity), Some(remote_identity)) =
            (callback, text(local_identity), text(remote_identity))
        else {
            return 0;
        };
        let Some(servers) =
            bytes(ice_servers_text, ice_servers_len).and_then(|b| std::str::from_utf8(b).ok())
        else {
            return 0;
        };
        if min_port > max_port && max_port != 0 {
            return 0;
        }

        let runtime = LkRuntime::instance();
        let mut config = RtcConfiguration::default();
        config.ice_servers = ice_servers(servers);
        // Every candidate goes out in one blob, so gathering has to end; a changed network is met
        // with an ICE restart instead.
        config.continual_gathering_policy = ContinualGatheringPolicy::GatherOnce;
        config.min_port = min_port;
        config.max_port = max_port;
        let pc = match runtime.pc_factory().create_peer_connection(config) {
            Ok(pc) => pc,
            Err(error) => {
                log::error!("a direct link's peer connection could not be made: {}", error);
                return 0;
            }
        };
        let keys = KeyProvider::new(KeyProviderOptions {
            shared_key: false,
            // As RustCallEngine's room: keys come from the call's MLS epochs, never ratcheted, and
            // a frame that does not decrypt is reported at once.
            ratchet_window_size: 0,
            ratchet_salt: DEFAULT_RATCHET_SALT.as_bytes().to_vec(),
            failure_tolerance: 0,
            key_ring_size: DEFAULT_KEY_RING_SIZE,
            key_derivation_algorithm: DEFAULT_KEY_DERIVATION_ALGORITHM,
        });
        let id = FFI_SERVER.next_id();
        let link = Arc::new(Link {
            id,
            callback,
            runtime,
            pc,
            keys,
            local_identity,
            remote_identity,
            closed: AtomicBool::new(false),
            rounds: AtomicU64::new(0),
            negotiation: tokio::sync::Mutex::new(()),
            state: Mutex::new(State::default()),
            tracks: Mutex::new(()),
        });
        link.watch();
        LINKS.lock().insert(id, link);
        id
    }));
    result.unwrap_or_else(|_| {
        log::error!("panic while making a direct link");
        0
    })
}

/// Closes a link: no event follows. Tracks already handed out stay the caller's to drop.
#[no_mangle]
pub extern "C" fn polar_direct_link_close(link_id: u64) -> i32 {
    guarded(|| {
        let Some(link) = LINKS.lock().remove(&link_id) else { return ERR_NO_LINK };
        link.close();
        OK
    })
}

/// Sends an audio source the wrapper made (its FFI handle) as the track `label`, encrypted.
///
/// # Safety
/// `label` must be NUL-terminated UTF-8 without spaces.
#[no_mangle]
pub unsafe extern "C" fn polar_direct_link_add_audio(
    link_id: u64,
    source_handle: u64,
    label: *const c_char,
) -> i32 {
    guarded(|| {
        let Some(link) = link(link_id) else { return ERR_NO_LINK };
        let Some(label) = text(label).filter(|l| blob_label(l)) else { return ERR_ARGUMENT };
        let source = match FFI_SERVER.retrieve_handle::<FfiAudioSource>(source_handle) {
            Ok(source) => source.source.clone(),
            Err(_) => return ERR_ARGUMENT,
        };
        let factory = link.runtime.pc_factory();
        let track = match source {
            RtcAudioSource::Native(source) => factory.create_audio_track(&label, source),
            RtcAudioSource::Device => factory.create_device_audio_track(&label),
            #[allow(unreachable_patterns)]
            _ => return ERR_ARGUMENT,
        };
        link.add_track(&label, MediaStreamTrack::Audio(track))
    })
}

/// Sends a video source the wrapper made (its FFI handle) as the track `label`, encrypted.
///
/// # Safety
/// `label` must be NUL-terminated UTF-8 without spaces.
#[no_mangle]
pub unsafe extern "C" fn polar_direct_link_add_video(
    link_id: u64,
    source_handle: u64,
    label: *const c_char,
) -> i32 {
    guarded(|| {
        let Some(link) = link(link_id) else { return ERR_NO_LINK };
        let Some(label) = text(label).filter(|l| blob_label(l)) else { return ERR_ARGUMENT };
        let source = match FFI_SERVER.retrieve_handle::<FfiVideoSource>(source_handle) {
            Ok(source) => source.source.clone(),
            Err(_) => return ERR_ARGUMENT,
        };
        let track = match source {
            RtcVideoSource::Native(source) => {
                link.runtime.pc_factory().create_video_track(&label, source)
            }
            #[allow(unreachable_patterns)]
            _ => return ERR_ARGUMENT,
        };
        link.add_track(&label, MediaStreamTrack::Video(track))
    })
}

fn blob_label(label: &str) -> bool {
    !label.is_empty()
        && label != "-"
        && label.len() <= 32
        && label.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// Stops sending the track `label`: its sender sends nothing until the same label is added again.
///
/// # Safety
/// `label` must be NUL-terminated UTF-8.
#[no_mangle]
pub unsafe extern "C" fn polar_direct_link_remove(link_id: u64, label: *const c_char) -> i32 {
    guarded(|| {
        let Some(link) = link(link_id) else { return ERR_NO_LINK };
        let Some(label) = text(label) else { return ERR_ARGUMENT };
        // Turned off on its sender, which with its cryptor and section waits for the same label to come back
        // (add_audio, add_video): its section is never another label's, and coming back needs no new description.
        // Its track stays on it until then, sending nothing: one taken off did not send again once put back.
        let turned_off = {
            let _tracks = link.tracks.lock();
            let sender = {
                let state = link.state.lock();
                if state.idle.contains(&label) {
                    return ERR_ARGUMENT;
                }
                state
                    .senders
                    .iter()
                    .find(|(l, _, _)| *l == label)
                    .map(|(_, sender, _)| sender.clone())
            };
            let Some(sender) = sender else { return ERR_ARGUMENT };
            let off = set_active(&sender, false);
            if off {
                link.state.lock().idle.insert(label.clone());
            }
            off
        };
        if turned_off {
            OK
        } else {
            link.fail(&format!("removing {} failed: its encodings would not turn off", label));
            ERR_FAILED
        }
    })
}

/// Reserves a media section of a kind that this side does not send on (yet), for the other side to send
/// in: only the side that offers ever offers, so the offer has to hold a section for whatever the answer
/// may come to send. A track added later of the same kind takes the section over.
#[no_mangle]
pub extern "C" fn polar_direct_link_receive(link_id: u64, video: bool) -> i32 {
    guarded(|| {
        let Some(link) = link(link_id) else { return ERR_NO_LINK };
        let kind = if video { MediaType::Video } else { MediaType::Audio };
        let init = RtpTransceiverInit {
            direction: RtpTransceiverDirection::RecvOnly,
            stream_ids: vec![blob::STREAM.to_string()],
            send_encodings: Vec::new(),
        };
        match link.pc.add_transceiver_for_media(kind, init) {
            Ok(_) => OK,
            Err(error) => {
                link.fail(&format!("a section to receive in could not be added: {}", error));
                ERR_FAILED
            }
        }
    })
}

/// Sends on the link's tracks, or stops sending on all of them for now (and on any added meanwhile),
/// without a new description: for measuring a path before media moves onto it, and leaving it again.
#[no_mangle]
pub extern "C" fn polar_direct_link_set_sending(link_id: u64, sending: bool) -> i32 {
    guarded(|| {
        let Some(link) = link(link_id) else { return ERR_NO_LINK };
        link.set_sending(sending)
    })
}

/// Sets how the media sent under `label` is encoded, as a room's track of the same kind is: its ceiling in bits a
/// second and frames a second (0 for none of the link's own), what gives way under pressure: 0 frames, the
/// picture's size kept; 1 the size, its frames kept; 2 both in turn; and how many times smaller than its source a
/// video is sent (1 or less: its own size), for a receiver that asked for less. Applies at once, sending or not;
/// for a microphone only the ceiling counts.
///
/// # Safety
/// `label` must be NUL-terminated UTF-8.
#[no_mangle]
pub unsafe extern "C" fn polar_direct_link_set_encoding(
    link_id: u64,
    label: *const c_char,
    max_bitrate: u64,
    max_framerate: f64,
    degradation: i32,
    scale_down_by: f64,
) -> i32 {
    guarded(|| {
        let Some(link) = link(link_id) else { return ERR_NO_LINK };
        let Some(label) = text(label) else { return ERR_ARGUMENT };
        let preference = match degradation {
            0 => DegradationPreference::MaintainResolution,
            1 => DegradationPreference::MaintainFramerate,
            2 => DegradationPreference::Balanced,
            _ => return ERR_ARGUMENT,
        };
        let result = {
            let _tracks = link.tracks.lock();
            let sender = {
                let state = link.state.lock();
                state
                    .senders
                    .iter()
                    .find(|(l, _, _)| *l == label)
                    .map(|(_, sender, _)| sender.clone())
            };
            let Some(sender) = sender else { return ERR_ARGUMENT };
            // Outside the state's lock, as set_active: a sender's parameters are set on the signaling thread.
            let mut parameters = sender.parameters();
            for encoding in parameters.encodings.iter_mut() {
                encoding.max_bitrate = (max_bitrate > 0).then_some(max_bitrate);
                encoding.max_framerate = (max_framerate > 0.0).then_some(max_framerate);
                encoding.scale_resolution_down_by = (scale_down_by > 1.0).then_some(scale_down_by);
            }
            parameters.set_degradation_preference(preference);
            sender.set_parameters(parameters)
        };
        match result {
            Ok(()) => OK,
            Err(error) => {
                link.fail(&format!("encoding {} could not be set: {}", label, error));
                ERR_FAILED
            }
        }
    })
}

/// Sets the ceiling of a microphone the room publishes, in bits a second, at once and with no new description:
/// a call's quality changed in the middle of it (Polar #946), which a new publication would cut. 0 removes it.
#[no_mangle]
pub extern "C" fn polar_track_set_audio_bitrate(track_handle: u64, max_bitrate: u64) -> i32 {
    guarded(|| {
        let sender = match FFI_SERVER.retrieve_handle::<FfiTrack>(track_handle) {
            Ok(track) => match &track.track {
                Track::LocalAudio(audio) => audio.rtp_sender(),
                _ => return ERR_ARGUMENT,
            },
            Err(_) => return ERR_ARGUMENT,
        };
        let Some(sender) = sender else { return ERR_ARGUMENT };
        let mut parameters = sender.parameters();
        for encoding in parameters.encodings.iter_mut() {
            encoding.max_bitrate = (max_bitrate > 0).then_some(max_bitrate);
        }
        match sender.set_parameters(parameters) {
            Ok(()) => OK,
            Err(error) => {
                log::warn!("a microphone's bitrate could not be set: {}", error);
                ERR_FAILED
            }
        }
    })
}

/// Restarts the room's publisher connection's bandwidth estimate from `bps` (Polar #946): after a call's
/// media came back from a direct path, the room's estimate is what audio alone needed meanwhile, and the
/// camera climbed back from there for twenty seconds and more. 0 leaves the estimate be.
#[no_mangle]
pub extern "C" fn polar_room_set_start_bitrate(room_handle: u64, bps: u64) -> i32 {
    guarded(|| {
        let room = match FFI_SERVER.retrieve_handle::<FfiRoom>(room_handle) {
            Ok(room) => room,
            Err(_) => return ERR_ARGUMENT,
        };
        if bps == 0 {
            return OK;
        }
        match room.inner.room.set_publisher_bitrate(BitrateSettings {
            start_bitrate_bps: Some(bps),
            ..Default::default()
        }) {
            Ok(()) => OK,
            Err(error) => {
                log::warn!("the room's start bitrate could not be set: {}", error);
                ERR_FAILED
            }
        }
    })
}

/// Sets the key `index` of `identity`: this side's encrypts, the far side's decrypts.
///
/// # Safety
/// `identity` must be NUL-terminated UTF-8, `key` valid for `key_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn polar_direct_link_set_key(
    link_id: u64,
    identity: *const c_char,
    index: i32,
    key: *const u8,
    key_len: usize,
) -> i32 {
    guarded(|| {
        let Some(link) = link(link_id) else { return ERR_NO_LINK };
        let (Some(identity), Some(key)) = (text(identity), bytes(key, key_len)) else {
            return ERR_ARGUMENT;
        };
        if key.is_empty() || !(0..DEFAULT_KEY_RING_SIZE).contains(&index) {
            return ERR_ARGUMENT;
        }
        if link.keys.set_key(identity, index, key.to_vec()) {
            OK
        } else {
            ERR_FAILED
        }
    })
}

/// Encrypts what this side sends with its key `index` from now on, and on tracks added later.
#[no_mangle]
pub extern "C" fn polar_direct_link_set_key_index(link_id: u64, index: i32) -> i32 {
    guarded(|| {
        let Some(link) = link(link_id) else { return ERR_NO_LINK };
        if !(0..DEFAULT_KEY_RING_SIZE).contains(&index) {
            return ERR_ARGUMENT;
        }
        let mut state = link.state.lock();
        state.key_index = index;
        for (_, _, cryptor) in &state.senders {
            cryptor.set_key_index(index);
        }
        OK
    })
}

/// Starts an offer (with new ICE credentials when `ice_restart`); its blob comes as a gathered
/// event once every candidate is in.
#[no_mangle]
pub extern "C" fn polar_direct_link_offer(link_id: u64, ice_restart: bool) -> i32 {
    guarded(|| {
        let Some(link) = link(link_id) else { return ERR_NO_LINK };
        FFI_SERVER.async_runtime.spawn(link.offer(ice_restart));
        OK
    })
}

/// Takes the far side's blob: an answer completes this side's offer; an offer is answered, and the
/// answer's blob comes as a gathered event.
///
/// # Safety
/// `blob` must be valid for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn polar_direct_link_accept(
    link_id: u64,
    blob_bytes: *const u8,
    len: usize,
) -> i32 {
    guarded(|| {
        let Some(link) = link(link_id) else { return ERR_NO_LINK };
        let Some(text) = bytes(blob_bytes, len).and_then(|b| std::str::from_utf8(b).ok()) else {
            return ERR_ARGUMENT;
        };
        let remote = match blob::parse(text) {
            Ok(remote) => remote,
            Err(error) => {
                link.fail(&format!("the far side's blob was not understood: {}", error));
                return ERR_ARGUMENT;
            }
        };
        FFI_SERVER.async_runtime.spawn(link.accept(remote));
        OK
    })
}

/// Restarts the link's bandwidth estimate from `bps`: what is known of the path already, where the
/// estimator would begin far under it and its encoders with small frames. 0 leaves the estimate be.
#[no_mangle]
pub extern "C" fn polar_direct_link_set_start_bitrate(link_id: u64, bps: u64) -> i32 {
    guarded(|| {
        let Some(link) = link(link_id) else { return ERR_NO_LINK };
        if bps == 0 {
            return OK;
        }
        match link
            .pc
            .set_bitrate(BitrateSettings { start_bitrate_bps: Some(bps), ..Default::default() })
        {
            Ok(()) => OK,
            Err(error) => {
                log::warn!("direct link {}: start bitrate not set: {}", link_id, error);
                ERR_FAILED
            }
        }
    })
}

/// Asks for the selected path's numbers; they come as a stats event with `request`.
#[no_mangle]
pub extern "C" fn polar_direct_link_stats(link_id: u64, request: u64) -> i32 {
    guarded(|| {
        let Some(link) = link(link_id) else { return ERR_NO_LINK };
        FFI_SERVER.async_runtime.spawn(link.stats(request));
        OK
    })
}
