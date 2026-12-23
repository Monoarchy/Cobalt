use anyhow::{Context, Result};
use axum::{
    body::Bytes,
    extract::{DefaultBodyLimit, Query, State},
    http::{header, StatusCode},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use axum_server::tls_rustls::RustlsConfig;
use parking_lot::RwLock;
use serde::Deserialize;
use serde_json::{json, Value};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tower_http::cors::CorsLayer;

use crate::config::{
    default_lora_adapters_dir, default_models_dir_for_engine, discover_lora_adapters, expand_tilde,
    EngineCategory, EngineKind, HomeCategory, KvCacheType, NgramStorageMode, SavedModelConfig,
};
use crate::engines::{detect_engines, install_engine_script, DetectedEngine};
use crate::hwdb::{
    load_or_scan_hardware, recommended_engines_for_model, scan_and_save_hardware, HardwareProfile,
    HardwareTier, ModelEngineOption,
};
use crate::memdb::{ctx_stop_index, estimate_context_memory_with_options, CTX_STOPS};
use crate::models::{
    discover_models, discover_models_for_home_category, format_bytes, DiscoveredModel,
};
use crate::monitor::{sample_metrics, SystemMetrics};
use crate::proxy::AppState;
use crate::session::{
    clear_session_snapshot, remove_webapp_pid, save_session_snapshot, tls_dir, BackendSlotSnapshot,
    SessionScreen, SessionSnapshot,
};

const WEBAPP_HTML: &str = include_str!("webapp.html");

const TTS_SCENES: &[(&str, &str)] = &[
    ("Quiet room", "Audio is recorded from a quiet room."),
    (
        "Studio mic",
        "Audio is recorded in a treated studio with a close condenser microphone.",
    ),
    (
        "Warm podcast",
        "Warm conversational podcast recording with crisp vocal presence.",
    ),
    (
        "Expressive",
        "Expressive, natural storytelling delivery in a quiet room.",
    ),
    (
        "Outdoor",
        "Natural voice recorded outdoors with faint ambient air.",
    ),
];
const TTS_TOPK_STOPS: &[u32] = &[0, 20, 50, 100];
const TTS_RAS_STOPS: &[u32] = &[0, 5, 7, 10];

const TTS_LANGUAGES_HIGGS: &[(&str, &str)] = &[
    ("en", "English"),
    ("zh", "Chinese"),
    ("de", "German"),
    ("ko", "Korean"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("ja", "Japanese"),
    ("it", "Italian"),
    ("pt", "Portuguese"),
    ("ru", "Russian"),
];

const TTS_LANGUAGES_XTTS: &[(&str, &str)] = &[
    ("en", "English"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("de", "German"),
    ("it", "Italian"),
    ("pt", "Portuguese"),
    ("pl", "Polish"),
    ("tr", "Turkish"),
    ("ru", "Russian"),
    ("nl", "Dutch"),
    ("cs", "Czech"),
    ("ar", "Arabic"),
    ("zh-cn", "Chinese"),
    ("hu", "Hungarian"),
    ("ko", "Korean"),
    ("ja", "Japanese"),
    ("hi", "Hindi"),
];

const fn tts_languages_for_engine(engine: EngineKind) -> &'static [(&'static str, &'static str)] {
    match engine {
        EngineKind::Xtts => TTS_LANGUAGES_XTTS,
        _ => TTS_LANGUAGES_HIGGS,
    }
}

#[derive(Clone)]
struct PendingTtsRequest {
    text: String,
    voice: String,
    voice_mode: String,
    language: String,
    language_label: String,
    temp: f64,
    top_p: f64,
    top_k: u32,
    ras_win_len: u32,
    scene_desc: String,
    stream: bool,
    /// Optional isolated demo model (if set and different from the active port model,
    /// runs via `audiocpp_cli` without touching the running model on port 8082).
    demo_model_id: Option<String>,
    demo_model_file: Option<PathBuf>,
}

struct TtsVoiceCatalog {
    builtin: Vec<String>,
    clone: Vec<String>,
    supports_builtin: bool,
    supports_clone: bool,
}

const QWEN3_BUILTIN_SPEAKERS: &[&str] = &[
    "ryan", "vivian", "serena", "aiden", "dylan", "eric", "ono_anna", "sohee", "uncle_fu",
];

/// Folder holding user voice-emulation reference clips (`~/cobalt-server/voices/`).
/// Every TTS engine (Higgs `--voices-dir`, audio.cpp `--voice-dir`, the proxy) reads voices from here.
pub(crate) fn voices_dir() -> PathBuf {
    crate::config::home_dir().join("cobalt-server/voices")
}

/// Hidden sidecar mapping voice file stems -> user-facing display names.
fn voice_names_path() -> PathBuf {
    voices_dir().join(".voice-names.json")
}

fn load_voice_names() -> serde_json::Map<String, Value> {
    std::fs::read_to_string(voice_names_path())
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default()
}

fn voice_label_from(names: &serde_json::Map<String, Value>, stem: &str) -> String {
    names
        .get(stem)
        .and_then(|m| {
            m.get("name")
                .and_then(|n| n.as_str())
                .or_else(|| m.as_str())
        })
        .map(|n| n.trim().to_string())
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| stem.to_string())
}

/// Sort voice stems alphabetically by their display name (case-insensitive).
fn sort_voices_by_label(stems: &mut [String]) {
    let names = load_voice_names();
    stems.sort_by_key(|s| (voice_label_from(&names, s).to_lowercase(), s.to_lowercase()));
}

/// Filesystem-safe slug for an imported voice name ("Grandpa Joe" -> "`grandpa_joe`").
pub(crate) fn voice_slug(name: &str) -> String {
    let mut out = String::new();
    for c in name.trim().chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
        } else if (c == ' ' || c == '_' || c == '-' || c == '.')
            && !out.ends_with('_')
            && !out.is_empty()
        {
            out.push('_');
        }
    }
    out.trim_end_matches('_').chars().take(48).collect()
}

/// Parsed metadata & byte offsets for a RIFF/WAVE buffer.
pub(crate) struct WavMeta {
    pub audio_format: u16,
    pub channels: u16,
    pub sample_rate: u32,
    pub byte_rate: u32,
    pub block_align: u16,
    pub bits_per_sample: u16,
    pub fmt_chunk_start: usize,
    pub fmt_chunk_size: usize,
    pub data_start: usize,
    pub data_len: usize,
    pub duration_s: f64,
}

#[expect(
    clippy::cast_precision_loss,
    reason = "byte counts converted to f64 for display-only GiB formatting"
)]
const fn bytes_to_gb(bytes: u64) -> f64 {
    (bytes as f64) / 1_073_741_824.0
}

struct WavFmtChunk {
    audio_format: u16,
    channels: u16,
    sample_rate: u32,
    byte_rate: u32,
    block_align: u16,
    bits_per_sample: u16,
    fmt_start: usize,
    fmt_size: usize,
}

pub(crate) fn parse_wav_meta(bytes: &[u8]) -> Result<WavMeta, String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("This is not a WAV file. Please upload a .wav clip (RIFF/WAVE).".into());
    }
    let mut pos = 12usize;
    let mut fmt: Option<WavFmtChunk> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let data_start = pos + 8;
        if id == b"fmt " && data_start + 16 <= bytes.len() {
            let audio_format = u16::from_le_bytes([bytes[data_start], bytes[data_start + 1]]);
            let ch = u16::from_le_bytes([bytes[data_start + 2], bytes[data_start + 3]]);
            let sr = u32::from_le_bytes([
                bytes[data_start + 4],
                bytes[data_start + 5],
                bytes[data_start + 6],
                bytes[data_start + 7],
            ]);
            let br = u32::from_le_bytes([
                bytes[data_start + 8],
                bytes[data_start + 9],
                bytes[data_start + 10],
                bytes[data_start + 11],
            ]);
            let ba = u16::from_le_bytes([bytes[data_start + 12], bytes[data_start + 13]]);
            let bps = u16::from_le_bytes([bytes[data_start + 14], bytes[data_start + 15]]);
            let fmt_sz = size.min(bytes.len().saturating_sub(data_start));
            fmt = Some(WavFmtChunk {
                audio_format,
                channels: ch,
                sample_rate: sr,
                byte_rate: br,
                block_align: ba,
                bits_per_sample: bps,
                fmt_start: data_start,
                fmt_size: fmt_sz,
            });
        } else if id == b"data" {
            let WavFmtChunk {
                audio_format,
                channels: ch,
                sample_rate: sr,
                byte_rate: br,
                block_align: ba,
                bits_per_sample: bps,
                fmt_start,
                fmt_size: fmt_sz,
            } = fmt.ok_or("WAV file is missing its 'fmt ' chunk.")?;
            if br == 0 || sr == 0 || ch == 0 {
                return Err("WAV file has an invalid audio format header.".into());
            }
            let avail = bytes.len() - data_start;
            let data_len = if size == 0 || size == 0xFFFF_FFFF || size > avail {
                avail
            } else {
                size
            };
            #[expect(
                clippy::cast_precision_loss,
                reason = "WAV payload byte count fits well within f64 mantissa for duration display"
            )]
            let duration_s = data_len as f64 / f64::from(br);
            return Ok(WavMeta {
                audio_format,
                channels: ch,
                sample_rate: sr,
                byte_rate: br,
                block_align: ba.max(1),
                bits_per_sample: bps,
                fmt_chunk_start: fmt_start,
                fmt_chunk_size: fmt_sz,
                data_start,
                data_len,
                duration_s,
            });
        }
        let next = data_start.saturating_add(size).saturating_add(size & 1);
        if next <= pos {
            break;
        }
        pos = next;
    }
    Err("WAV file has no audio data chunk.".into())
}

/// Parse a RIFF/WAVE header and return (`duration_s`, `sample_rate`, channels).
pub(crate) fn wav_info(bytes: &[u8]) -> Result<(f64, u32, u16), String> {
    let m = parse_wav_meta(bytes)?;
    Ok((m.duration_s, m.sample_rate, m.channels))
}

/// Decode one mono sample at `offset` in `pcm` normalized to `[-1.0, 1.0]`.
#[expect(
    clippy::cast_precision_loss,
    reason = "24/32-bit PCM sample normalization to f32 for speech-window energy scoring"
)]
fn decode_wav_sample_norm(pcm: &[u8], offset: usize, audio_format: u16, bps: u16) -> Option<f32> {
    match (audio_format, bps) {
        (1, 8) if offset < pcm.len() => Some((f32::from(pcm[offset]) - 128.0) / 128.0),
        (1, 16) if offset + 2 <= pcm.len() => {
            let v = i16::from_le_bytes([pcm[offset], pcm[offset + 1]]);
            Some(f32::from(v) / 32768.0)
        }
        (1, 24) if offset + 3 <= pcm.len() => {
            let raw = (i32::from(pcm[offset]) << 8)
                | (i32::from(pcm[offset + 1]) << 16)
                | (i32::from(pcm[offset + 2]) << 24);
            Some((raw >> 8) as f32 / 8_388_608.0)
        }
        (1, 32) if offset + 4 <= pcm.len() => {
            let v = i32::from_le_bytes([
                pcm[offset],
                pcm[offset + 1],
                pcm[offset + 2],
                pcm[offset + 3],
            ]);
            Some(v as f32 / 2_147_483_600.0)
        }
        (3, 32) if offset + 4 <= pcm.len() => {
            let v = f32::from_le_bytes([
                pcm[offset],
                pcm[offset + 1],
                pcm[offset + 2],
                pcm[offset + 3],
            ]);
            Some(if v.is_finite() {
                v.clamp(-1.0, 1.0)
            } else {
                0.0
            })
        }
        _ => None,
    }
}

fn compute_hop_rms_peak(
    pcm: &[u8],
    meta: &WavMeta,
    total_frames: usize,
    hop_frames: usize,
    n_hops: usize,
) -> (Vec<f32>, Vec<f32>) {
    let ba = usize::from(meta.block_align);
    let ch = usize::from(meta.channels);
    let bytes_per_sample = usize::from((meta.bits_per_sample / 8).max(1));
    // Subsample within each 250ms hop (~160 samples per hop) for instant scanning even on 10-min files.
    let stride = (hop_frames / 160).max(1);
    let mut hop_rms = Vec::with_capacity(n_hops);
    let mut hop_peak = Vec::with_capacity(n_hops);
    for h in 0..n_hops {
        let f0 = h * hop_frames;
        let f1 = (f0 + hop_frames).min(total_frames);
        let mut sum_sq = 0.0f64;
        let mut peak = 0.0f32;
        let mut count = 0u32;
        let mut f = f0;
        while f < f1 {
            let frame_off = f * ba;
            let mut mono = 0.0f32;
            let mut valid_ch = 0u16;
            for c in 0..ch {
                if let Some(s) = decode_wav_sample_norm(
                    pcm,
                    frame_off + c * bytes_per_sample,
                    meta.audio_format,
                    meta.bits_per_sample,
                ) {
                    mono += s;
                    valid_ch = valid_ch.saturating_add(1);
                }
            }
            if valid_ch > 0 {
                let v = mono / f32::from(valid_ch);
                let a = v.abs();
                if a > peak {
                    peak = a;
                }
                sum_sq = f64::mul_add(f64::from(v), f64::from(v), sum_sq);
                count = count.saturating_add(1);
            }
            f += stride;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "normalized RMS energy in [0.0, 1.0] fits cleanly in f32"
        )]
        let rms = if count > 0 {
            (sum_sq / f64::from(count)).sqrt() as f32
        } else {
            0.0
        };
        hop_rms.push(rms);
        hop_peak.push(peak);
    }
    (hop_rms, hop_peak)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "hop counts in the 10-second speech window are small integers fitting exactly in f64"
)]
fn select_best_window_hop(hop_rms: &[f32], hop_peak: &[f32], win_hops: usize) -> usize {
    let n_hops = hop_rms.len();
    // Dynamic speech threshold from median of non-silent hops.
    let mut nz: Vec<f32> = hop_rms.iter().copied().filter(|&r| r > 0.005).collect();
    nz.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = if nz.is_empty() {
        0.05
    } else {
        nz[nz.len() / 2]
    };
    let speech_thresh = (med * 0.25).max(0.012);

    let mut best_h = (n_hops - win_hops) / 2;
    let mut best_score = f64::NEG_INFINITY;
    for start_h in 0..=(n_hops - win_hops) {
        let slice_r = &hop_rms[start_h..start_h + win_hops];
        let slice_p = &hop_peak[start_h..start_h + win_hops];
        let mut active = 0usize;
        let mut clipped = 0usize;
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        for i in 0..win_hops {
            let r = f64::from(slice_r[i]);
            if slice_r[i] >= speech_thresh {
                active += 1;
            }
            if slice_p[i] >= 0.99 {
                clipped += 1;
            }
            sum += r;
            sum_sq = r.mul_add(r, sum_sq);
        }
        let active_frac = active as f64 / win_hops as f64;
        let mean = sum / win_hops as f64;
        let var = mean.mul_add(-mean, sum_sq / win_hops as f64).max(0.0);
        let std = var.sqrt();
        let clip_frac = clipped as f64 / win_hops as f64;
        // Reward dense, steady speech; softly penalize silence, clipping, and erratic spikes.
        let steady = if mean > 1e-4 {
            1.0 / (1.0 + (std / mean))
        } else {
            0.0
        };
        let energy_bonus = (mean * 4.0).min(0.35);
        let score = clip_frac.mul_add(
            -0.8,
            f64::mul_add(steady, 0.5, active_frac * 2.0) + energy_bonus,
        );
        if score > best_score {
            best_score = score;
            best_h = start_h;
        }
    }
    best_h
}

/// If a WAV is longer than `VOICE_CLIP_AUTO_TRIM_ABOVE_S`, automatically extract the cleanest
/// `VOICE_CLIP_TARGET_S`-second speech window (steady speech energy, skipping silence & clipping)
/// and return `(wav_bytes, trimmed, start_s, final_duration_s)`.
pub(crate) fn extract_best_speech_window_wav(
    bytes: &[u8],
) -> Result<(Vec<u8>, bool, f64, f64), String> {
    let meta = parse_wav_meta(bytes)?;
    if meta.duration_s <= VOICE_CLIP_AUTO_TRIM_ABOVE_S {
        return Ok((bytes.to_vec(), false, 0.0, meta.duration_s));
    }

    let ba = usize::from(meta.block_align);
    let total_frames = meta.data_len / ba;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "sample_rate and VOICE_CLIP_TARGET_S are positive and bounded"
    )]
    let target_frames = (f64::from(meta.sample_rate) * VOICE_CLIP_TARGET_S).round() as usize;
    if total_frames <= target_frames {
        return Ok((bytes.to_vec(), false, 0.0, meta.duration_s));
    }

    let pcm = &bytes[meta.data_start..meta.data_start + total_frames * ba];
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "sample_rate * 0.25 is positive and bounded"
    )]
    let hop_frames = (f64::from(meta.sample_rate) * 0.25).round().max(1.0) as usize; // 250ms hops
    let n_hops = total_frames / hop_frames;
    let win_hops = (target_frames / hop_frames).max(1);

    let can_decode = matches!(
        (meta.audio_format, meta.bits_per_sample),
        (1, 8 | 16 | 24 | 32) | (3, 32)
    );

    let best_start_frame = if can_decode && n_hops > win_hops {
        let (hop_rms, hop_peak) =
            compute_hop_rms_peak(pcm, &meta, total_frames, hop_frames, n_hops);
        select_best_window_hop(&hop_rms, &hop_peak, win_hops) * hop_frames
    } else {
        // Non-PCM WAV fallback: take the middle 10s aligned to block_align.
        (total_frames - target_frames) / 2
    };

    let byte_off = best_start_frame * ba;
    let slice_len = target_frames * ba;
    let slice_bytes = &pcm[byte_off..byte_off + slice_len];
    let fmt_bytes = &bytes[meta.fmt_chunk_start..meta.fmt_chunk_start + meta.fmt_chunk_size];
    let fmt_pad = fmt_bytes.len() & 1;
    let data_pad = slice_bytes.len() & 1;
    let fmt_len_u32 = u32::try_from(fmt_bytes.len())
        .map_err(|_| "WAV fmt chunk exceeds 4 GiB RIFF limit.".to_string())?;
    let slice_len_u32 = u32::try_from(slice_bytes.len())
        .map_err(|_| "Trimmed WAV data exceeds 4 GiB RIFF limit.".to_string())?;
    let riff_size =
        u32::try_from(4 + 8 + fmt_bytes.len() + fmt_pad + 8 + slice_bytes.len() + data_pad)
            .map_err(|_| "Trimmed WAV exceeds 4 GiB RIFF limit.".to_string())?;

    let mut out = Vec::with_capacity(8 + riff_size as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&fmt_len_u32.to_le_bytes());
    out.extend_from_slice(fmt_bytes);
    if fmt_pad == 1 {
        out.push(0);
    }
    out.extend_from_slice(b"data");
    out.extend_from_slice(&slice_len_u32.to_le_bytes());
    out.extend_from_slice(slice_bytes);
    if data_pad == 1 {
        out.push(0);
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "WAV frame and byte offsets fit well within f64 mantissa for UI display"
    )]
    let (start_s, final_s) = (
        best_start_frame as f64 / f64::from(meta.sample_rate),
        slice_len as f64 / f64::from(meta.byte_rate),
    );
    Ok((out, true, start_s, final_s))
}

/// Detect whether a byte buffer looks like an MP3 file (`ID3v2` header or MPEG frame sync).
pub(crate) fn looks_like_mp3(bytes: &[u8]) -> bool {
    if bytes.len() >= 3 && &bytes[0..3] == b"ID3" {
        return true;
    }
    if bytes.len() >= 2 && bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0 {
        return true;
    }
    false
}

/// Decode an MP3 buffer in pure Rust (via `symphonia`) into a standard 16-bit PCM RIFF/WAVE buffer.
/// Caps decoded audio at `VOICE_CLIP_MAX_S + 2.0` seconds to bound memory on malformed files.
pub(crate) fn decode_mp3_to_wav(bytes: Vec<u8>) -> Result<Vec<u8>, String> {
    use symphonia::core::audio::SampleBuffer;
    use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
    use symphonia::core::errors::Error as SymphoniaError;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::{MediaSourceStream, MediaSourceStreamOptions};
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;

    let cursor = std::io::Cursor::new(bytes);
    let mss = MediaSourceStream::new(Box::new(cursor), MediaSourceStreamOptions::default());
    let mut hint = Hint::new();
    hint.with_extension("mp3");

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| format!("Could not read MP3 file: {e}"))?;

    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| "MP3 file contains no decodable audio track.".to_string())?;
    let track_id = track.id;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| format!("Unsupported MP3 codec: {e}"))?;

    let mut sample_rate: u32 = track.codec_params.sample_rate.unwrap_or(0);
    let mut channels: u16 = track
        .codec_params
        .channels
        .map_or(0, |c| u16::try_from(c.count()).unwrap_or(0));
    let mut pcm_i16: Vec<i16> = Vec::new();
    let mut sample_buf: Option<SampleBuffer<i16>> = None;

    while let Ok(packet) = format.next_packet() {
        if packet.track_id() != track_id {
            continue;
        }
        let audio_ref = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(_) => break,
        };
        let spec = *audio_ref.spec();
        if sample_rate == 0 {
            sample_rate = spec.rate;
        }
        if channels == 0 {
            channels = u16::try_from(spec.channels.count()).unwrap_or(0);
        }
        let buf = sample_buf
            .get_or_insert_with(|| SampleBuffer::<i16>::new(audio_ref.capacity() as u64, spec));
        if buf.capacity() < audio_ref.frames() * spec.channels.count() {
            *buf = SampleBuffer::<i16>::new(audio_ref.capacity() as u64, spec);
        }
        buf.copy_interleaved_ref(audio_ref);
        pcm_i16.extend_from_slice(buf.samples());

        if sample_rate > 0 && channels > 0 {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "VOICE_CLIP_MAX_S and sample_rate are positive and bounded"
            )]
            let max_frames = ((VOICE_CLIP_MAX_S + 2.0) * f64::from(sample_rate)) as usize;
            let max_samples = max_frames.saturating_mul(usize::from(channels));
            if pcm_i16.len() > max_samples {
                return Err(format!(
                    "MP3 is longer than {:.0} minutes. Please upload a shorter recording.",
                    VOICE_CLIP_MAX_S / 60.0
                ));
            }
        }
    }

    if pcm_i16.is_empty() || sample_rate == 0 || channels == 0 {
        return Err("MP3 file decoded to empty audio.".into());
    }

    let data_len = u32::try_from(pcm_i16.len().saturating_mul(2))
        .map_err(|_| "Decoded MP3 exceeds 4 GiB WAV limit.".to_string())?;
    let block_align = channels * 2;
    let byte_rate = sample_rate * u32::from(block_align);
    let mut wav = Vec::with_capacity(44 + data_len as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&channels.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    for s in pcm_i16 {
        wav.extend_from_slice(&s.to_le_bytes());
    }
    Ok(wav)
}

pub(crate) const VOICE_CLIP_MIN_S: f64 = 3.0;
pub(crate) const VOICE_CLIP_TARGET_S: f64 = 10.0;
pub(crate) const VOICE_CLIP_AUTO_TRIM_ABOVE_S: f64 = 12.0;
pub(crate) const VOICE_CLIP_MAX_S: f64 = 600.0;

fn discover_tts_voice_catalog(
    engine: EngineKind,
    model_id: Option<&str>,
    model_file: Option<&std::path::Path>,
) -> TtsVoiceCatalog {
    let mid = model_id.unwrap_or("").to_ascii_lowercase();
    let is_qwen3_custom = engine == EngineKind::AudioCpp
        && mid.contains("qwen3")
        && (mid.contains("customvoice")
            || mid.contains("custom_voice")
            || mid.contains("custom-voice"));

    let mut builtin_names: Vec<String> = Vec::new();
    let mut clone_names: Vec<String> = Vec::new();

    if is_qwen3_custom {
        builtin_names.extend(QWEN3_BUILTIN_SPEAKERS.iter().map(ToString::to_string));
        let mut builtin = vec!["random".to_string()];
        builtin.extend(builtin_names);
        return TtsVoiceCatalog {
            builtin,
            clone: Vec::new(),
            supports_builtin: true,
            supports_clone: false,
        };
    }

    // Check model-packaged embeddings (e.g. PocketTTS `embeddings/*.safetensors`).
    if engine == EngineKind::AudioCpp {
        if let Some(mf) = model_file {
            let base_dir = if mf.is_dir() {
                mf
            } else {
                mf.parent().unwrap_or(mf)
            };
            for emb_dir in [
                base_dir.join("embeddings"),
                base_dir.join("english/embeddings"),
            ] {
                if let Ok(rd) = std::fs::read_dir(&emb_dir) {
                    for entry in rd.flatten() {
                        let p = entry.path();
                        if p.extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
                        {
                            if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                                let s = stem.to_string();
                                if !builtin_names.iter().any(|x| x.eq_ignore_ascii_case(&s)) {
                                    builtin_names.push(s);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    builtin_names.sort_by_key(|s| s.to_ascii_lowercase());

    // User reference voices for voice emulation / cloning (`~/cobalt-server/voices/*.wav`).
    let voices_dir = crate::config::home_dir().join("cobalt-server/voices");
    if let Ok(rd) = std::fs::read_dir(&voices_dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            let ext = p
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if matches!(ext.as_str(), "wav" | "mp3" | "flac" | "ogg") {
                if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                    clone_names.push(stem.to_string());
                }
            }
        }
    }
    sort_voices_by_label(&mut clone_names);

    let supports_builtin = !builtin_names.is_empty();
    let supports_clone = !clone_names.is_empty() || !supports_builtin;

    let builtin = if supports_builtin {
        let mut v = vec!["random".to_string()];
        v.extend(builtin_names);
        v
    } else {
        Vec::new()
    };
    let clone = if supports_clone {
        let mut v = vec!["random".to_string(), "none".to_string()];
        v.extend(clone_names);
        v
    } else {
        Vec::new()
    };

    TtsVoiceCatalog {
        builtin,
        clone,
        supports_builtin,
        supports_clone,
    }
}

fn effective_voice_mode(cat: &TtsVoiceCatalog, requested: &str) -> String {
    if cat.supports_builtin && !cat.supports_clone {
        "builtin".to_string()
    } else if !cat.supports_builtin && cat.supports_clone {
        "clone".to_string()
    } else if requested == "builtin" {
        "builtin".to_string()
    } else {
        "clone".to_string()
    }
}

fn resolve_demo_model(
    ui_demo_id: Option<&str>,
    models: &[DiscoveredModel],
    backend_running: bool,
    backend_engine: EngineKind,
    backend_mid: Option<&str>,
    backend_mfile: Option<&std::path::Path>,
    cfg_engine: EngineKind,
) -> (EngineKind, Option<String>, Option<PathBuf>, bool) {
    if let Some(did) = ui_demo_id.filter(|s| !s.trim().is_empty()) {
        if let Some(m) = models.iter().find(|m| m.id == did) {
            let eng = m.config.engine.unwrap_or(cfg_engine);
            let same_as_port = backend_running && backend_mid == Some(m.id.as_str());
            return (eng, Some(m.id.clone()), Some(m.path.clone()), !same_as_port);
        }
    }
    if backend_running && backend_engine.category() == EngineCategory::Tts {
        return (
            backend_engine,
            backend_mid.map(String::from),
            backend_mfile.map(PathBuf::from),
            false,
        );
    }
    // No model running on port: if an audio.cpp model exists, allow previewing the first one in isolation.
    if let Some(m) = models.first() {
        let eng = m.config.engine.unwrap_or(cfg_engine);
        if eng == EngineKind::AudioCpp {
            return (eng, Some(m.id.clone()), Some(m.path.clone()), true);
        }
    }
    (cfg_engine, None, None, false)
}

fn map_qwen3_language(lang: &str) -> &'static str {
    match lang.to_ascii_lowercase().as_str() {
        "en" | "en-us" | "en-gb" => "english",
        "zh" | "zh-cn" | "zh-tw" => "chinese",
        "de" => "german",
        "ko" => "korean",
        "es" => "spanish",
        "fr" => "french",
        "ja" => "japanese",
        "it" => "italian",
        "pt" => "portuguese",
        "ru" => "russian",
        _ => "Auto",
    }
}

fn wav_duration_secs(bytes: &[u8]) -> Option<f64> {
    if bytes.len() < 44 || &bytes[..4] != b"RIFF" {
        return None;
    }
    let byte_rate = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
    if byte_rate == 0 {
        return None;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "WAV payload byte count fits well within f64 mantissa for duration display"
    )]
    let payload_bytes = bytes.len().saturating_sub(44) as f64;
    Some(payload_bytes / f64::from(byte_rate))
}

fn discover_tts_voices() -> Vec<String> {
    discover_tts_voices_for(EngineKind::Higgs, None, None)
}

fn discover_tts_voices_for(
    engine: EngineKind,
    model_id: Option<&str>,
    model_file: Option<&std::path::Path>,
) -> Vec<String> {
    let mid = model_id.unwrap_or("").to_ascii_lowercase();
    if engine == EngineKind::AudioCpp
        && mid.contains("qwen3")
        && (mid.contains("customvoice")
            || mid.contains("custom_voice")
            || mid.contains("custom-voice"))
    {
        return vec![
            "random", "ryan", "vivian", "serena", "aiden", "dylan", "eric", "ono_anna", "sohee",
            "uncle_fu",
        ]
        .into_iter()
        .map(String::from)
        .collect();
    }

    let mut voices = vec!["random".to_string(), "none".to_string()];
    let mut found = Vec::new();
    let voices_dir = crate::config::home_dir().join("cobalt-server/voices");
    if let Ok(rd) = std::fs::read_dir(&voices_dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            let ext = p
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if matches!(ext.as_str(), "wav" | "mp3" | "flac" | "ogg") {
                if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                    found.push(stem.to_string());
                }
            }
        }
    }
    if engine == EngineKind::AudioCpp {
        if let Some(mf) = model_file {
            let base_dir = if mf.is_dir() {
                mf
            } else {
                mf.parent().unwrap_or(mf)
            };
            for emb_dir in [
                base_dir.join("embeddings"),
                base_dir.join("english/embeddings"),
            ] {
                if let Ok(rd) = std::fs::read_dir(&emb_dir) {
                    for entry in rd.flatten() {
                        let p = entry.path();
                        if p.extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
                        {
                            if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                                let s = stem.to_string();
                                if !found.iter().any(|x| x.eq_ignore_ascii_case(&s)) {
                                    found.push(s);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    sort_voices_by_label(&mut found);
    voices.extend(found);
    voices
}

fn installed_engines_only(cfg: &crate::config::CobaltServerConfig) -> Vec<DetectedEngine> {
    let all = detect_engines(cfg);
    let inst: Vec<DetectedEngine> = all.iter().filter(|e| e.installed).cloned().collect();
    if inst.is_empty() {
        all
    } else {
        inst
    }
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "WebUiState holds independent UI/session toggle flags serialized for the web dashboard"
)]
struct WebUiState {
    screen: SessionScreen,
    engines: Vec<DetectedEngine>,
    selected_engine: EngineKind,
    active_home_category: HomeCategory,
    models_dir_input: String,
    setup_ctx_idx: usize,
    setup_kv_cache: KvCacheType,
    models: Vec<DiscoveredModel>,
    selected_model_id: Option<String>,
    engram_options: Vec<(String, Option<PathBuf>)>,
    launch_engine_options: Vec<ModelEngineOption>,
    launch_selected_engine: EngineKind,
    audio_cpu_only: bool,
    audio_vram_limit_mib: u64,
    audio_ram_limit_mib: u64,
    lora_available: Vec<PathBuf>,
    lora_selected: Vec<PathBuf>,
    tts_voices: Vec<String>,
    tts_voice_idx: usize,
    tts_voice_mode: String,
    tts_builtin_voice_idx: usize,
    tts_clone_voice_idx: usize,
    tts_demo_model_id: Option<String>,
    tts_input: String,
    tts_temp_tenths: u32,
    tts_top_p_pct: u32,
    tts_top_k_idx: usize,
    tts_ras_idx: usize,
    tts_scene_idx: usize,
    tts_stream: bool,
    tts_language_idx: usize,
    tts_status: String,
    tts_error: Option<String>,
    tts_pending: Option<PendingTtsRequest>,
    tts_waiter_active: bool,
    tts_synthesizing: bool,
    tts_last_audio_ts: u64,
    hw: HardwareProfile,
    setup_cat_idx: usize,
    setup_rec_idx: usize,
    install_status: String,
    installing: bool,
    metrics: SystemMetrics,
    status_banner: String,
    hostname: String,
}

fn detect_hostname() -> String {
    if let Ok(s) = std::fs::read_to_string("/etc/hostname") {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    if let Ok(out) = std::process::Command::new("hostname").output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let s = s.strip_suffix(".local").unwrap_or(&s).trim().to_string();
            if !s.is_empty() {
                return s;
            }
        }
    }
    "localhost".to_string()
}

pub(crate) struct WebContext {
    pub app: Arc<AppState>,
    ui: RwLock<WebUiState>,
    handle: axum_server::Handle,
}

type BackendSlotList = Vec<(crate::engines::BackendState, Option<u32>)>;
type SnapshotBackendOverride = (BackendSlotList, Vec<String>);

impl WebContext {
    #[expect(
        clippy::too_many_lines,
        reason = "initializes WebUiState fields from either a saved SessionSnapshot or fresh defaults"
    )]
    fn new(
        app: Arc<AppState>,
        initial: Option<SessionSnapshot>,
        handle: axum_server::Handle,
    ) -> Self {
        let cfg = app.config.read().clone();
        let engines = installed_engines_only(&cfg);
        let default_home_cat = HomeCategory::from_engine(cfg.engine);
        let models = discover_models_for_home_category(&cfg, default_home_cat);
        let hostname = detect_hostname();

        let hw = if cfg.setup_complete {
            load_or_scan_hardware()
        } else {
            scan_and_save_hardware()
        };

        let ui = if let Some(snap) = initial {
            let restored_model_cfg = snap
                .selected_model_id
                .as_ref()
                .and_then(|id| cfg.models.get(id).cloned());
            let restored_ctx_idx = restored_model_cfg
                .as_ref()
                .map_or(snap.setup_ctx_idx, |m| ctx_stop_index(m.ctx_size));
            let restored_kv = restored_model_cfg
                .as_ref()
                .and_then(|m| m.kv_cache_type)
                .unwrap_or(snap.setup_kv_cache);
            let entries: Vec<_> = if snap.backends.is_empty() {
                vec![(snap.backend.clone(), snap.backend_pid)]
            } else {
                snap.backends
                    .iter()
                    .map(|b| (b.state.clone(), b.pid))
                    .collect()
            };
            app.supervisor
                .adopt_all_sessions(entries, snap.recent_logs.clone());
            let active_home_category = snap
                .active_home_category
                .unwrap_or_else(|| HomeCategory::from_engine(snap.selected_engine));
            let models = discover_models_for_home_category(&cfg, active_home_category);
            WebUiState {
                screen: snap.screen,
                engines,
                selected_engine: snap.selected_engine,
                active_home_category,
                models_dir_input: snap.models_dir_input,
                setup_ctx_idx: restored_ctx_idx.min(CTX_STOPS.len().saturating_sub(1)),
                setup_kv_cache: restored_kv,
                models,
                selected_model_id: snap.selected_model_id,
                engram_options: Vec::new(),
                launch_engine_options: Vec::new(),
                launch_selected_engine: snap.selected_engine,
                audio_cpu_only: false,
                audio_vram_limit_mib: 0,
                audio_ram_limit_mib: 0,
                lora_available: discover_lora_adapters(&cfg),
                lora_selected: snap.lora_selected,
                tts_voices: discover_tts_voices(),
                tts_voice_idx: snap.tts_voice_idx,
                tts_voice_mode: "clone".to_string(),
                tts_builtin_voice_idx: 0,
                tts_clone_voice_idx: snap.tts_voice_idx,
                tts_demo_model_id: None,
                tts_input: snap.tts_input,
                tts_temp_tenths: snap.tts_temp_tenths,
                tts_top_p_pct: snap.tts_top_p_pct,
                tts_top_k_idx: snap.tts_top_k_idx,
                tts_ras_idx: snap.tts_ras_idx,
                tts_scene_idx: snap.tts_scene_idx,
                tts_stream: snap.tts_stream,
                tts_language_idx: snap.tts_language_idx,
                tts_status: snap.tts_status,
                tts_error: None,
                tts_pending: None,
                tts_waiter_active: false,
                tts_synthesizing: false,
                tts_last_audio_ts: 0,
                hw,
                setup_cat_idx: snap.setup_cat_idx,
                setup_rec_idx: snap.setup_rec_idx,
                install_status: snap.install_status,
                installing: false,
                metrics: sample_metrics(),
                status_banner: snap.status_banner,
                hostname,
            }
        } else {
            let selected_engine = engines.iter().find(|e| e.kind == cfg.engine).map_or_else(
                || engines.first().map_or(cfg.engine, |e| e.kind),
                |e| e.kind,
            );
            let screen = if cfg.setup_complete {
                SessionScreen::SetupEngine
            } else {
                SessionScreen::FirstTimeHardwareScan
            };
            let models_dir_input = if cfg.setup_complete {
                cfg.models_dir.display().to_string()
            } else {
                default_models_dir_for_engine(selected_engine)
                    .display()
                    .to_string()
            };
            let selected_model_id = cfg
                .active_model
                .clone()
                .or_else(|| models.first().map(|m| m.id.clone()));

            WebUiState {
                screen,
                engines,
                selected_engine,
                active_home_category: HomeCategory::from_engine(selected_engine),
                models_dir_input,
                setup_ctx_idx: ctx_stop_index(cfg.ctx_size),
                setup_kv_cache: cfg
                    .active_model
                    .as_ref()
                    .and_then(|id| cfg.models.get(id))
                    .and_then(|m| m.kv_cache_type)
                    .unwrap_or(KvCacheType::Fp16),
                models,
                selected_model_id,
                engram_options: Vec::new(),
                launch_engine_options: Vec::new(),
                launch_selected_engine: selected_engine,
                audio_cpu_only: false,
                audio_vram_limit_mib: 0,
                audio_ram_limit_mib: 0,
                lora_available: discover_lora_adapters(&cfg),
                lora_selected: Vec::new(),
                tts_voices: discover_tts_voices(),
                tts_voice_idx: 0,
                tts_voice_mode: "clone".to_string(),
                tts_builtin_voice_idx: 0,
                tts_clone_voice_idx: 0,
                tts_demo_model_id: None,
                tts_input: String::new(),
                tts_temp_tenths: 1,
                tts_top_p_pct: 96,
                tts_top_k_idx: 2,
                tts_ras_idx: 2,
                tts_scene_idx: 0,
                tts_stream: true,
                tts_language_idx: 0,
                tts_status: "Type text & click Speak (voice: random)".into(),
                tts_error: None,
                tts_pending: None,
                tts_waiter_active: false,
                tts_synthesizing: false,
                tts_last_audio_ts: 0,
                hw,
                setup_cat_idx: 0,
                setup_rec_idx: 0,
                install_status: String::new(),
                installing: false,
                metrics: sample_metrics(),
                status_banner: "Ready — click a model to start, or open /modelconfig".into(),
                hostname,
            }
        };

        Self {
            app,
            ui: RwLock::new(ui),
            handle,
        }
    }

    fn build_snapshot(&self, backend_override: Option<SnapshotBackendOverride>) -> SessionSnapshot {
        let ui = self.ui.read();
        let active_cat = self.app.config.read().engine.category();
        let (slots, recent_logs) = backend_override.unwrap_or_else(|| {
            (
                self.app.supervisor.snapshot_all_slots(),
                self.app.supervisor.recent_logs(500),
            )
        });
        let (backend, backend_pid) = slots
            .iter()
            .find(|(s, _)| s.engine.category() == active_cat)
            .cloned()
            .unwrap_or_else(|| {
                (
                    self.app.supervisor.state_for(active_cat),
                    self.app.supervisor.pid_for(active_cat),
                )
            });
        let backends = slots
            .into_iter()
            .map(|(state, pid)| BackendSlotSnapshot { state, pid })
            .collect();
        SessionSnapshot {
            screen: ui.screen.clone(),
            selected_engine: ui.selected_engine,
            active_home_category: Some(ui.active_home_category),
            selected_model_id: ui.selected_model_id.clone(),
            models_dir_input: ui.models_dir_input.clone(),
            setup_ctx_idx: ui.setup_ctx_idx,
            setup_kv_cache: ui.setup_kv_cache,
            setup_cat_idx: ui.setup_cat_idx,
            setup_rec_idx: ui.setup_rec_idx,
            install_status: ui.install_status.clone(),
            lora_selected: ui.lora_selected.clone(),
            tts_voice_idx: ui.tts_voice_idx,
            tts_input: ui.tts_input.clone(),
            tts_temp_tenths: ui.tts_temp_tenths,
            tts_top_p_pct: ui.tts_top_p_pct,
            tts_top_k_idx: ui.tts_top_k_idx,
            tts_ras_idx: ui.tts_ras_idx,
            tts_scene_idx: ui.tts_scene_idx,
            tts_stream: ui.tts_stream,
            tts_language_idx: ui.tts_language_idx,
            tts_status: ui.tts_status.clone(),
            status_banner: ui.status_banner.clone(),
            backend,
            backend_pid,
            backends,
            recent_logs,
        }
    }

    fn persist_snapshot_best_effort(&self) {
        let snap = self.build_snapshot(None);
        let _unused = save_session_snapshot(&snap);
    }
}

/// Convert days since Unix epoch (1970-01-01) to UTC `(year, month, day)`.
fn unix_days_to_ymd(days: i64) -> (i32, u8, u8) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (
        i32::try_from(year).unwrap_or(2026),
        u8::try_from(m).unwrap_or(1),
        u8::try_from(d).unwrap_or(1),
    )
}

/// Bind a TCP listener on dual-stack `[::]:port` when given `0.0.0.0:port`,
/// falling back to the requested IPv4 address if IPv6 bind fails.
pub(crate) fn bind_dual_stack_tcp(addr: SocketAddr) -> Result<std::net::TcpListener> {
    if addr.ip().is_unspecified() && addr.is_ipv4() {
        let v6_addr = SocketAddr::new(
            std::net::IpAddr::V6(std::net::Ipv6Addr::UNSPECIFIED),
            addr.port(),
        );
        if let Ok(listener) = std::net::TcpListener::bind(v6_addr) {
            return Ok(listener);
        }
    }
    std::net::TcpListener::bind(addr).with_context(|| format!("failed to bind {addr}"))
}

pub(crate) fn ensure_self_signed_tls(hostname: &str) -> Result<(PathBuf, PathBuf)> {
    let dir = tls_dir();
    std::fs::create_dir_all(&dir)?;
    let cert_path = dir.join("cert.pem");
    let key_path = dir.join("key.pem");

    if cert_path.is_file() && key_path.is_file() {
        return Ok((cert_path, key_path));
    }

    let mut sans = vec![
        "localhost".to_string(),
        "127.0.0.1".to_string(),
        "::1".to_string(),
        "0.0.0.0".to_string(),
        "debian.local".to_string(),
        hostname.to_string(),
        format!("{hostname}.local"),
        format!("chat.{hostname}.local"),
        format!("console.{hostname}.local"),
        format!("code.{hostname}.local"),
    ];

    // Also include local LAN IPv4 and non-link-local IPv6 addresses if discoverable via `hostname -I`
    if let Ok(out) = std::process::Command::new("hostname").arg("-I").output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout);
            for tok in s.split_whitespace() {
                let lower = tok.to_ascii_lowercase();
                if lower.starts_with("fe80:") || tok.contains('%') {
                    continue;
                }
                if !sans.iter().any(|x| x == tok) {
                    sans.push(tok.to_string());
                }
            }
        }
    }
    sans.sort();
    sans.dedup();

    let now_secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0_i64, |d| i64::try_from(d.as_secs()).unwrap_or(0));
    let today_days = now_secs.div_euclid(86_400);
    let (nb_y, nb_m, nb_d) = unix_days_to_ymd(today_days - 1);
    let (na_y, na_m, na_d) = unix_days_to_ymd(today_days + 365);

    let key_pair = rcgen::KeyPair::generate().context("failed to generate TLS key pair")?;
    let mut params =
        rcgen::CertificateParams::new(sans).context("failed to build TLS certificate params")?;
    params.not_before = rcgen::date_time_ymd(nb_y, nb_m, nb_d);
    params.not_after = rcgen::date_time_ymd(na_y, na_m, na_d);
    let cert = params
        .self_signed(&key_pair)
        .context("failed to self-sign TLS certificate")?;
    std::fs::write(&cert_path, cert.pem())?;
    std::fs::write(&key_path, key_pair.serialize_pem())?;

    Ok((cert_path, key_path))
}

fn build_webapp_router(
    state: Arc<AppState>,
    initial_session: Option<SessionSnapshot>,
    handle: axum_server::Handle,
) -> Router {
    let ctx = Arc::new(WebContext::new(state, initial_session, handle));

    // Background hardware metrics refresher every 2s
    {
        let ctx_bg = ctx.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(2));
            loop {
                interval.tick().await;
                let m = tokio::task::spawn_blocking(sample_metrics)
                    .await
                    .unwrap_or_default();
                ctx_bg.ui.write().metrics = m;
            }
        });
    }

    Router::new()
        .route("/", get(handle_index))
        .route("/api/web/state", get(handle_state))
        .route("/api/web/action", post(handle_action))
        .route("/api/web/memory-estimate", get(handle_memory_estimate))
        .route("/api/web/tts/last.wav", get(handle_tts_wav))
        .route("/api/web/tts/synth-chunk", post(handle_tts_synth_chunk))
        .route(
            "/api/web/tts/import-voice",
            post(handle_import_voice).layer(DefaultBodyLimit::max(150 * 1024 * 1024)),
        )
        .route("/api/web/client-log", post(handle_client_log))
        .route("/api/web/errors", get(handle_get_errors))
        .route("/api/web/installed-engines", get(handle_installed_engines))
        .route("/api/web/catalog", get(handle_get_catalog))
        .route("/api/web/addons", get(handle_addons_get))
        .route("/api/web/addons/install", post(handle_addons_install))
        .route(
            "/api/web/addons/whisper/config",
            post(handle_whisper_addon_save),
        )
        .route(
            "/api/web/addons/whisper/start",
            post(handle_whisper_addon_start),
        )
        .route(
            "/api/web/addons/whisper/stop",
            post(handle_whisper_addon_stop),
        )
        .route(
            "/api/web/addons/webchat/config",
            post(handle_webchat_addon_save),
        )
        .route(
            "/api/web/addons/webchat/start",
            post(handle_webchat_addon_start),
        )
        .route(
            "/api/web/addons/webchat/stop",
            post(handle_webchat_addon_stop),
        )
        .route("/api/web/addons/chim/config", post(handle_chim_addon_save))
        .route("/api/web/addons/chim/start", post(handle_chim_addon_start))
        .route("/api/web/addons/chim/stop", post(handle_chim_addon_stop))
        .route(
            "/api/web/addons/codeweb/config",
            post(handle_codeweb_addon_save),
        )
        .route(
            "/api/web/addons/codeweb/start",
            post(handle_codeweb_addon_start),
        )
        .route(
            "/api/web/addons/codeweb/stop",
            post(handle_codeweb_addon_stop),
        )
        .route("/api/web/image/generate", post(handle_image_generate))
        .route("/api/web/save-logs", post(handle_save_logs))
        .route("/api/web/clear-logs", post(handle_clear_logs))
        .route("/api/web/handoff", post(handle_handoff))
        .route("/api/web/shutdown", post(handle_shutdown))
        .layer(CorsLayer::permissive())
        .with_state(ctx)
}

pub(crate) async fn run_webapp_server(
    state: Arc<AppState>,
    initial_session: Option<SessionSnapshot>,
    port: u16,
) -> Result<()> {
    #[expect(
        deprecated,
        reason = "ring crypto provider intentionally used to avoid aws-lc-sys cmake dependency"
    )]
    drop(rustls::crypto::ring::default_provider().install_default());

    let hostname = detect_hostname();

    let (cert_path, key_path) = ensure_self_signed_tls(&hostname)?;
    let tls_config = RustlsConfig::from_pem_file(&cert_path, &key_path)
        .await
        .context("failed to load TLS certificate")?;

    let handle = axum_server::Handle::new();
    let router = build_webapp_router(state.clone(), initial_session, handle.clone());

    let addr: SocketAddr = format!("0.0.0.0:{port}").parse()?;
    let std_listener = bind_dual_stack_tcp(addr)?;
    let actual_addr = std_listener.local_addr().unwrap_or(addr);
    state.supervisor.push_log(format!(
        "[cobalt-server] WebApp HTTPS listening on https://{hostname}.local:{port} ({actual_addr})"
    ));

    axum_server::from_tcp_rustls(std_listener, tls_config)
        .handle(handle)
        .serve(router.into_make_service())
        .await?;

    Ok(())
}

/// Serve the WebApp UI over plain HTTP on a pre-bound loopback listener (used by the native GUI).
#[cfg(feature = "gui")]
pub async fn run_webapp_http_server(
    state: Arc<AppState>,
    initial_session: Option<SessionSnapshot>,
    listener: std::net::TcpListener,
    handle: axum_server::Handle,
) -> Result<()> {
    let local_addr = listener.local_addr()?;
    let router = build_webapp_router(state.clone(), initial_session, handle.clone());
    state.supervisor.push_log(format!(
        "[cobalt-server] GUI backend listening on http://{}",
        local_addr
    ));
    axum_server::from_tcp(listener)
        .handle(handle)
        .serve(router.into_make_service())
        .await?;
    Ok(())
}

async fn handle_index() -> impl IntoResponse {
    ([(header::CACHE_CONTROL, "no-store")], Html(WEBAPP_HTML))
}

const fn hw_rules_note(hw: &HardwareProfile) -> &'static str {
    match hw.tier {
        HardwareTier::PascalP100 => {
            "Auto-rules: Tesla P100 (sm_60) → recommends PXA & Scream-P100 · Inkling 2 Mini → 1 GPU · Qwen4 → 2× P100 MoE tuning"
        }
        HardwareTier::PascalSm61 => {
            "Auto-rules: Pascal sm_61 (P40 / GTX 10-series / Titan Xp / Quadro P-series) → recommends PXA"
        }
        HardwareTier::VoltaSm70 => {
            "Auto-rules: Volta sm_70 (Tesla V100 / Quadro GV100) → recommends PXA"
        }
        HardwareTier::NvidiaLowVram => {
            "Auto-rules: NVIDIA ≤8 GB VRAM → recommends ik_llama.cpp (CUDA + CPU hybrid)"
        }
        HardwareTier::AmdRocm => {
            "Auto-rules: Modern AMD (RDNA 3/4 · RX 7000/9000 · Strix Halo) → recommends llama.cpp-rocm (default) & llama.cpp-vulkan"
        }
        HardwareTier::AmdVulkan => {
            "Auto-rules: AMD Polaris / Vega / RDNA 1 → recommends llama.cpp-vulkan"
        }
        HardwareTier::IntelGpu => {
            "Auto-rules: Intel Arc GPU → recommends llama.cpp-vulkan"
        }
        HardwareTier::AppleSilicon => {
            "Auto-rules: Apple Silicon → recommends MLX"
        }
        HardwareTier::CpuRamBound => {
            "Auto-rules: CPU / integrated graphics → recommends ik_llama.cpp with physical-core threading"
        }
        _ if hw.max_single_gpu_vram_mib > 12_288 => {
            "Auto-rules: >12 GiB VRAM per GPU → small models stream off 1 GPU by default"
        }
        _ => "Auto-rules: Tensor Core GPU detected → full GPU offload enabled",
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "serializes the full WebApp dashboard state JSON payload in one cohesive snapshot"
)]
fn build_state_json(ctx: &WebContext) -> Value {
    let cfg = ctx.app.config.read().clone();
    let view_cat = cfg.engine.category();
    let mut backend = ctx.app.supervisor.state_for(view_cat);
    let llm_slot = ctx.app.supervisor.state_for(EngineCategory::Llm);
    let mut stt_slot = ctx.app.supervisor.state_for(EngineCategory::Stt);
    let mut tts_slot = ctx.app.supervisor.state_for(EngineCategory::Tts);
    let img_slot = ctx.app.supervisor.state_for(EngineCategory::Image);
    let tts_supervisor_running = tts_slot.running;

    // Reflect running Whisper (:8081) and WebChat (audio.cpp TTS) background addons in the
    // STT and TTS status slots so the WebUI header pills & engine rows show them as Running.
    let whisper_addon = crate::addons::whisper_addon_status(&cfg);
    let webchat_addon = crate::addons::webchat_addon_status(&cfg);
    let chim_addon = crate::chim::chim_addon_status(&cfg);
    let codeweb_addon = crate::codeweb::codeweb_addon_status(&cfg);
    let mut stt_addon_pid: Option<u32> = None;
    let mut stt_managed_by_addon: Option<&'static str> = None;
    if !stt_slot.running && whisper_addon.running {
        stt_slot.running = true;
        stt_slot.engine = EngineKind::Whisper;
        stt_slot.model_id = Some(whisper_addon.model_id.clone());
        stt_addon_pid = whisper_addon.pid;
        stt_managed_by_addon = Some("whisper");
        if view_cat == EngineCategory::Stt {
            backend = stt_slot.clone();
        }
    }
    let mut tts_addon_pid: Option<u32> = None;
    let mut tts_managed_by_addon: Option<&'static str> = None;
    if !tts_slot.running && chim_addon.running && chim_addon.audiocpp_bin_found {
        tts_slot.running = true;
        tts_slot.engine = EngineKind::AudioCpp;
        tts_slot.model_id = Some(chim_addon.tts_model.clone());
        tts_addon_pid = chim_addon.pid;
        tts_managed_by_addon = Some("chim");
        if view_cat == EngineCategory::Tts {
            backend = tts_slot.clone();
        }
    } else if !tts_slot.running
        && webchat_addon.running
        && crate::engines::resolve_audiocpp_cli_bin().is_some()
    {
        tts_slot.running = true;
        tts_slot.engine = EngineKind::AudioCpp;
        let tts_mid = if webchat_addon.tts_model.trim().is_empty() {
            "Qwen3-TTS-12Hz-0.6B-Base".to_string()
        } else {
            webchat_addon.tts_model.clone()
        };
        tts_slot.model_id = Some(tts_mid);
        tts_addon_pid = webchat_addon.pid;
        tts_managed_by_addon = Some("webchat");
        if view_cat == EngineCategory::Tts {
            backend = tts_slot.clone();
        }
    }

    let running_count = [&llm_slot, &stt_slot, &tts_slot, &img_slot]
        .iter()
        .filter(|s| s.running)
        .count();
    let any_running = running_count > 0;
    let logs = ctx.app.supervisor.recent_logs(200);
    let ui = ctx.ui.read();

    let all_detected = detect_engines(&cfg);
    let cats = [
        (EngineCategory::Llm, "LLM (:8080)"),
        (EngineCategory::Stt, "STT (:8081)"),
        (EngineCategory::Tts, "TTS (:8082)"),
        (EngineCategory::Image, "Image/Video/Other (:8083)"),
    ];
    let cur_cat = cats
        .get(ui.setup_cat_idx)
        .map_or(EngineCategory::Llm, |(c, _)| *c);
    let mut recs: Vec<Value> = ui
        .hw
        .tier
        .catalog_engines(cur_cat)
        .into_iter()
        .map(|entry| {
            let installed = all_detected
                .iter()
                .any(|d| d.kind == entry.kind && d.installed);
            json!({
                "engine": entry.kind,
                "display_name": entry.kind.display_name(),
                "reason": entry.reason,
                "recommended": entry.recommended,
                "size_gb": entry.size_gb,
                "installed": installed,
                "category": entry.kind.category().badge(),
                "port": entry.kind.default_port(),
            })
        })
        .collect();
    // Installed first, then not-installed (preserving recommended-first order within each group).
    recs.sort_by_key(|v| !v.get("installed").and_then(Value::as_bool).unwrap_or(false));

    let engines_json: Vec<Value> = ui
        .engines
        .iter()
        .map(|e| {
            json!({
                "kind": e.kind,
                "display_name": e.kind.display_name(),
                "installed": e.installed,
                "detail": e.detail,
                "category": e.kind.category().badge(),
                "category_key": format!("{:?}", e.kind.category()).to_lowercase(),
                "port": e.kind.category().default_port(),
            })
        })
        .collect();

    let models_json: Vec<Value> = ui
        .models
        .iter()
        .map(|m| {
            let engram_name = m
                .config
                .engram_table_file
                .as_ref()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .unwrap_or("None");
            json!({
                "id": m.id,
                "size_bytes": m.size_bytes,
                "size_human": format_bytes(m.size_bytes),
                "is_ngram_folder": m.is_ngram_folder,
                "config": m.config,
                "engram_name": engram_name,
                "ctx_stop_idx": ctx_stop_index(m.config.ctx_size),
                "folder_files": m.folder_files.iter().map(|f| json!({
                    "name": f.name,
                    "path": f.path,
                    "size_bytes": f.size_bytes,
                    "size_human": format_bytes(f.size_bytes),
                })).collect::<Vec<_>>(),
            })
        })
        .collect();

    let is_tts_mode =
        ui.active_home_category == HomeCategory::Tts || cfg.engine.category() == EngineCategory::Tts;

    let active_port = if backend.running {
        if backend.engine.is_llm() {
            cfg.port
        } else {
            backend.engine.default_port()
        }
    } else if cfg.engine.is_llm() {
        cfg.port
    } else {
        cfg.engine.default_port()
    };

    let engram_options_json: Vec<Value> = ui
        .engram_options
        .iter()
        .enumerate()
        .map(|(idx, (label, path))| {
            json!({
                "index": idx,
                "label": label,
                "path": path,
            })
        })
        .collect();

    let lora_available_json: Vec<Value> = ui
        .lora_available
        .iter()
        .map(|p| {
            let name = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("adapter.gguf")
                .to_string();
            let selected = ui.lora_selected.iter().any(|s| s == p);
            json!({
                "path": p,
                "name": name,
                "selected": selected,
            })
        })
        .collect();

    let config_json = json!({
        "host": cfg.host,
        "port": cfg.port,
        "engine": cfg.engine,
        "engine_display": cfg.engine.display_name(),
        "engine_category_badge": cfg.engine.category().badge(),
        "engine_category_key": cfg.engine.category().as_lower(),
        "models_dir": cfg.models_dir,
        "default_models_dir": default_models_dir_for_engine(ui.selected_engine),
        "setup_complete": cfg.setup_complete,
        "active_model": cfg.active_model,
        "lora_dir": default_lora_adapters_dir(),
    });

    let backend_json = json!({
        "running": backend.running,
        "engine": backend.engine,
        "engine_display": backend.engine.display_name(),
        "engine_category_badge": backend.engine.category().badge(),
        "engine_category_key": backend.engine.category().as_lower(),
        "model_id": backend.model_id,
        "ngram_storage": backend.ngram_storage,
        "backend_port": backend.backend_port,
        "last_error": backend.last_error,
    });

    let fmt_slot = |cat: EngineCategory,
                    s: &crate::engines::BackendState,
                    addon_pid: Option<u32>,
                    addon_name: Option<&'static str>| {
        json!({
            "category": cat.as_str(),
            "category_key": cat.as_lower(),
            "badge": cat.badge(),
            "public_port": if cat == EngineCategory::Llm { cfg.port } else { cat.default_port() },
            "backend_port": s.backend_port,
            "pid": ctx.app.supervisor.pid_for(cat).or(addon_pid),
            "running": s.running,
            "engine": s.engine,
            "engine_display": s.engine.display_name(),
            "model_id": s.model_id,
            "ngram_storage": s.ngram_storage,
            "last_error": s.last_error,
            "managed_by_addon": addon_name,
        })
    };
    let all_backends_json = json!({
        "llm": fmt_slot(EngineCategory::Llm, &llm_slot, None, None),
        "stt": fmt_slot(EngineCategory::Stt, &stt_slot, stt_addon_pid, stt_managed_by_addon),
        "tts": fmt_slot(EngineCategory::Tts, &tts_slot, tts_addon_pid, tts_managed_by_addon),
        "image": fmt_slot(EngineCategory::Image, &img_slot, None, None),
    });

    let hw_json = json!({
        "os": ui.hw.os,
        "arch": ui.hw.arch,
        "cpu_model": ui.hw.cpu_model,
        "physical_cores": ui.hw.physical_cores,
        "logical_cores": ui.hw.logical_cores,
        "has_avx2": ui.hw.has_avx2,
        "has_avx512": ui.hw.has_avx512,
        "has_neon": ui.hw.has_neon,
        "has_vulkan": ui.hw.has_vulkan,
        "ram_total_mib": ui.hw.ram_total_mib,
        "gpu_count": ui.hw.gpu_count,
        "gpu_names": ui.hw.gpu_names,
        "gpu_vendor": ui.hw.gpu_vendor,
        "gpu_detect_source": ui.hw.gpu_detect_source,
        "gpu_summary": ui.hw.gpu_summary_line(),
        "total_vram_mib": ui.hw.total_vram_mib,
        "max_single_gpu_vram_mib": ui.hw.max_single_gpu_vram_mib,
        "max_compute_cap": ui.hw.max_compute_cap,
        "tier_name": ui.hw.tier.display_name(),
        "tier_blurb": ui.hw.tier.summary_blurb(),
        "rules_note": hw_rules_note(&ui.hw),
    });

    let (demo_engine, demo_mid, demo_mfile, demo_is_isolated) = resolve_demo_model(
        ui.tts_demo_model_id.as_deref(),
        &ui.models,
        tts_supervisor_running,
        tts_slot.engine,
        if tts_supervisor_running {
            tts_slot.model_id.as_deref()
        } else {
            None
        },
        tts_slot.model_file.as_deref(),
        if cfg.engine.category() == EngineCategory::Tts {
            cfg.engine
        } else {
            tts_slot.engine
        },
    );
    let voice_cat =
        discover_tts_voice_catalog(demo_engine, demo_mid.as_deref(), demo_mfile.as_deref());
    let eff_voice_mode = effective_voice_mode(&voice_cat, &ui.tts_voice_mode);
    let clamped_builtin_idx = if voice_cat.builtin.is_empty() {
        0
    } else {
        ui.tts_builtin_voice_idx.min(voice_cat.builtin.len() - 1)
    };
    let clamped_clone_idx = if voice_cat.clone.is_empty() {
        0
    } else {
        ui.tts_clone_voice_idx.min(voice_cat.clone.len() - 1)
    };
    let effective_voices = if eff_voice_mode == "builtin" && !voice_cat.builtin.is_empty() {
        voice_cat.builtin.clone()
    } else if !voice_cat.clone.is_empty() {
        voice_cat.clone.clone()
    } else {
        discover_tts_voices_for(demo_engine, demo_mid.as_deref(), demo_mfile.as_deref())
    };
    let clamped_voice_idx = ui
        .tts_voice_idx
        .min(effective_voices.len().saturating_sub(1));
    let demo_models: Vec<Value> = ui
        .models
        .iter()
        .filter(|m| m.config.engine.unwrap_or(cfg.engine) == EngineKind::AudioCpp)
        .map(|m| {
            json!({
                "id": m.id,
                "is_port_model": tts_supervisor_running && tts_slot.model_id.as_deref() == Some(m.id.as_str()),
            })
        })
        .collect();
    let tts_langs = tts_languages_for_engine(demo_engine);
    let clamped_lang_idx = ui.tts_language_idx.min(tts_langs.len().saturating_sub(1));

    let voice_names = load_voice_names();
    let clone_voice_labels: Vec<String> = voice_cat
        .clone
        .iter()
        .map(|v| match v.as_str() {
            "random" => "Random Voice".to_string(),
            "none" => "Model Default".to_string(),
            other => voice_label_from(&voice_names, other),
        })
        .collect();

    let tts_json = json!({
        "voices": effective_voices,
        "voice_idx": clamped_voice_idx,
        "builtin_voices": voice_cat.builtin,
        "clone_voice_labels": clone_voice_labels,
        "clone_voices": voice_cat.clone,
        "voices_dir": voices_dir().display().to_string(),
        "voice_clip_min_s": VOICE_CLIP_MIN_S,
        "voice_clip_target_s": VOICE_CLIP_TARGET_S,
        "voice_clip_auto_trim_above_s": VOICE_CLIP_AUTO_TRIM_ABOVE_S,
        "voice_clip_max_s": VOICE_CLIP_MAX_S,
        "supports_builtin": voice_cat.supports_builtin,
        "supports_clone": voice_cat.supports_clone,
        "voice_mode": eff_voice_mode,
        "builtin_voice_idx": clamped_builtin_idx,
        "clone_voice_idx": clamped_clone_idx,
        "demo_model_id": ui.tts_demo_model_id,
        "demo_effective_model_id": demo_mid,
        "demo_is_isolated": demo_is_isolated,
        "demo_models": demo_models,
        "port_model_id": if tts_supervisor_running { tts_slot.model_id.clone() } else { None },
        "languages": tts_langs.iter().map(|(code, label)| json!({ "code": code, "label": label })).collect::<Vec<_>>(),
        "language_idx": clamped_lang_idx,
        "input": ui.tts_input,
        "temp_tenths": ui.tts_temp_tenths,
        "top_p_pct": ui.tts_top_p_pct,
        "top_k_idx": ui.tts_top_k_idx,
        "top_k_stops": TTS_TOPK_STOPS,
        "ras_idx": ui.tts_ras_idx,
        "ras_stops": TTS_RAS_STOPS,
        "scene_idx": ui.tts_scene_idx,
        "scenes": TTS_SCENES.iter().map(|(l, _)| *l).collect::<Vec<_>>(),
        "stream": ui.tts_stream,
        "status": ui.tts_status,
        "error": ui.tts_error,
        "queued": ui.tts_pending.is_some(),
        "synthesizing": ui.tts_synthesizing,
        "last_audio_ts": ui.tts_last_audio_ts,
    });

    let hostname = ui.hostname.clone();
    let screen = ui.screen.clone();
    let status_banner = ui.status_banner.clone();
    let selected_engine = ui.selected_engine;
    let active_home_category = ui.active_home_category;
    let launch_engine_options = ui.launch_engine_options.clone();
    let launch_selected_engine = ui.launch_selected_engine;
    let audio_cpu_only = ui.audio_cpu_only;
    let audio_vram_limit_mib = ui.audio_vram_limit_mib;
    let audio_ram_limit_mib = ui.audio_ram_limit_mib;
    let audio_model_size_bytes = match &screen {
        SessionScreen::SelectAudioMemory { model_id } => ui
            .models
            .iter()
            .find(|m| &m.id == model_id)
            .map_or(0, |m| m.size_bytes),
        _ => 0,
    };
    let models_dir_input = ui.models_dir_input.clone();
    let selected_model_id = ui.selected_model_id.clone();
    let setup_ctx_idx = ui.setup_ctx_idx;
    let setup_kv_cache = ui.setup_kv_cache;
    let lora_selected = ui.lora_selected.clone();
    let setup_cat_idx = ui.setup_cat_idx;
    let setup_rec_idx = ui.setup_rec_idx;
    let install_status = ui.install_status.clone();
    let installing = ui.installing;
    let metrics = ui.metrics.clone();
    drop(ui);

    let home_categories_json: Vec<Value> = HomeCategory::all()
        .into_iter()
        .map(|hc| {
            let slot_cat = hc.engine_category();
            let slot = match slot_cat {
                EngineCategory::Llm => &llm_slot,
                EngineCategory::Stt => &stt_slot,
                EngineCategory::Tts => &tts_slot,
                EngineCategory::Image => &img_slot,
            };
            let cat_models = discover_models_for_home_category(&cfg, hc);
            let installed_engine_count = all_detected
                .iter()
                .filter(|d| {
                    d.installed
                        && match hc {
                            HomeCategory::ComfyUi => d.kind == EngineKind::ComfyUi,
                            HomeCategory::Image => {
                                d.kind.category() == EngineCategory::Image
                                    && d.kind != EngineKind::ComfyUi
                            }
                            _ => d.kind.category() == slot_cat,
                        }
                })
                .count();
            let running_here = slot.running
                && match hc {
                    HomeCategory::ComfyUi => slot.engine == EngineKind::ComfyUi,
                    HomeCategory::Image => slot.engine != EngineKind::ComfyUi,
                    _ => true,
                };
            json!({
                "key": hc.as_lower(),
                "title": hc.display_name(),
                "subtitle": hc.subtitle(),
                "port": hc.port(),
                "slot_key": slot_cat.as_lower(),
                "model_count": cat_models.len(),
                "installed_engine_count": installed_engine_count,
                "running": running_here,
                "running_engine": if running_here { Some(slot.engine) } else { None },
                "running_model_id": if running_here { slot.model_id.clone() } else { None },
            })
        })
        .collect();

    let mut running_addons: Vec<Value> = Vec::new();
    if whisper_addon.running {
        running_addons.push(json!({
            "id": "whisper",
            "name": "Whisper Always-On STT",
            "category": "STT",
            "running": true,
            "pid": whisper_addon.pid,
            "port": whisper_addon.port,
            "model_id": whisper_addon.model_id,
            "endpoint_url": whisper_addon.endpoint_url,
        }));
    }
    if webchat_addon.running {
        running_addons.push(json!({
            "id": "webchat",
            "name": "Webchat UI",
            "category": "CHAT",
            "running": true,
            "pid": webchat_addon.pid,
            "port": webchat_addon.port,
            "model_id": webchat_addon.tts_model,
            "endpoint_url": webchat_addon.endpoint_url,
        }));
    }
    if chim_addon.running {
        running_addons.push(json!({
            "id": "chim",
            "name": "CHIM TTS Gateway",
            "category": "TTS",
            "running": true,
            "pid": chim_addon.pid,
            "port": chim_addon.port,
            "model_id": chim_addon.tts_model,
            "endpoint_url": chim_addon.base_url,
        }));
    }
    if codeweb_addon.running {
        running_addons.push(json!({
            "id": "codeweb",
            "name": "Cobalt Code Web UI",
            "category": "AGENT",
            "running": true,
            "pid": codeweb_addon.pid,
            "port": codeweb_addon.port,
            "https": codeweb_addon.https,
            "model_id": "Projects/",
            "endpoint_url": codeweb_addon.base_url,
        }));
    }

    json!({
        "version": env!("CARGO_PKG_VERSION"),
        "hostname": hostname,
        "screen": screen,
        "running_addons": running_addons,
        "status_banner": status_banner,
        "active_port": active_port,
        "is_tts_mode": is_tts_mode,
        "is_image_mode": matches!(active_home_category, HomeCategory::ComfyUi | HomeCategory::Image)
            || cfg.engine.category() == EngineCategory::Image,
        "active_home_category": active_home_category.as_lower(),
        "home_categories": home_categories_json,
        "launch_engine_options": launch_engine_options,
        "launch_selected_engine": launch_selected_engine,
        "audio_mem": {
            "cpu_only": audio_cpu_only,
            "vram_limit_mib": audio_vram_limit_mib,
            "ram_limit_mib": audio_ram_limit_mib,
            "model_size_bytes": audio_model_size_bytes,
            "model_size_human": format_bytes(audio_model_size_bytes),
        },
        "config": config_json,
        "backend": backend_json,
        "backends": all_backends_json,
        "any_running": any_running,
        "running_count": running_count,
        "selected_engine": selected_engine,
        "selected_engine_display": selected_engine.display_name(),
        "selected_engine_badge": selected_engine.category().badge(),
        "models_dir_input": models_dir_input,
        "engines": engines_json,
        "models": models_json,
        "selected_model_id": selected_model_id,
        "setup_ctx_idx": setup_ctx_idx,
        "setup_kv_cache": setup_kv_cache,
        "ctx_stops": CTX_STOPS,
        "engram_options": engram_options_json,
        "lora_available": lora_available_json,
        "lora_selected": lora_selected,
        "hw": hw_json,
        "setup_cat_idx": setup_cat_idx,
        "setup_rec_idx": setup_rec_idx,
        "setup_recommendations": recs,
        "install_status": install_status,
        "installing": installing,
        "metrics": metrics,
        "logs": logs,
        "tts": tts_json,
        "download": ctx.app.downloads.progress(),
    })
}

async fn handle_state(State(ctx): State<Arc<WebContext>>) -> Json<Value> {
    ctx.app.supervisor.refresh_running_status();
    Json(build_state_json(&ctx))
}

#[derive(Deserialize)]
struct MemEstQuery {
    model_id: String,
    ctx_size: u32,
    kv_cache: Option<String>,
    has_lora: Option<bool>,
}

async fn handle_memory_estimate(
    State(ctx): State<Arc<WebContext>>,
    Query(q): Query<MemEstQuery>,
) -> Json<Value> {
    let kv = match q.kv_cache.as_deref() {
        Some("q8_0" | "q8") => KvCacheType::Q8,
        Some("q4_0" | "q4") => KvCacheType::Q4,
        _ => KvCacheType::Fp16,
    };
    let ui = ctx.ui.read();
    let ref_model = ui.models.iter().find(|m| m.id == q.model_id);
    let est = estimate_context_memory_with_options(
        q.ctx_size,
        Some(&q.model_id),
        ref_model.map(|m| m.size_bytes),
        kv,
        q.has_lora.unwrap_or(false),
        &ui.metrics,
    );
    drop(ui);
    Json(json!({
        "kv_mib": est.kv_mib,
        "vram_total_est_mib": est.vram_total_est_mib,
        "total_vram_mib": est.total_vram_mib,
        "usable_vram_mib": est.usable_vram_mib,
        "ram_offload_enabled": est.ram_offload_enabled,
        "ram_offload_mib": est.ram_offload_mib,
        "system_ram_total_mib": est.system_ram_total_mib,
        "is_measured": est.is_measured,
    }))
}

async fn handle_tts_wav() -> Response {
    let path = PathBuf::from("/tmp/cobalt-last-tts.wav");
    tokio::fs::read(&path).await.map_or_else(
        |_| (StatusCode::NOT_FOUND, "No TTS audio generated yet").into_response(),
        |bytes| (StatusCode::OK, [(header::CONTENT_TYPE, "audio/wav")], bytes).into_response(),
    )
}

static TTS_CHUNK_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[derive(Deserialize)]
struct TtsSynthChunkRequest {
    text: String,
    voice_override: Option<String>,
}

fn build_tts_wav_response(
    bytes: Vec<u8>,
    voice: &str,
    dur_s: Option<f64>,
    elapsed_ms: u64,
) -> Response {
    let mut headers = axum::http::HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("audio/wav"),
    );
    if let Ok(v) = axum::http::HeaderValue::from_str(voice) {
        headers.insert(
            axum::http::HeaderName::from_static("x-cobalt-voice"),
            v,
        );
    }
    if let Some(d) = dur_s {
        if let Ok(v) = axum::http::HeaderValue::from_str(&format!("{d:.3}")) {
            headers.insert(
                axum::http::HeaderName::from_static("x-cobalt-duration-sec"),
                v,
            );
        }
    }
    if let Ok(v) = axum::http::HeaderValue::from_str(&elapsed_ms.to_string()) {
        headers.insert(
            axum::http::HeaderName::from_static("x-cobalt-elapsed-ms"),
            v,
        );
    }
    (StatusCode::OK, headers, bytes).into_response()
}

#[expect(
    clippy::too_many_lines,
    reason = "cohesive HTTP handler synthesizing one streaming document-reader TTS chunk via isolated audiocpp_cli or active :8082 backend"
)]
async fn handle_tts_synth_chunk(
    State(ctx): State<Arc<WebContext>>,
    Json(req): Json<TtsSynthChunkRequest>,
) -> Response {
    let text = req.text.trim();
    if text.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Empty text chunk." })),
        )
            .into_response();
    }
    if text.chars().count() > 4000 {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Chunk is too long (max 4000 characters)." })),
        )
            .into_response();
    }

    ctx.app.supervisor.refresh_running_status();
    let (backend_running, backend_engine, backend_mid, backend_mfile) = {
        let st = ctx.app.supervisor.state_for(EngineCategory::Tts);
        (st.running, st.engine, st.model_id, st.model_file)
    };
    let cfg_engine = ctx.app.config.read().engine;
    let (demo_engine, demo_mid, demo_mfile, demo_is_isolated, can_run) = {
        let ui = ctx.ui.read();
        let (de, dm, df, iso) = resolve_demo_model(
            ui.tts_demo_model_id.as_deref(),
            &ui.models,
            backend_running,
            backend_engine,
            backend_mid.as_deref(),
            backend_mfile.as_deref(),
            cfg_engine,
        );
        drop(ui);
        let ok = (iso && de == EngineKind::AudioCpp && dm.is_some() && df.is_some())
            || (backend_running && backend_engine.category() == EngineCategory::Tts);
        (de, dm, df, iso, ok)
    };

    if !can_run {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "No TTS model is running or available for isolated demo." })),
        )
            .into_response();
    }
    if !demo_is_isolated && !is_tts_backend_ready(&ctx).await {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "TTS model is still loading. Please wait a moment and try again." })),
        )
            .into_response();
    }

    let langs = tts_languages_for_engine(demo_engine);
    let cat = discover_tts_voice_catalog(demo_engine, demo_mid.as_deref(), demo_mfile.as_deref());
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos() as usize);
    let voice_override = req
        .voice_override
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let (voice, voice_mode, language, temp, top_p, top_k, ras_win_len, scene_desc, stream_flag) = {
        let ui = ctx.ui.read();
        let eff_mode = effective_voice_mode(&cat, &ui.tts_voice_mode);
        let resolved_voice = if let Some(v) = voice_override {
            v
        } else {
            let raw_voice = if eff_mode == "builtin" && !cat.builtin.is_empty() {
                cat.builtin
                    .get(ui.tts_builtin_voice_idx.min(cat.builtin.len() - 1))
                    .cloned()
                    .unwrap_or_else(|| "random".to_string())
            } else if !cat.clone.is_empty() {
                cat.clone
                    .get(ui.tts_clone_voice_idx.min(cat.clone.len() - 1))
                    .cloned()
                    .unwrap_or_else(|| "random".to_string())
            } else {
                "random".to_string()
            };
            if raw_voice == "random" {
                let pool: Vec<&String> = if eff_mode == "builtin" {
                    cat.builtin
                        .iter()
                        .filter(|v| *v != "random" && *v != "none")
                        .collect()
                } else {
                    cat.clone
                        .iter()
                        .filter(|v| *v != "random" && *v != "none")
                        .collect()
                };
                if pool.is_empty() {
                    raw_voice
                } else {
                    pool[nanos % pool.len()].clone()
                }
            } else {
                raw_voice
            }
        };
        let (lang_code, _) = langs
            .get(ui.tts_language_idx)
            .copied()
            .unwrap_or(("en", "English"));
        let temp = f64::from(ui.tts_temp_tenths) / 10.0;
        let top_p = f64::from(ui.tts_top_p_pct) / 100.0;
        let top_k = TTS_TOPK_STOPS.get(ui.tts_top_k_idx).copied().unwrap_or(50);
        let ras = TTS_RAS_STOPS.get(ui.tts_ras_idx).copied().unwrap_or(7);
        let scene = TTS_SCENES
            .get(ui.tts_scene_idx)
            .map_or("Audio is recorded from a quiet room.", |(_, d)| *d)
            .to_string();
        (
            resolved_voice,
            eff_mode,
            lang_code.to_string(),
            temp,
            top_p,
            top_k,
            ras,
            scene,
            ui.tts_stream,
        )
    };

    let t0 = std::time::Instant::now();
    if demo_is_isolated {
        let demo_id = demo_mid.unwrap_or_default();
        let demo_path = demo_mfile.unwrap_or_default();
        let hw = ctx.ui.read().hw.clone();
        let default_threads = ctx.app.config.read().threads;
        let Some(cli_bin) = crate::engines::resolve_audiocpp_cli_bin() else {
            let msg = "Isolated demo requires audiocpp_cli (not found on PATH or ~/audio.cpp)."
                .to_string();
            crate::logger::record_error(
                "webapp/tts_chunk",
                "ERROR",
                Some("audiocpp"),
                Some(&demo_id),
                None,
                &msg,
                None,
            );
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": msg })),
            )
                .into_response();
        };
        let Some(fam) = crate::engines::detect_audiocpp_meta(&demo_path).map(|m| m.family) else {
            let msg = format!("Could not detect audio.cpp family for demo model '{demo_id}'.");
            crate::logger::record_error(
                "webapp/tts_chunk",
                "ERROR",
                Some("audiocpp"),
                Some(&demo_id),
                None,
                &msg,
                None,
            );
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": msg })),
            )
                .into_response();
        };
        let hint = format!("{fam} {demo_id}");
        let tuning = crate::hwdb::recommended_audiocpp_tuning(&hw, &hint, default_threads);
        let seq = TTS_CHUNK_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let out_path = PathBuf::from(format!(
            "/tmp/cobalt-tts-chunk-{}-{seq}.wav",
            std::process::id()
        ));
        let _unused = std::fs::remove_file(&out_path);

        let mut cmd = tokio::process::Command::new(&cli_bin);
        cmd.arg("--task")
            .arg("tts")
            .arg("--family")
            .arg(&fam)
            .arg("--model")
            .arg(&demo_path)
            .arg("--backend")
            .arg(&tuning.backend)
            .arg("--threads")
            .arg(tuning.threads.to_string())
            .arg("--text")
            .arg(text)
            .arg("--out")
            .arg(&out_path);
        if tuning.backend == "cuda" {
            cmd.arg("--device").arg("0");
        }
        for (k, v) in &tuning.session_options {
            cmd.arg("--session-option").arg(format!("{k}={v}"));
        }
        let mid_lower = demo_id.to_ascii_lowercase();
        let is_qwen3 = fam == "qwen3_tts" || mid_lower.contains("qwen3");
        let is_qwen3_custom = is_qwen3
            && (mid_lower.contains("customvoice")
                || mid_lower.contains("custom_voice")
                || mid_lower.contains("custom-voice"));
        if is_qwen3 {
            cmd.arg("--language").arg(map_qwen3_language(&language));
        }
        let vdir = voices_dir();
        let vtrim = voice.trim();
        if is_qwen3_custom {
            cmd.arg("--speaker").arg(vtrim);
        } else if voice_mode == "builtin" {
            if !vtrim.is_empty() && vtrim != "none" {
                cmd.arg("--voice-id").arg(vtrim);
            }
        } else if !vtrim.is_empty() && vtrim != "none" {
            let wav_ref = vdir.join(format!("{vtrim}.wav"));
            if wav_ref.is_file() {
                cmd.arg("--voice-ref").arg(&wav_ref);
                let txt_ref = vdir.join(format!("{vtrim}.txt"));
                let mut has_ref_text = false;
                if let Ok(txt) = std::fs::read_to_string(&txt_ref) {
                    let trimmed = txt.trim();
                    if !trimmed.is_empty() {
                        cmd.arg("--reference-text").arg(trimmed);
                        has_ref_text = true;
                    }
                }
                if !has_ref_text && is_qwen3 && !is_qwen3_custom {
                    cmd.arg("--request-option").arg("x_vector_only_mode=true");
                }
            } else {
                cmd.arg("--voice-id").arg(vtrim);
            }
        }

        let res = cmd.output().await;
        let elapsed_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
        return match res {
            Ok(out) if out.status.success() => {
                let bytes = std::fs::read(&out_path).unwrap_or_default();
                let _unused = std::fs::remove_file(&out_path);
                if bytes.len() < 44 || &bytes[..4] != b"RIFF" {
                    let msg = "Isolated demo produced no valid WAV file.".to_string();
                    crate::logger::record_error(
                        "webapp/tts_chunk",
                        "ERROR",
                        Some("audiocpp"),
                        Some(&demo_id),
                        None,
                        &msg,
                        None,
                    );
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({ "error": msg })),
                    )
                        .into_response();
                }
                let dur_s = wav_duration_secs(&bytes);
                build_tts_wav_response(bytes, vtrim, dur_s, elapsed_ms)
            }
            Ok(out) => {
                let _unused = std::fs::remove_file(&out_path);
                let stderr = String::from_utf8_lossy(&out.stderr).to_string();
                let stdout = String::from_utf8_lossy(&out.stdout).to_string();
                let combined = format!("{}\n{}", stdout.trim(), stderr.trim());
                let last_line = combined
                    .lines()
                    .rev()
                    .find(|l| !l.trim().is_empty())
                    .unwrap_or("demo chunk failed");
                let msg = format!(
                    "Demo error: {}",
                    last_line.chars().take(240).collect::<String>()
                );
                crate::logger::record_error(
                    "webapp/tts_chunk",
                    "ERROR",
                    Some("audiocpp"),
                    Some(&demo_id),
                    None,
                    &msg,
                    Some("audiocpp_cli non-zero exit"),
                );
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": msg })),
                )
                    .into_response()
            }
            Err(e) => {
                let _unused = std::fs::remove_file(&out_path);
                let msg = format!("Failed to run audiocpp_cli: {e}");
                crate::logger::record_error(
                    "webapp/tts_chunk",
                    "ERROR",
                    Some("audiocpp"),
                    Some(&demo_id),
                    None,
                    &msg,
                    None,
                );
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": msg })),
                )
                    .into_response()
            }
        };
    }

    let request_stream = if backend_engine == EngineKind::AudioCpp {
        false
    } else {
        stream_flag
    };
    let payload = json!({
        "input": text,
        "voice": voice,
        "language": language,
        "temperature": temp,
        "top_p": top_p,
        "top_k": top_k,
        "ras_win_len": ras_win_len,
        "scene_description": scene_desc,
        "stream": request_stream,
    });
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(300))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());

    match client
        .post("http://127.0.0.1:8082/v1/audio/speech")
        .json(&payload)
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => {
            let actual_voice = resp
                .headers()
                .get("x-cobalt-voice")
                .or_else(|| resp.headers().get("x-higgs-voice"))
                .and_then(|v| v.to_str().ok())
                .unwrap_or(&voice)
                .to_string();
            let dur_hdr = resp
                .headers()
                .get("x-higgs-duration-sec")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<f64>().ok());
            match resp.bytes().await {
                Ok(b) => {
                    let bytes = b.to_vec();
                    if bytes.len() < 44 || &bytes[..4] != b"RIFF" {
                        let msg = format!(
                            "TTS error: backend returned non-WAV response ({} bytes)",
                            bytes.len()
                        );
                        crate::logger::record_error(
                            "webapp/tts_chunk",
                            "ERROR",
                            Some(backend_engine.as_str()),
                            backend_mid.as_deref(),
                            Some(200),
                            &msg,
                            None,
                        );
                        return (StatusCode::BAD_GATEWAY, Json(json!({ "error": msg })))
                            .into_response();
                    }
                    let elapsed_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
                    let dur_s = dur_hdr.or_else(|| wav_duration_secs(&bytes));
                    build_tts_wav_response(bytes, &actual_voice, dur_s, elapsed_ms)
                }
                Err(e) => {
                    let msg = format!("Audio read error: {e}");
                    crate::logger::record_error(
                        "webapp/tts_chunk",
                        "ERROR",
                        Some(backend_engine.as_str()),
                        backend_mid.as_deref(),
                        None,
                        &msg,
                        None,
                    );
                    (StatusCode::BAD_GATEWAY, Json(json!({ "error": msg }))).into_response()
                }
            }
        }
        Ok(resp) => {
            let code = resp.status();
            let err_txt = resp.text().await.unwrap_or_default();
            let msg = format!(
                "TTS error {}: {}",
                code,
                err_txt.chars().take(240).collect::<String>()
            );
            crate::logger::record_error(
                "webapp/tts_chunk",
                "ERROR",
                Some(backend_engine.as_str()),
                backend_mid.as_deref(),
                Some(code.as_u16()),
                &format!("TTS chunk error {code}"),
                None,
            );
            (code, Json(json!({ "error": msg }))).into_response()
        }
        Err(e) => {
            let msg = format!("TTS request failed: {e}");
            crate::logger::record_error(
                "webapp/tts_chunk",
                "ERROR",
                Some(backend_engine.as_str()),
                backend_mid.as_deref(),
                None,
                &msg,
                None,
            );
            (StatusCode::BAD_GATEWAY, Json(json!({ "error": msg }))).into_response()
        }
    }
}

#[derive(Deserialize)]
struct ImportVoiceQuery {
    name: Option<String>,
    ext: Option<String>,
    transcript: Option<String>,
    #[serde(default)]
    overwrite: bool,
}

#[expect(
    clippy::too_many_lines,
    reason = "cohesive HTTP handler for decoding, validating, trimming, and saving uploaded voice clips"
)]
async fn handle_import_voice(
    State(ctx): State<Arc<WebContext>>,
    Query(q): Query<ImportVoiceQuery>,
    body: Bytes,
) -> Json<Value> {
    if body.is_empty() {
        return Json(json!({ "ok": false, "error": "Empty audio file." }));
    }
    let display_name: String = q
        .name
        .as_deref()
        .unwrap_or("")
        .trim()
        .chars()
        .filter(|c| !c.is_control())
        .take(48)
        .collect();
    if display_name.is_empty() {
        return Json(json!({ "ok": false, "error": "Please give this voice a name." }));
    }
    let slug = voice_slug(&display_name);
    if slug.is_empty() {
        return Json(
            json!({ "ok": false, "error": "The name needs at least one letter or number." }),
        );
    }
    if slug == "random" || slug == "none" {
        return Json(json!({ "ok": false, "error": "'random' and 'none' are reserved names." }));
    }

    let is_wav = body.len() >= 12 && &body[0..4] == b"RIFF" && &body[8..12] == b"WAVE";
    let ext_is_mp3 = q
        .ext
        .as_deref()
        .is_some_and(|e| e.trim_start_matches('.').eq_ignore_ascii_case("mp3"));
    let wav_bytes: Vec<u8> = if is_wav {
        body.to_vec()
    } else if ext_is_mp3 || looks_like_mp3(&body) {
        let raw = body.to_vec();
        match tokio::task::spawn_blocking(move || decode_mp3_to_wav(raw)).await {
            Ok(Ok(w)) => w,
            Ok(Err(e)) => return Json(json!({ "ok": false, "error": e })),
            Err(e) => {
                return Json(json!({ "ok": false, "error": format!("MP3 decode failed: {}", e) }))
            }
        }
    } else {
        return Json(json!({
            "ok": false,
            "error": "Unsupported audio format. Please upload a .wav or .mp3 clip."
        }));
    };

    let (orig_duration_s, sample_rate, channels) = match wav_info(&wav_bytes) {
        Ok(v) => v,
        Err(e) => return Json(json!({ "ok": false, "error": e })),
    };
    if orig_duration_s < VOICE_CLIP_MIN_S {
        return Json(json!({ "ok": false, "error": format!(
            "Clip is only {:.1}s long. Please upload at least {:.0} seconds of clear speech (5–12s ideal; longer recordings are auto-trimmed to {:.0}s).",
            orig_duration_s, VOICE_CLIP_MIN_S, VOICE_CLIP_TARGET_S) }));
    }
    if orig_duration_s > VOICE_CLIP_MAX_S {
        return Json(json!({ "ok": false, "error": format!(
            "Clip is {:.1}s long (max {:.0} minutes). Please upload a shorter recording.",
            orig_duration_s, VOICE_CLIP_MAX_S / 60.0) }));
    }

    let (final_wav, auto_trimmed, trim_start_s, final_duration_s) =
        match extract_best_speech_window_wav(&wav_bytes) {
            Ok(v) => v,
            Err(e) => return Json(json!({ "ok": false, "error": e })),
        };

    let dir = voices_dir();
    if let Err(e) = std::fs::create_dir_all(&dir) {
        return Json(
            json!({ "ok": false, "error": format!("Failed to create voices folder: {}", e) }),
        );
    }
    let audio_path = dir.join(format!("{slug}.wav"));
    if audio_path.exists() && !q.overwrite {
        return Json(json!({
            "ok": false,
            "exists": true,
            "error": format!("A voice named '{}' already exists. Please choose another name.", display_name),
        }));
    }
    if let Err(e) = tokio::fs::write(&audio_path, &final_wav).await {
        return Json(json!({ "ok": false, "error": format!("Failed to save voice file: {}", e) }));
    }
    let txt_path = dir.join(format!("{slug}.txt"));
    match q
        .transcript
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(tr) => {
            let _unused = tokio::fs::write(&txt_path, format!("{tr}\n")).await;
        }
        None => {
            // Don't leave a stale transcript from a replaced clip.
            if q.overwrite {
                let _unused = tokio::fs::remove_file(&txt_path).await;
            }
        }
    }
    let mut names = load_voice_names();
    names.insert(
        slug.clone(),
        json!({
            "name": display_name,
            "duration_s": (final_duration_s * 10.0).round() / 10.0,
            "orig_duration_s": (orig_duration_s * 10.0).round() / 10.0,
            "auto_trimmed": auto_trimmed,
            "trim_start_s": (trim_start_s * 10.0).round() / 10.0,
            "sample_rate": sample_rate,
            "channels": channels,
            "imported_unix": std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
        }),
    );
    let _unused = std::fs::write(
        voice_names_path(),
        serde_json::to_string_pretty(&Value::Object(names)).unwrap_or_default() + "\n",
    );

    let summary_msg = if auto_trimmed {
        format!(
            "✓ Imported '{display_name}' (auto-picked cleanest {final_duration_s:.1}s speech clip from {orig_duration_s:.1}s @ {trim_start_s:.1}s)"
        )
    } else {
        format!("✓ Imported voice '{display_name}' ({final_duration_s:.1}s)")
    };
    {
        let mut ui = ctx.ui.write();
        ui.tts_voices = discover_tts_voices();
        if let Some(idx) = ui.tts_voices.iter().position(|v| v == &slug) {
            ui.tts_voice_idx = idx;
        }
        ui.tts_voice_mode = "clone".to_string();
        ui.tts_status.clone_from(&summary_msg);
        ui.status_banner = format!("{} → {}", summary_msg, audio_path.display());
    }

    Json(json!({
        "ok": true,
        "name": slug,
        "display_name": display_name,
        "duration_s": (final_duration_s * 10.0).round() / 10.0,
        "orig_duration_s": (orig_duration_s * 10.0).round() / 10.0,
        "auto_trimmed": auto_trimmed,
        "trim_start_s": (trim_start_s * 10.0).round() / 10.0,
        "path": audio_path.display().to_string(),
        "state": build_state_json(&ctx),
    }))
}

async fn is_tts_backend_ready(ctx: &WebContext) -> bool {
    let (running, engine, base_url) = {
        let st = ctx.app.supervisor.state_for(EngineCategory::Tts);
        (
            st.running,
            st.engine,
            format!("http://127.0.0.1:{}", st.backend_port),
        )
    };
    if !running || engine.category() != EngineCategory::Tts {
        return false;
    }
    let Ok(client) = reqwest::Client::builder()
        .timeout(Duration::from_millis(450))
        .build()
    else {
        return false;
    };
    match engine {
        EngineKind::Higgs => {
            let url = format!("{base_url}/health");
            if let Ok(resp) = client.get(&url).send().await {
                if resp.status().is_success() {
                    if let Ok(v) = resp.json::<Value>().await {
                        return v.get("status").and_then(|s| s.as_str()) == Some("ok");
                    }
                    return true;
                }
            }
            false
        }
        EngineKind::Xtts => {
            for ep in ["/speakers_list", "/docs", "/health"] {
                let url = format!("{base_url}{ep}");
                if let Ok(resp) = client.get(&url).send().await {
                    if resp.status().is_success() {
                        return true;
                    }
                }
            }
            false
        }
        EngineKind::AudioCpp => {
            let url = format!("{base_url}/health");
            if let Ok(resp) = client.get(&url).send().await {
                return resp.status().is_success();
            }
            false
        }
        _ => false,
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "handles both isolated audiocpp_cli TTS demo and active-port HTTP TTS synthesis workflows"
)]
async fn execute_tts_request(ctx: Arc<WebContext>, req: PendingTtsRequest) {
    let t0 = std::time::Instant::now();
    let word_count = req.text.split_whitespace().count();
    let (backend_running, active_engine, active_model_id) = {
        let st = ctx.app.supervisor.state_for(EngineCategory::Tts);
        (st.running, st.engine, st.model_id)
    };
    let use_isolated_cli = match (&req.demo_model_id, &req.demo_model_file) {
        (Some(did), Some(_)) => {
            !(backend_running && active_model_id.as_deref() == Some(did.as_str()))
        }
        _ => false,
    };

    {
        let mut ui = ctx.ui.write();
        ui.tts_synthesizing = true;
        ui.tts_error = None;
        let tag = if use_isolated_cli {
            " [isolated demo]"
        } else {
            ""
        };
        ui.tts_status = format!(
            "Synthesizing{} ({}, voice '{}')...",
            tag, req.language_label, req.voice
        );
    }

    if use_isolated_cli {
        let demo_id = req.demo_model_id.clone().unwrap_or_default();
        let demo_path = req.demo_model_file.clone().unwrap_or_default();
        let hw = ctx.ui.read().hw.clone();
        let default_threads = ctx.app.config.read().threads;
        let Some(cli_bin) = crate::engines::resolve_audiocpp_cli_bin() else {
            let msg = "Isolated demo requires audiocpp_cli (not found on PATH or ~/audio.cpp)."
                .to_string();
            crate::logger::record_error(
                "webapp/tts_demo",
                "ERROR",
                Some("audiocpp"),
                Some(&demo_id),
                None,
                &msg,
                None,
            );
            let mut ui = ctx.ui.write();
            ui.tts_status.clone_from(&msg);
            ui.tts_error = Some(msg);
            ui.tts_synthesizing = false;
            drop(ui);
            return;
        };
        let meta = crate::engines::detect_audiocpp_meta(&demo_path);
        let Some(fam) = meta.map(|m| m.family) else {
            let msg = format!("Could not detect audio.cpp family for demo model '{demo_id}'.");
            crate::logger::record_error(
                "webapp/tts_demo",
                "ERROR",
                Some("audiocpp"),
                Some(&demo_id),
                None,
                &msg,
                None,
            );
            let mut ui = ctx.ui.write();
            ui.tts_status.clone_from(&msg);
            ui.tts_error = Some(msg);
            ui.tts_synthesizing = false;
            drop(ui);
            return;
        };
        let hint = format!("{fam} {demo_id}");
        let tuning = crate::hwdb::recommended_audiocpp_tuning(&hw, &hint, default_threads);
        let out_path = PathBuf::from("/tmp/cobalt-last-tts.wav");
        let _unused = std::fs::remove_file(&out_path);

        let mut cmd = tokio::process::Command::new(&cli_bin);
        cmd.arg("--task")
            .arg("tts")
            .arg("--family")
            .arg(&fam)
            .arg("--model")
            .arg(&demo_path)
            .arg("--backend")
            .arg(&tuning.backend)
            .arg("--threads")
            .arg(tuning.threads.to_string())
            .arg("--text")
            .arg(&req.text)
            .arg("--out")
            .arg(&out_path);
        if tuning.backend == "cuda" {
            cmd.arg("--device").arg("0");
        }
        for (k, v) in &tuning.session_options {
            cmd.arg("--session-option").arg(format!("{k}={v}"));
        }
        let mid_lower = demo_id.to_ascii_lowercase();
        let is_qwen3 = fam == "qwen3_tts" || mid_lower.contains("qwen3");
        let is_qwen3_custom = is_qwen3
            && (mid_lower.contains("customvoice")
                || mid_lower.contains("custom_voice")
                || mid_lower.contains("custom-voice"));
        if is_qwen3 {
            cmd.arg("--language").arg(map_qwen3_language(&req.language));
        }
        let voices_dir = crate::config::home_dir().join("cobalt-server/voices");
        let voice = req.voice.trim();
        if is_qwen3_custom {
            cmd.arg("--speaker").arg(voice);
        } else if req.voice_mode == "builtin" {
            if !voice.is_empty() && voice != "none" {
                cmd.arg("--voice-id").arg(voice);
            }
        } else if !voice.is_empty() && voice != "none" {
            let wav_ref = voices_dir.join(format!("{voice}.wav"));
            if wav_ref.is_file() {
                cmd.arg("--voice-ref").arg(&wav_ref);
                let txt_ref = voices_dir.join(format!("{voice}.txt"));
                let mut has_ref_text = false;
                if let Ok(txt) = std::fs::read_to_string(&txt_ref) {
                    let trimmed = txt.trim();
                    if !trimmed.is_empty() {
                        cmd.arg("--reference-text").arg(trimmed);
                        has_ref_text = true;
                    }
                }
                if !has_ref_text && is_qwen3 && !is_qwen3_custom {
                    cmd.arg("--request-option").arg("x_vector_only_mode=true");
                }
            } else {
                cmd.arg("--voice-id").arg(voice);
            }
        }

        let res = cmd.output().await;
        let elapsed = t0.elapsed();
        let elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
        match res {
            Ok(out) if out.status.success() => {
                if let Ok(bytes) = std::fs::read(&out_path) {
                    if let Some(dur_s) = wav_duration_secs(&bytes) {
                        let secs = elapsed.as_secs_f64();
                        let xrt = if secs > 0.0 { dur_s / secs } else { 0.0 };
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "TTS word count fits cleanly in f64 for words-per-second status display"
                        )]
                        let wps = if secs > 0.0 {
                            (word_count as f64) / secs
                        } else {
                            0.0
                        };
                        let ts = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map_or(0, |d| d.as_secs());
                        {
                            let mut ui = ctx.ui.write();
                            ui.tts_status = format!(
                                "✓ {dur_s:.2}s audio in {elapsed_ms} ms ({xrt:.1}× RT · {wps:.0} w/s) · voice={voice} · isolated demo"
                            );
                            ui.tts_error = None;
                            ui.tts_last_audio_ts = ts;
                            if ui.tts_input.trim() == req.text {
                                ui.tts_input.clear();
                            }
                            ui.tts_synthesizing = false;
                        }
                        ctx.persist_snapshot_best_effort();
                        return;
                    }
                }
                let msg = "Isolated demo produced no valid WAV file.".to_string();
                crate::logger::record_error(
                    "webapp/tts_demo",
                    "ERROR",
                    Some("audiocpp"),
                    Some(&demo_id),
                    None,
                    &msg,
                    None,
                );
                let mut ui = ctx.ui.write();
                ui.tts_status.clone_from(&msg);
                ui.tts_error = Some(msg);
                ui.tts_synthesizing = false;
            }
            Ok(out) => {
                let stderr = String::from_utf8_lossy(&out.stderr).to_string();
                let stdout = String::from_utf8_lossy(&out.stdout).to_string();
                let combined = format!("{}\n{}", stdout.trim(), stderr.trim());
                let last_line = combined
                    .lines()
                    .rev()
                    .find(|l| !l.trim().is_empty())
                    .unwrap_or("demo failed");
                let msg = format!(
                    "Demo error: {}",
                    last_line.chars().take(240).collect::<String>()
                );
                crate::logger::record_error(
                    "webapp/tts_demo",
                    "ERROR",
                    Some("audiocpp"),
                    Some(&demo_id),
                    None,
                    &msg,
                    Some(&combined),
                );
                let mut ui = ctx.ui.write();
                ui.tts_status.clone_from(&msg);
                ui.tts_error = Some(msg);
                ui.tts_synthesizing = false;
            }
            Err(e) => {
                let msg = format!("Failed to run audiocpp_cli: {e}");
                crate::logger::record_error(
                    "webapp/tts_demo",
                    "ERROR",
                    Some("audiocpp"),
                    Some(&demo_id),
                    None,
                    &msg,
                    None,
                );
                let mut ui = ctx.ui.write();
                ui.tts_status.clone_from(&msg);
                ui.tts_error = Some(msg);
                ui.tts_synthesizing = false;
            }
        }
        ctx.persist_snapshot_best_effort();
        return;
    }

    // Active-port demo request (does NOT change the running model on port 8082).
    // request non-SSE WAV output from audio.cpp (external OpenAI clients still get real
    // SSE streaming via `POST :8082/v1/audio/speech` with `stream: true`).
    let request_stream = if active_engine == EngineKind::AudioCpp {
        false
    } else {
        req.stream
    };
    let payload = json!({
        "input": req.text,
        "voice": req.voice,
        "language": req.language,
        "temperature": req.temp,
        "top_p": req.top_p,
        "top_k": req.top_k,
        "ras_win_len": req.ras_win_len,
        "scene_description": req.scene_desc,
        "stream": request_stream,
    });

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(600))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());

    match client
        .post("http://127.0.0.1:8082/v1/audio/speech")
        .json(&payload)
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => {
            let actual_voice = resp
                .headers()
                .get("x-cobalt-voice")
                .or_else(|| resp.headers().get("x-higgs-voice"))
                .and_then(|v| v.to_str().ok())
                .unwrap_or(&req.voice)
                .to_string();
            let dur_hdr = resp
                .headers()
                .get("x-higgs-duration-sec")
                .and_then(|v| v.to_str().ok())
                .map(String::from);
            match resp.bytes().await {
                Ok(bytes) => {
                    if bytes.len() < 44 || &bytes[..4] != b"RIFF" {
                        let preview =
                            String::from_utf8_lossy(&bytes[..bytes.len().min(240)]).to_string();
                        let msg = format!(
                            "TTS error: backend returned non-WAV response ({} bytes)",
                            bytes.len()
                        );
                        crate::logger::record_error(
                            "webapp/tts",
                            "ERROR",
                            Some(active_engine.as_str()),
                            active_model_id.as_deref(),
                            Some(200),
                            &msg,
                            Some(&preview),
                        );
                        let mut ui = ctx.ui.write();
                        ui.tts_status.clone_from(&msg);
                        ui.tts_error = Some(msg);
                        ui.tts_synthesizing = false;
                        drop(ui);
                        return;
                    }
                    let elapsed = t0.elapsed();
                    let elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
                    let secs = elapsed.as_secs_f64();
                    let dur_f = dur_hdr
                        .as_deref()
                        .and_then(|s| s.parse::<f64>().ok())
                        .or_else(|| wav_duration_secs(&bytes));
                    let out_path = PathBuf::from("/tmp/cobalt-last-tts.wav");
                    let _unused = std::fs::write(&out_path, &bytes);
                    let ts = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_or(0, |d| d.as_secs());
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "TTS word count fits cleanly in f64 for words-per-second status display"
                    )]
                    let word_count_f = word_count as f64;
                    let mut ui = ctx.ui.write();
                    ui.tts_status = dur_f.map_or_else(
                        || {
                            format!(
                                "✓ Spoke in {elapsed_ms} ms · voice={actual_voice} · active port"
                            )
                        },
                        |dur_s| {
                            let xrt = if secs > 0.0 { dur_s / secs } else { 0.0 };
                            let wps = if secs > 0.0 { word_count_f / secs } else { 0.0 };
                            format!(
                                "✓ {dur_s:.2}s audio in {elapsed_ms} ms ({xrt:.1}× RT · {wps:.0} w/s) · voice={actual_voice} · active port"
                            )
                        },
                    );
                    ui.tts_error = None;
                    ui.tts_last_audio_ts = ts;
                    if ui.tts_input.trim() == req.text {
                        ui.tts_input.clear();
                    }
                    ui.tts_synthesizing = false;
                }
                Err(e) => {
                    let msg = format!("Audio read error: {e}");
                    crate::logger::record_error(
                        "webapp/tts",
                        "ERROR",
                        Some(active_engine.as_str()),
                        active_model_id.as_deref(),
                        None,
                        &msg,
                        None,
                    );
                    let mut ui = ctx.ui.write();
                    ui.tts_status.clone_from(&msg);
                    ui.tts_error = Some(msg);
                    ui.tts_synthesizing = false;
                }
            }
        }
        Ok(resp) => {
            let code = resp.status();
            let err_txt = resp.text().await.unwrap_or_default();
            crate::logger::record_error(
                "webapp/tts",
                "ERROR",
                Some(active_engine.as_str()),
                active_model_id.as_deref(),
                Some(code.as_u16()),
                &format!("TTS error {code}"),
                Some(&err_txt),
            );
            let msg = format!(
                "TTS error {}: {}",
                code,
                err_txt.chars().take(240).collect::<String>()
            );
            let mut ui = ctx.ui.write();
            ui.tts_status.clone_from(&msg);
            ui.tts_error = Some(msg);
            ui.tts_synthesizing = false;
        }
        Err(e) => {
            let msg = format!("TTS request failed: {e}");
            crate::logger::record_error(
                "webapp/tts",
                "ERROR",
                Some(active_engine.as_str()),
                active_model_id.as_deref(),
                None,
                &msg,
                None,
            );
            let mut ui = ctx.ui.write();
            ui.tts_status.clone_from(&msg);
            ui.tts_error = Some(msg);
            ui.tts_synthesizing = false;
        }
    }
    ctx.persist_snapshot_best_effort();
}

fn spawn_pending_tts_waiter(ctx: Arc<WebContext>) {
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_millis(500)).await;
            ctx.app.supervisor.refresh_running_status();

            if ctx.ui.read().tts_pending.is_none() {
                ctx.ui.write().tts_waiter_active = false;
                return;
            }

            let running = {
                let st = ctx.app.supervisor.state_for(EngineCategory::Tts);
                st.running
            };
            if !running {
                let mut ui = ctx.ui.write();
                ui.tts_pending = None;
                ui.tts_waiter_active = false;
                ui.tts_error = Some("You must Start a Model first!".into());
                ui.tts_status = "Model stopped before finishing load.".into();
                drop(ui);
                return;
            }

            if is_tts_backend_ready(&ctx).await {
                let req_opt = {
                    let mut ui = ctx.ui.write();
                    ui.tts_waiter_active = false;
                    ui.tts_pending.take()
                };
                if let Some(req) = req_opt {
                    execute_tts_request(ctx.clone(), req).await;
                }
                return;
            }
        }
    });
}

async fn launch_model_web(ctx: &Arc<WebContext>, model_cfg: SavedModelConfig) {
    let cfg = {
        let mut c = ctx.app.config.write();
        c.active_model = Some(model_cfg.id.clone());
        c.models.insert(model_cfg.id.clone(), model_cfg.clone());
        let _unused = c.save();
        c.clone()
    };
    match ctx.app.supervisor.start_model(&cfg, &model_cfg).await {
        Ok(()) => {
            let mut ui = ctx.ui.write();
            ui.tts_error = None;
            ui.status_banner = format!(
                "Started {} ({}, ngram={})",
                model_cfg.id,
                model_cfg.engine.unwrap_or(cfg.engine).as_str(),
                model_cfg.ngram_storage.as_str()
            );
        }
        Err(e) => {
            let msg = format!("Launch error: {e}");
            ctx.app
                .supervisor
                .push_log(format!("[cobalt-server] {msg}"));
            ctx.ui.write().status_banner = msg;
        }
    }
}

fn open_engram_in_ui(ui: &mut WebUiState, model: &DiscoveredModel, start_after_save: bool) {
    let mut opts: Vec<(String, Option<PathBuf>)> = model
        .folder_files
        .iter()
        .map(|f| {
            (
                format!("{}  ({})", f.name, format_bytes(f.size_bytes)),
                Some(f.path.clone()),
            )
        })
        .collect();
    opts.push((
        "None — standard split GGUF (no separate engram table)".to_string(),
        None,
    ));
    ui.engram_options = opts;
    ui.screen = SessionScreen::EngramQuestion {
        model_id: model.id.clone(),
        start_after_save,
    };
}

fn save_engram_choice_web(
    ctx: &WebContext,
    model_id: &str,
    engram_path: Option<PathBuf>,
) -> Option<SavedModelConfig> {
    let discovered = ctx
        .ui
        .read()
        .models
        .iter()
        .find(|m| m.id == model_id)
        .cloned()?;
    let mut cfg = ctx.app.config.write();
    let mut model_cfg = discovered.config.clone();
    if let Some(et) = engram_path.as_ref() {
        if model_cfg.model_file == *et {
            if let Some(other) = discovered.folder_files.iter().find(|f| f.path != *et) {
                model_cfg.model_file.clone_from(&other.path);
            }
        }
    }
    model_cfg.engram_table_file = engram_path;
    model_cfg.ngram_storage = NgramStorageMode::Nvme;
    model_cfg.confirmed = true;
    cfg.models.insert(model_id.to_string(), model_cfg.clone());
    let _unused = cfg.save();
    let cfg_clone = cfg.clone();
    drop(cfg);

    let models = discover_models(&cfg_clone);
    ctx.ui.write().models = models;
    Some(model_cfg)
}

#[expect(
    clippy::too_many_lines,
    reason = "central WebApp /api/action dispatcher handling all dashboard UI actions"
)]
async fn handle_action(State(ctx): State<Arc<WebContext>>, Json(body): Json<Value>) -> Json<Value> {
    let action = body.get("action").and_then(|v| v.as_str()).unwrap_or("");

    match action {
        "rescan_hw" => {
            let hw = tokio::task::spawn_blocking(scan_and_save_hardware)
                .await
                .unwrap_or_else(|_| load_or_scan_hardware());
            let mut ui = ctx.ui.write();
            ui.status_banner = format!("Hardware rescanned: {}", hw.tier.display_name());
            ui.hw = hw;
        }
        "go_setup_categories" => {
            let mut ui = ctx.ui.write();
            ui.setup_cat_idx = 0;
            ui.setup_rec_idx = 0;
            ui.install_status.clear();
            ui.screen = SessionScreen::SetupEngineCategory;
        }
        "go_setup_engines" => {
            let cfg = ctx.app.config.read().clone();
            let mut ui = ctx.ui.write();
            ui.engines = installed_engines_only(&cfg);
            ui.screen = SessionScreen::SetupEngine;
        }
        "go_setup_models_dir" => {
            let mut ui = ctx.ui.write();
            if let Some(eng_str) = body.get("engine").and_then(|v| v.as_str()) {
                if let Some(eng) = EngineKind::from_str_loose(eng_str) {
                    ui.selected_engine = eng;
                }
            }
            ui.models_dir_input = default_models_dir_for_engine(ui.selected_engine)
                .display()
                .to_string();
            ui.screen = SessionScreen::SetupModelsDir;
        }
        "select_home_category" => {
            if let Some(cat_str) = body.get("category").and_then(|v| v.as_str()) {
                if let Some(hc) = HomeCategory::from_str_loose(cat_str) {
                    let cfg_snap = ctx.app.config.read().clone();
                    let all_det = detect_engines(&cfg_snap);
                    let default_engine = match hc {
                        HomeCategory::Llm => {
                            if all_det
                                .iter()
                                .any(|d| d.kind == EngineKind::Pxa && d.installed)
                            {
                                EngineKind::Pxa
                            } else {
                                all_det
                                    .iter()
                                    .find(|d| d.installed && d.kind.is_llm())
                                    .map_or(EngineKind::Pxa, |d| d.kind)
                            }
                        }
                        HomeCategory::Tts => {
                            if all_det
                                .iter()
                                .any(|d| d.kind == EngineKind::AudioCpp && d.installed)
                            {
                                EngineKind::AudioCpp
                            } else {
                                all_det
                                    .iter()
                                    .find(|d| {
                                        d.installed && d.kind.category() == EngineCategory::Tts
                                    })
                                    .map_or(EngineKind::AudioCpp, |d| d.kind)
                            }
                        }
                        HomeCategory::Stt => EngineKind::Whisper,
                        HomeCategory::ComfyUi => EngineKind::ComfyUi,
                        HomeCategory::Image => {
                            if all_det
                                .iter()
                                .any(|d| d.kind == EngineKind::Forge && d.installed)
                            {
                                EngineKind::Forge
                            } else if all_det
                                .iter()
                                .any(|d| d.kind == EngineKind::SdCpp && d.installed)
                            {
                                EngineKind::SdCpp
                            } else {
                                EngineKind::Forge
                            }
                        }
                    };
                    let cfg_after = {
                        let mut cfg = ctx.app.config.write();
                        cfg.engine = default_engine;
                        cfg.models_dir = default_models_dir_for_engine(default_engine);
                        cfg.setup_complete = true;
                        let _unused = cfg.ensure_models_dir();
                        let _unused = cfg.save();
                        cfg.clone()
                    };
                    ctx.app.supervisor.set_engine_for(default_engine);
                    let discovered = discover_models_for_home_category(&cfg_after, hc);
                    let mut ui = ctx.ui.write();
                    ui.active_home_category = hc;
                    ui.selected_engine = default_engine;
                    ui.models = discovered;
                    ui.selected_model_id = ui.models.first().map(|m| m.id.clone());
                    ui.tts_language_idx = 0;
                    ui.screen = SessionScreen::Dashboard;
                    ui.status_banner = format!(
                        "{} — {} model(s) found",
                        hc.display_name(),
                        ui.models.len()
                    );
                }
            }
        }
        "go_dashboard" => {
            let cfg = ctx.app.config.read().clone();
            let mut ui = ctx.ui.write();
            ui.models = discover_models_for_home_category(&cfg, ui.active_home_category);
            ui.screen = SessionScreen::Dashboard;
        }
        "select_setup_category" => {
            if let Some(idx) = body.get("index").and_then(Value::as_u64) {
                let mut ui = ctx.ui.write();
                ui.setup_cat_idx = usize::try_from(idx.min(3)).unwrap_or(3);
                ui.setup_rec_idx = 0;
                ui.install_status.clear();
            }
        }
        "open_install_modal" => {
            if let Some(eng_str) = body.get("engine").and_then(|v| v.as_str()) {
                if let Some(eng) = EngineKind::from_str_loose(eng_str) {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "display-only engine download size in GB fits cleanly in f32"
                    )]
                    let size_gb = body.get("size_gb").and_then(Value::as_f64).unwrap_or(1.0) as f32;
                    let cfg = ctx.app.config.read().clone();
                    let all = detect_engines(&cfg);
                    let already = all.iter().any(|e| e.kind == eng && e.installed);
                    let mut ui = ctx.ui.write();
                    if already {
                        ui.install_status = format!("{} is already installed!", eng.display_name());
                    } else {
                        ui.screen = SessionScreen::SetupEngineInstall {
                            engine: eng,
                            size_gb,
                        };
                    }
                }
            }
        }
        "confirm_install_engine" => {
            let eng_opt = match &ctx.ui.read().screen {
                SessionScreen::SetupEngineInstall { engine, .. } => Some(*engine),
                _ => body
                    .get("engine")
                    .and_then(|v| v.as_str())
                    .and_then(EngineKind::from_str_loose),
            };
            if let Some(engine) = eng_opt {
                {
                    let mut ui = ctx.ui.write();
                    ui.installing = true;
                    ui.install_status = format!("Installing {}...", engine.display_name());
                    ui.screen = SessionScreen::SetupEngineCategory;
                }
                let script = install_engine_script(engine);
                let res = tokio::task::spawn_blocking(move || {
                    std::process::Command::new("bash")
                        .arg("-lc")
                        .arg(script)
                        .status()
                })
                .await;
                let cfg = ctx.app.config.read().clone();
                let mut ui = ctx.ui.write();
                ui.installing = false;
                ui.engines = installed_engines_only(&cfg);
                match res {
                    Ok(Ok(st)) if st.success() => {
                        let msg = format!("✓ Installed {}!", engine.display_name());
                        ui.status_banner.clone_from(&msg);
                        ui.install_status = msg;
                    }
                    Ok(Ok(st)) => {
                        ui.install_status =
                            format!("Installer exited with {} for {}", st, engine.as_str());
                    }
                    Ok(Err(e)) => {
                        ui.install_status = format!("Install failed: {e}");
                    }
                    Err(e) => {
                        ui.install_status = format!("Install task error: {e}");
                    }
                }
            }
        }
        "uninstall_engine" => {
            if let Some(eng_str) = body.get("engine").and_then(|v| v.as_str()) {
                if let Some(engine) = EngineKind::from_str_loose(eng_str) {
                    let running_same = {
                        let st = ctx.app.supervisor.state_for(engine.category());
                        st.running && st.engine == engine
                    };
                    if running_same {
                        ctx.app.supervisor.stop_category(engine.category()).await;
                    }
                    let cfg = ctx.app.config.read().clone();
                    let cfg_bg = cfg.clone();
                    let res = tokio::task::spawn_blocking(move || {
                        crate::engines::uninstall_engine(engine, &cfg_bg)
                    })
                    .await;
                    let mut ui = ctx.ui.write();
                    match res {
                        Ok(Ok((cnt, freed))) => {
                            let gb = bytes_to_gb(freed);
                            let msg = format!(
                                "Uninstalled {} ({} item(s), freed {:.2} GB).",
                                engine.display_name(),
                                cnt,
                                gb
                            );
                            ui.engines = installed_engines_only(&cfg);
                            ui.install_status.clone_from(&msg);
                            ui.status_banner = msg;
                        }
                        Ok(Err(e)) => {
                            let msg = format!("Uninstall failed: {e}");
                            crate::logger::record_error(
                                "webapp/uninstall_engine",
                                "ERROR",
                                Some(engine.as_str()),
                                None,
                                None,
                                &msg,
                                None,
                            );
                            ui.install_status.clone_from(&msg);
                            ui.status_banner = msg;
                        }
                        Err(e) => {
                            let msg = format!("Uninstall task error: {e}");
                            ui.install_status.clone_from(&msg);
                            ui.status_banner = msg;
                        }
                    }
                }
            }
        }
        "cancel_modal" => {
            let cur = ctx.ui.read().screen.clone();
            let mut ui = ctx.ui.write();
            match cur {
                SessionScreen::SetupEngineInstall { .. } => {
                    ui.screen = SessionScreen::SetupEngineCategory;
                }
                SessionScreen::LoraPicker { model_id } => {
                    ui.screen = SessionScreen::LaunchPopup { model_id };
                }
                _ => {
                    ui.screen = SessionScreen::Dashboard;
                }
            }
        }
        "select_engine" => {
            if let Some(eng_str) = body.get("engine").and_then(|v| v.as_str()) {
                if let Some(eng) = EngineKind::from_str_loose(eng_str) {
                    let mut ui = ctx.ui.write();
                    ui.selected_engine = eng;
                }
            }
        }
        "save_models_dir" => {
            let input = body
                .get("models_dir")
                .and_then(|v| v.as_str())
                .map_or("", str::trim)
                .to_string();
            let (selected_engine, dir_str) = {
                let mut ui = ctx.ui.write();
                if !input.is_empty() {
                    ui.models_dir_input = input;
                }
                (ui.selected_engine, ui.models_dir_input.clone())
            };
            let path = if dir_str.trim().is_empty() {
                default_models_dir_for_engine(selected_engine)
            } else {
                expand_tilde(dir_str.trim())
            };
            let cfg_clone = {
                let mut cfg = ctx.app.config.write();
                cfg.engine = selected_engine;
                cfg.models_dir.clone_from(&path);
                cfg.setup_complete = true;
                let _unused = cfg.ensure_models_dir();
                let _unused = cfg.save();
                cfg.clone()
            };
            ctx.app.supervisor.set_engine_for(selected_engine);
            let mut ui = ctx.ui.write();
            ui.models = discover_models(&cfg_clone);
            ui.selected_model_id = ui.models.first().map(|m| m.id.clone());
            ui.tts_language_idx = 0;
            ui.screen = SessionScreen::Dashboard;
            ui.status_banner = format!(
                "Engine: {} | Models: {}",
                selected_engine.display_name(),
                path.display()
            );
        }
        "download_model" => {
            let family_id = body
                .get("family_id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let uncensored = body
                .get("uncensored")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let quant_id = body
                .get("quant_id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let ctx_size = body
                .get("ctx_size")
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(65_536);
            let kv_cache = body.get("kv_cache").and_then(|v| v.as_str()).map_or_else(
                || {
                    ctx.app
                        .downloads
                        .get_family(&family_id)
                        .map_or(KvCacheType::Fp16, |f| f.default_kv_cache)
                },
                |s| match s.trim().to_ascii_lowercase().as_str() {
                    "q8" | "q8_0" => KvCacheType::Q8,
                    "q4" | "q4_0" => KvCacheType::Q4,
                    _ => KvCacheType::Fp16,
                },
            );
            let kv_offload_ram = body
                .get("kv_offload_ram")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let cfg = ctx.app.config.read().clone();
            let app_ref = ctx.app.clone();
            let ctx_done = ctx.clone();
            match ctx.app.downloads.start_download(
                &cfg,
                &family_id,
                uncensored,
                &quant_id,
                ctx_size,
                kv_cache,
                kv_offload_ram,
                move |saved| {
                    let cfg_after = {
                        let mut c = app_ref.config.write();
                        c.models.insert(saved.id.clone(), saved.clone());
                        let _unused = c.save();
                        c.clone()
                    };
                    app_ref.supervisor.push_log(format!(
                        "[cobalt-server] Downloaded {} (ngram_storage={}, loras={})",
                        saved.id,
                        saved.ngram_storage.as_str(),
                        saved.lora_adapters.len()
                    ));
                    let mut ui = ctx_done.ui.write();
                    ui.models = discover_models(&cfg_after);
                    ui.status_banner = format!("Downloaded {} — ready to launch!", saved.id);
                },
            ) {
                Ok(()) => {
                    ctx.app.supervisor.push_log(format!(
                        "[cobalt-server] Starting download: {family_id} ({quant_id}, uncensored={uncensored})"
                    ));
                    ctx.ui.write().status_banner = format!("Downloading {family_id} {quant_id}...");
                }
                Err(e) => {
                    ctx.ui.write().status_banner = format!("Download error: {e}");
                }
            }
        }
        "download_cancel" => {
            ctx.app.downloads.cancel();
            ctx.ui.write().status_banner = "Cancelling download...".into();
        }
        "download_dismiss" => {
            ctx.app.downloads.clear_finished();
        }
        "catalog_refresh" => {
            let family_id = body
                .get("family_id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let uncensored = body
                .get("uncensored")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            match ctx
                .app
                .downloads
                .refresh_variant_from_hf(&family_id, uncensored)
                .await
            {
                Ok(cnt) => {
                    ctx.ui.write().status_banner =
                        format!("Refreshed {family_id} from Hugging Face ({cnt} quants).");
                }
                Err(e) => {
                    ctx.ui.write().status_banner = format!("HF refresh error: {e}");
                }
            }
        }
        "refresh_models" => {
            let cfg = ctx.app.config.read().clone();
            let mut ui = ctx.ui.write();
            ui.models = discover_models_for_home_category(&cfg, ui.active_home_category);
            ui.tts_voices = discover_tts_voices();
            ui.status_banner = format!("Refreshed models ({} found)", ui.models.len());
        }
        "select_model" => {
            if let Some(id) = body.get("model_id").and_then(|v| v.as_str()) {
                ctx.ui.write().selected_model_id = Some(id.to_string());
            }
        }
        "open_launch_popup" => {
            let model_id = body
                .get("model_id")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .or_else(|| ctx.ui.read().selected_model_id.clone());
            if let Some(mid) = model_id {
                let found = ctx.ui.read().models.iter().find(|m| m.id == mid).cloned();
                if let Some(m) = found {
                    let cfg_snap = ctx.app.config.read().clone();
                    let active_hc = ctx.ui.read().active_home_category;
                    let model_eng = m.config.engine.unwrap_or(cfg_snap.engine);
                    let is_llm_flow = active_hc == HomeCategory::Llm || model_eng.is_llm();
                    let is_audio_flow = matches!(active_hc, HomeCategory::Tts | HomeCategory::Stt)
                        || matches!(model_eng.category(), EngineCategory::Tts | EngineCategory::Stt);

                    if is_audio_flow {
                        let mut ui = ctx.ui.write();
                        ui.selected_model_id = Some(m.id.clone());
                        ui.metrics = sample_metrics();
                        ui.audio_cpu_only = m.config.audio_cpu_only;
                        ui.audio_vram_limit_mib = m.config.audio_vram_limit_mib.unwrap_or(0);
                        ui.audio_ram_limit_mib = m.config.audio_ram_limit_mib.unwrap_or(0);
                        ui.screen = SessionScreen::SelectAudioMemory { model_id: m.id };
                    } else if is_llm_flow {
                        let all_det = detect_engines(&cfg_snap);
                        let (eng_opt, needs_engram) = {
                            let mut ui = ctx.ui.write();
                            ui.selected_model_id = Some(m.id.clone());
                            let options = recommended_engines_for_model(
                                &ui.hw,
                                &m.id,
                                &m.path,
                                m.size_bytes,
                                &all_det,
                            );
                            let default_sel = options
                                .first()
                                .map_or(model_eng, |o| o.engine);
                            ui.launch_engine_options = options;
                            ui.launch_selected_engine = default_sel;
                            if m.is_ngram_folder && !m.config.confirmed {
                                open_engram_in_ui(&mut ui, &m, true);
                                (default_sel, true)
                            } else {
                                ui.lora_available = discover_lora_adapters(&cfg_snap);
                                ui.lora_selected.clone_from(&m.config.lora_adapters);
                                ui.screen = SessionScreen::LaunchPopup { model_id: m.id };
                                (default_sel, false)
                            }
                        };
                        let _ = (eng_opt, needs_engram);
                    } else {
                        {
                            let mut ui = ctx.ui.write();
                            ui.selected_model_id = Some(m.id.clone());
                            ui.screen = SessionScreen::Dashboard;
                        }
                        launch_model_web(&ctx, m.config).await;
                    }
                }
            }
        }
        "set_launch_engine" => {
            if let Some(eng_str) = body.get("engine").and_then(|v| v.as_str()) {
                if let Some(eng) = EngineKind::from_str_loose(eng_str) {
                    ctx.ui.write().launch_selected_engine = eng;
                }
            }
        }
        "set_audio_mem" => {
            let mut ui = ctx.ui.write();
            if let Some(cpu_only) = body.get("cpu_only").and_then(Value::as_bool) {
                ui.audio_cpu_only = cpu_only;
            }
            if let Some(vram) = body.get("vram_limit_mib").and_then(Value::as_u64) {
                ui.audio_vram_limit_mib = vram;
            }
            if let Some(ram) = body.get("ram_limit_mib").and_then(Value::as_u64) {
                ui.audio_ram_limit_mib = ram;
            }
        }
        "launch_with_audio_mem" => {
            let mid = body
                .get("model_id")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .or_else(|| match &ctx.ui.read().screen {
                    SessionScreen::SelectAudioMemory { model_id } => Some(model_id.clone()),
                    _ => None,
                });
            if let Some(model_id) = mid {
                let (m_opt, cpu_only, vram_lim, ram_lim) = {
                    let ui = ctx.ui.read();
                    let cpu_only = body
                        .get("cpu_only")
                        .and_then(Value::as_bool)
                        .unwrap_or(ui.audio_cpu_only);
                    let vram_lim = body
                        .get("vram_limit_mib")
                        .and_then(Value::as_u64)
                        .unwrap_or(ui.audio_vram_limit_mib);
                    let ram_lim = body
                        .get("ram_limit_mib")
                        .and_then(Value::as_u64)
                        .unwrap_or(ui.audio_ram_limit_mib);
                    (
                        ui.models.iter().find(|m| m.id == model_id).cloned(),
                        cpu_only,
                        vram_lim,
                        ram_lim,
                    )
                };
                if let Some(m) = m_opt {
                    let mut mc = m.config.clone();
                    mc.audio_cpu_only = cpu_only;
                    mc.audio_vram_limit_mib = if cpu_only || vram_lim == 0 {
                        None
                    } else {
                        Some(vram_lim)
                    };
                    mc.audio_ram_limit_mib = if ram_lim == 0 { None } else { Some(ram_lim) };
                    {
                        let mut cfg = ctx.app.config.write();
                        if let Some(eng) = mc.engine {
                            cfg.engine = eng;
                        }
                        cfg.models.insert(model_id.clone(), mc.clone());
                        let _unused = cfg.save();
                    }
                    let cfg_clone = ctx.app.config.read().clone();
                    {
                        let mut ui = ctx.ui.write();
                        ui.audio_cpu_only = cpu_only;
                        ui.audio_vram_limit_mib = vram_lim;
                        ui.audio_ram_limit_mib = ram_lim;
                        ui.models = discover_models_for_home_category(
                            &cfg_clone,
                            ui.active_home_category,
                        );
                        ui.screen = SessionScreen::Dashboard;
                    }
                    launch_model_web(&ctx, mc).await;
                }
            }
        }
        "open_lora_picker" => {
            let mid = body
                .get("model_id")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .or_else(|| match &ctx.ui.read().screen {
                    SessionScreen::LaunchPopup { model_id } => Some(model_id.clone()),
                    _ => None,
                });
            if let Some(model_id) = mid {
                let cfg_snap = ctx.app.config.read().clone();
                let mut ui = ctx.ui.write();
                ui.lora_available = discover_lora_adapters(&cfg_snap);
                ui.screen = SessionScreen::LoraPicker { model_id };
            }
        }
        "toggle_lora" => {
            if let Some(path_str) = body.get("path").and_then(|v| v.as_str()) {
                let p = PathBuf::from(path_str);
                let mut ui = ctx.ui.write();
                if let Some(pos) = ui.lora_selected.iter().position(|x| x == &p) {
                    ui.lora_selected.remove(pos);
                } else {
                    ui.lora_selected.push(p);
                }
            }
        }
        "rescan_loras" => {
            let cfg_snap = ctx.app.config.read().clone();
            let mut ui = ctx.ui.write();
            ui.lora_available = discover_lora_adapters(&cfg_snap);
            ui.status_banner = format!("Found {} LoRA adapter(s)", ui.lora_available.len());
        }
        "done_lora_picker" => {
            let mid = match &ctx.ui.read().screen {
                SessionScreen::LoraPicker { model_id } => Some(model_id.clone()),
                _ => body
                    .get("model_id")
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
            };
            if let Some(model_id) = mid {
                let lora_sel = ctx.ui.read().lora_selected.clone();
                {
                    let mut cfg = ctx.app.config.write();
                    if let Some(mc) = cfg.models.get_mut(&model_id) {
                        mc.lora_adapters = lora_sel;
                        let _unused = cfg.save();
                    }
                }
                let cfg_clone = ctx.app.config.read().clone();
                let mut ui = ctx.ui.write();
                ui.models = discover_models(&cfg_clone);
                ui.screen = SessionScreen::LaunchPopup { model_id };
            }
        }
        "launch_popup_run" => {
            let mid = body
                .get("model_id")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .or_else(|| match &ctx.ui.read().screen {
                    SessionScreen::LaunchPopup { model_id } => Some(model_id.clone()),
                    _ => None,
                });
            if let Some(model_id) = mid {
                let (m_opt, lora_sel, chosen_eng) = {
                    let ui = ctx.ui.read();
                    (
                        ui.models.iter().find(|m| m.id == model_id).cloned(),
                        ui.lora_selected.clone(),
                        ui.launch_selected_engine,
                    )
                };
                if let Some(m) = m_opt {
                    let mut mc = m.config.clone();
                    let prev_eng = mc.engine;
                    if chosen_eng.is_llm() {
                        mc.engine = Some(chosen_eng);
                        if prev_eng.is_some() && prev_eng != Some(chosen_eng) {
                            mc.extra_args.clear();
                        }
                    }
                    mc.lora_adapters = lora_sel;
                    {
                        let mut cfg = ctx.app.config.write();
                        if chosen_eng.is_llm() {
                            cfg.engine = chosen_eng;
                        }
                        cfg.models.insert(model_id.clone(), mc.clone());
                        let _unused = cfg.save();
                    }
                    let cfg_engine = mc.engine.unwrap_or_else(|| ctx.app.config.read().engine);
                    if cfg_engine.is_llm() {
                        ctx.app.supervisor.set_engine_for(cfg_engine);
                        let mut ui = ctx.ui.write();
                        ui.selected_engine = cfg_engine;
                        ui.setup_ctx_idx = ctx_stop_index(mc.ctx_size);
                        ui.setup_kv_cache = mc
                            .kv_cache_type
                            .unwrap_or_else(|| KvCacheType::default_for_model(&model_id));
                        ui.screen = SessionScreen::SelectContext { model_id };
                    } else {
                        ctx.ui.write().screen = SessionScreen::Dashboard;
                        launch_model_web(&ctx, mc).await;
                    }
                }
            }
        }
        "set_context_kv" => {
            if let Some(kv_str) = body.get("kv_cache").and_then(|v| v.as_str()) {
                let kv = match kv_str {
                    "q8_0" | "q8" => KvCacheType::Q8,
                    "q4_0" | "q4" => KvCacheType::Q4,
                    _ => KvCacheType::Fp16,
                };
                ctx.ui.write().setup_kv_cache = kv;
            }
        }
        "set_context_idx" => {
            if let Some(idx) = body.get("index").and_then(Value::as_u64) {
                let max_idx = CTX_STOPS.len().saturating_sub(1);
                ctx.ui.write().setup_ctx_idx = usize::try_from(idx).unwrap_or(max_idx).min(max_idx);
            }
        }
        "launch_with_context" => {
            let mid = body
                .get("model_id")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .or_else(|| match &ctx.ui.read().screen {
                    SessionScreen::SelectContext { model_id } => Some(model_id.clone()),
                    _ => None,
                });
            if let Some(model_id) = mid {
                let (m_opt, ctx_idx, kv_cache) = {
                    let ui = ctx.ui.read();
                    (
                        ui.models.iter().find(|m| m.id == model_id).cloned(),
                        ui.setup_ctx_idx,
                        ui.setup_kv_cache,
                    )
                };
                if let Some(m) = m_opt {
                    let ctx_size = CTX_STOPS[ctx_idx.min(CTX_STOPS.len() - 1)];
                    let metrics = ctx.ui.read().metrics.clone();
                    // Use the authoritative on-disk model config (model file, LoRA, extra args)
                    // instead of WebApp's potentially stale discovered-model cache.
                    let mut mc = ctx
                        .app
                        .config
                        .read()
                        .models
                        .get(&model_id)
                        .cloned()
                        .unwrap_or_else(|| m.config.clone());
                    let has_lora = mc.lora_adapters.iter().any(|p| p.exists());
                    let est = estimate_context_memory_with_options(
                        ctx_size,
                        Some(&model_id),
                        Some(m.size_bytes),
                        kv_cache,
                        has_lora,
                        &metrics,
                    );
                    mc.ctx_size = ctx_size;
                    mc.kv_cache_type = Some(kv_cache);
                    mc.kv_offload_ram = est.ram_offload_enabled;
                    {
                        let mut cfg = ctx.app.config.write();
                        cfg.ctx_size = ctx_size;
                        cfg.target_vram_mib = Some(est.vram_total_est_mib);
                        cfg.target_ram_offload_mib = if est.ram_offload_enabled {
                            est.ram_offload_mib
                        } else {
                            0
                        };
                        cfg.models.insert(model_id.clone(), mc.clone());
                        let _unused = cfg.save();
                    }
                    let cfg_clone = ctx.app.config.read().clone();
                    {
                        let mut ui = ctx.ui.write();
                        ui.models = discover_models(&cfg_clone);
                        ui.screen = SessionScreen::Dashboard;
                    }
                    launch_model_web(&ctx, mc).await;
                }
            }
        }
        "save_engram_choice" => {
            let screen = ctx.ui.read().screen.clone();
            let (model_id, start_after) = match screen {
                SessionScreen::EngramQuestion {
                    model_id,
                    start_after_save,
                } => (model_id, start_after_save),
                _ => (
                    body.get("model_id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    false,
                ),
            };
            if let Some(idx) = body.get("index").and_then(Value::as_u64) {
                let engram_path = usize::try_from(idx).ok().and_then(|i| {
                    ctx.ui
                        .read()
                        .engram_options
                        .get(i)
                        .and_then(|(_, p)| p.clone())
                });
                if let Some(mc) = save_engram_choice_web(&ctx, &model_id, engram_path) {
                    if start_after {
                        let cfg_engine = mc.engine.unwrap_or_else(|| ctx.app.config.read().engine);
                        if cfg_engine.is_llm() {
                            let mut ui = ctx.ui.write();
                            ui.setup_ctx_idx = ctx_stop_index(mc.ctx_size);
                            ui.setup_kv_cache = mc
                                .kv_cache_type
                                .unwrap_or_else(|| KvCacheType::default_for_model(&model_id));
                            ui.screen = SessionScreen::SelectContext { model_id };
                        } else {
                            ctx.ui.write().screen = SessionScreen::Dashboard;
                            launch_model_web(&ctx, mc).await;
                        }
                    } else {
                        ctx.ui.write().screen = SessionScreen::ModelConfig { model_id };
                    }
                }
            }
        }
        "open_model_config" => {
            let mid = body
                .get("model_id")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .or_else(|| ctx.ui.read().selected_model_id.clone());
            if let Some(model_id) = mid {
                let mut ui = ctx.ui.write();
                ui.selected_model_id = Some(model_id.clone());
                ui.screen = SessionScreen::ModelConfig { model_id };
            }
        }
        "open_engram_from_config" => {
            let mid = body
                .get("model_id")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .or_else(|| match &ctx.ui.read().screen {
                    SessionScreen::ModelConfig { model_id } => Some(model_id.clone()),
                    _ => None,
                });
            if let Some(model_id) = mid {
                let found = ctx
                    .ui
                    .read()
                    .models
                    .iter()
                    .find(|m| m.id == model_id)
                    .cloned();
                if let Some(m) = found {
                    let mut ui = ctx.ui.write();
                    if m.is_ngram_folder {
                        open_engram_in_ui(&mut ui, &m, false);
                    } else {
                        ui.status_banner = "Not an ngram folder model.".into();
                    }
                }
            }
        }
        "toggle_ngram_storage" => {
            let mid = body
                .get("model_id")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .or_else(|| match &ctx.ui.read().screen {
                    SessionScreen::ModelConfig { model_id } => Some(model_id.clone()),
                    _ => None,
                });
            if let Some(model_id) = mid {
                let found = ctx
                    .ui
                    .read()
                    .models
                    .iter()
                    .find(|m| m.id == model_id)
                    .cloned();
                if let Some(m) = found {
                    let mut mc = m.config;
                    mc.ngram_storage = match mc.ngram_storage {
                        NgramStorageMode::Nvme => NgramStorageMode::Ram,
                        NgramStorageMode::Ram => NgramStorageMode::Nvme,
                    };
                    let cfg_clone = {
                        let mut cfg = ctx.app.config.write();
                        cfg.models.insert(model_id.clone(), mc.clone());
                        let _unused = cfg.save();
                        cfg.clone()
                    };
                    let mut ui = ctx.ui.write();
                    ui.models = discover_models(&cfg_clone);
                    ui.status_banner = format!(
                        "Set {} ngram storage to {}",
                        model_id,
                        mc.ngram_storage.as_str().to_uppercase()
                    );
                }
            }
        }
        "set_model_ctx" => {
            let mid = body
                .get("model_id")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .or_else(|| match &ctx.ui.read().screen {
                    SessionScreen::ModelConfig { model_id } => Some(model_id.clone()),
                    _ => None,
                });
            if let (Some(model_id), Some(idx)) = (mid, body.get("index").and_then(Value::as_u64)) {
                let max_idx = CTX_STOPS.len() - 1;
                let ctx_size = CTX_STOPS[usize::try_from(idx).unwrap_or(max_idx).min(max_idx)];
                let found = ctx
                    .ui
                    .read()
                    .models
                    .iter()
                    .find(|m| m.id == model_id)
                    .cloned();
                if let Some(m) = found {
                    let mut mc = m.config;
                    mc.ctx_size = ctx_size;
                    let cfg_clone = {
                        let mut cfg = ctx.app.config.write();
                        cfg.models.insert(model_id, mc);
                        let _unused = cfg.save();
                        cfg.clone()
                    };
                    let mut ui = ctx.ui.write();
                    ui.models = discover_models(&cfg_clone);
                }
            }
        }
        "focus_category" => {
            if let Some(cat) = body
                .get("category")
                .and_then(|v| v.as_str())
                .and_then(EngineCategory::from_str_loose)
            {
                let slot = ctx.app.supervisor.state_for(cat);
                let target_engine = if slot.running {
                    slot.engine
                } else {
                    let cur = ctx.app.config.read().clone();
                    if cur.engine.category() == cat {
                        cur.engine
                    } else {
                        detect_engines(&cur)
                            .into_iter()
                            .find(|e| e.installed && e.kind.category() == cat)
                            .map_or(slot.engine, |e| e.kind)
                    }
                };
                let cfg_clone = {
                    let mut cfg = ctx.app.config.write();
                    if cfg.engine != target_engine {
                        cfg.engine = target_engine;
                        cfg.models_dir = default_models_dir_for_engine(target_engine);
                        let _unused = cfg.ensure_models_dir();
                        let _unused = cfg.save();
                    }
                    cfg.clone()
                };
                ctx.app.supervisor.set_engine_for(target_engine);
                let mut ui = ctx.ui.write();
                ui.selected_engine = target_engine;
                ui.models_dir_input = cfg_clone.models_dir.display().to_string();
                ui.models = discover_models(&cfg_clone);
                ui.selected_model_id = if slot.running {
                    slot.model_id
                        .or_else(|| ui.models.first().map(|m| m.id.clone()))
                } else {
                    ui.models.first().map(|m| m.id.clone())
                };
                ui.screen = SessionScreen::Dashboard;
            }
        }
        "stop_model" => {
            let cat_param = body.get("category").and_then(|v| v.as_str()).map(str::trim);
            let banner = if cat_param.is_some_and(|s| s.eq_ignore_ascii_case("all")) {
                ctx.app.supervisor.stop_all().await;
                let stopped_addons = crate::addons::stop_all_addons().await;
                if stopped_addons.is_empty() {
                    "Stopped all inference engines.".to_string()
                } else {
                    format!(
                        "Stopped all inference engines & addons ({}).",
                        stopped_addons.join(", ")
                    )
                }
            } else {
                let target_cat = cat_param
                    .and_then(EngineCategory::from_str_loose)
                    .unwrap_or_else(|| ctx.app.config.read().engine.category());
                let sup_was_running = ctx.app.supervisor.state_for(target_cat).running;
                ctx.app.supervisor.stop_category(target_cat).await;
                if !sup_was_running
                    && target_cat == EngineCategory::Stt
                    && crate::addons::stop_whisper_addon().await
                {
                    "Stopped Whisper Always-On STT addon (:8081).".to_string()
                } else if !sup_was_running && target_cat == EngineCategory::Tts {
                    let mut stopped_addons = Vec::new();
                    if crate::addons::stop_webchat_addon().await {
                        stopped_addons.push("webchat");
                    }
                    if crate::chim::stop_chim_addon().await {
                        stopped_addons.push("chim");
                    }
                    if stopped_addons.is_empty() {
                        format!(
                            "Stopped {} inference engine (:{}).",
                            target_cat.as_str(),
                            target_cat.default_port()
                        )
                    } else {
                        format!(
                            "Stopped {} addon(s) & audio.cpp TTS.",
                            stopped_addons.join(", ")
                        )
                    }
                } else {
                    format!(
                        "Stopped {} inference engine (:{}).",
                        target_cat.as_str(),
                        if target_cat == EngineCategory::Llm {
                            ctx.app.config.read().port
                        } else {
                            target_cat.default_port()
                        }
                    )
                }
            };
            let tts_still_running = ctx.app.supervisor.state_for(EngineCategory::Tts).running;
            let mut ui = ctx.ui.write();
            if !tts_still_running {
                ui.tts_pending = None;
                ui.tts_synthesizing = false;
                ui.tts_error = None;
            }
            ui.status_banner = banner;
        }
        "tts_update" => {
            let (backend_running, backend_engine, active_mid, active_mfile) = {
                let st = ctx.app.supervisor.state_for(EngineCategory::Tts);
                (st.running, st.engine, st.model_id, st.model_file)
            };
            let cfg_engine = ctx.app.config.read().engine;
            let mut ui = ctx.ui.write();
            if let Some(dm) = body.get("demo_model_id") {
                if dm.is_null() {
                    ui.tts_demo_model_id = None;
                } else if let Some(s) = dm.as_str() {
                    let trimmed = s.trim();
                    ui.tts_demo_model_id = if trimmed.is_empty() {
                        None
                    } else {
                        Some(trimmed.to_string())
                    };
                }
                ui.tts_builtin_voice_idx = 0;
                ui.tts_clone_voice_idx = 0;
                ui.tts_voice_idx = 0;
            }
            let (demo_engine, demo_mid, demo_mfile, _) = resolve_demo_model(
                ui.tts_demo_model_id.as_deref(),
                &ui.models,
                backend_running,
                backend_engine,
                active_mid.as_deref(),
                active_mfile.as_deref(),
                cfg_engine,
            );
            let langs_len = tts_languages_for_engine(demo_engine).len();
            let cat =
                discover_tts_voice_catalog(demo_engine, demo_mid.as_deref(), demo_mfile.as_deref());
            if let Some(mode) = body.get("voice_mode").and_then(|v| v.as_str()) {
                if mode == "builtin" || mode == "clone" {
                    ui.tts_voice_mode = mode.to_string();
                }
            }
            if let Some(v) = body.get("builtin_voice_idx").and_then(Value::as_u64) {
                let max = cat.builtin.len().saturating_sub(1);
                ui.tts_builtin_voice_idx = usize::try_from(v).unwrap_or(max).min(max);
                ui.tts_voice_mode = "builtin".to_string();
            }
            if let Some(v) = body.get("clone_voice_idx").and_then(Value::as_u64) {
                let max = cat.clone.len().saturating_sub(1);
                ui.tts_clone_voice_idx = usize::try_from(v).unwrap_or(max).min(max);
                ui.tts_voice_mode = "clone".to_string();
            }
            let eff_mode = effective_voice_mode(&cat, &ui.tts_voice_mode);
            ui.tts_voices = if eff_mode == "builtin" && !cat.builtin.is_empty() {
                cat.builtin
            } else if !cat.clone.is_empty() {
                cat.clone
            } else {
                discover_tts_voices_for(demo_engine, demo_mid.as_deref(), demo_mfile.as_deref())
            };
            if let Some(v) = body.get("input").and_then(|v| v.as_str()) {
                ui.tts_input = v.to_string();
            }
            if let Some(v) = body.get("voice_idx").and_then(Value::as_u64) {
                let max = ui.tts_voices.len().saturating_sub(1);
                ui.tts_voice_idx = usize::try_from(v).unwrap_or(max).min(max);
            }
            if let Some(v) = body.get("language_idx").and_then(Value::as_u64) {
                let max = langs_len.saturating_sub(1);
                ui.tts_language_idx = usize::try_from(v).unwrap_or(max).min(max);
            }
            if let Some(v) = body.get("temp_tenths").and_then(Value::as_u64) {
                ui.tts_temp_tenths = u32::try_from(v.clamp(1, 15)).unwrap_or(15);
            }
            if let Some(v) = body.get("top_p_pct").and_then(Value::as_u64) {
                ui.tts_top_p_pct = u32::try_from(v.clamp(10, 100)).unwrap_or(100);
            }
            if let Some(v) = body.get("top_k_idx").and_then(Value::as_u64) {
                let max = TTS_TOPK_STOPS.len() - 1;
                ui.tts_top_k_idx = usize::try_from(v).unwrap_or(max).min(max);
            }
            if let Some(v) = body.get("ras_idx").and_then(Value::as_u64) {
                let max = TTS_RAS_STOPS.len() - 1;
                ui.tts_ras_idx = usize::try_from(v).unwrap_or(max).min(max);
            }
            if let Some(v) = body.get("scene_idx").and_then(Value::as_u64) {
                let max = TTS_SCENES.len() - 1;
                ui.tts_scene_idx = usize::try_from(v).unwrap_or(max).min(max);
            }
            if let Some(v) = body.get("stream").and_then(Value::as_bool) {
                ui.tts_stream = v;
            }
        }
        "tts_speak" => {
            if let Some(v) = body.get("input").and_then(|v| v.as_str()) {
                ctx.ui.write().tts_input = v.to_string();
            }
            ctx.app.supervisor.refresh_running_status();
            let (backend_running, backend_engine, backend_mid, backend_mfile) = {
                let st = ctx.app.supervisor.state_for(EngineCategory::Tts);
                (st.running, st.engine, st.model_id, st.model_file)
            };

            let cfg_engine = ctx.app.config.read().engine;
            let (demo_engine, demo_mid, demo_mfile, demo_is_isolated, can_run) = {
                let ui = ctx.ui.read();
                let (de, dm, df, iso) = resolve_demo_model(
                    ui.tts_demo_model_id.as_deref(),
                    &ui.models,
                    backend_running,
                    backend_engine,
                    backend_mid.as_deref(),
                    backend_mfile.as_deref(),
                    cfg_engine,
                );
                drop(ui);
                let ok = (iso && de == EngineKind::AudioCpp && dm.is_some() && df.is_some())
                    || (backend_running && backend_engine.category() == EngineCategory::Tts);
                (de, dm, df, iso, ok)
            };

            if can_run {
                let langs = tts_languages_for_engine(demo_engine);
                let cat = discover_tts_voice_catalog(
                    demo_engine,
                    demo_mid.as_deref(),
                    demo_mfile.as_deref(),
                );
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.subsec_nanos() as usize);
                let req = {
                    let ui = ctx.ui.read();
                    let text = ui.tts_input.trim().to_string();
                    let eff_mode = effective_voice_mode(&cat, &ui.tts_voice_mode);
                    let raw_voice = if eff_mode == "builtin" && !cat.builtin.is_empty() {
                        cat.builtin
                            .get(ui.tts_builtin_voice_idx.min(cat.builtin.len() - 1))
                            .cloned()
                            .unwrap_or_else(|| "random".to_string())
                    } else if !cat.clone.is_empty() {
                        cat.clone
                            .get(ui.tts_clone_voice_idx.min(cat.clone.len() - 1))
                            .cloned()
                            .unwrap_or_else(|| "random".to_string())
                    } else {
                        "random".to_string()
                    };
                    // Resolve "random" within the chosen section so Built-in stays built-in and Clone stays clone.
                    let voice = if raw_voice == "random" {
                        let pool: Vec<&String> = if eff_mode == "builtin" {
                            cat.builtin
                                .iter()
                                .filter(|v| *v != "random" && *v != "none")
                                .collect()
                        } else {
                            cat.clone
                                .iter()
                                .filter(|v| *v != "random" && *v != "none")
                                .collect()
                        };
                        if pool.is_empty() {
                            raw_voice
                        } else {
                            pool[nanos % pool.len()].clone()
                        }
                    } else {
                        raw_voice
                    };
                    let (lang_code, lang_label) = langs
                        .get(ui.tts_language_idx)
                        .copied()
                        .unwrap_or(("en", "English"));
                    let temp = f64::from(ui.tts_temp_tenths) / 10.0;
                    let top_p = f64::from(ui.tts_top_p_pct) / 100.0;
                    let top_k = TTS_TOPK_STOPS.get(ui.tts_top_k_idx).copied().unwrap_or(50);
                    let ras = TTS_RAS_STOPS.get(ui.tts_ras_idx).copied().unwrap_or(7);
                    let scene = TTS_SCENES
                        .get(ui.tts_scene_idx)
                        .map_or("Audio is recorded from a quiet room.", |(_, d)| *d)
                        .to_string();
                    PendingTtsRequest {
                        text,
                        voice,
                        voice_mode: eff_mode,
                        language: lang_code.to_string(),
                        language_label: lang_label.to_string(),
                        temp,
                        top_p,
                        top_k,
                        ras_win_len: ras,
                        scene_desc: scene,
                        stream: ui.tts_stream,
                        demo_model_id: if demo_is_isolated {
                            demo_mid.clone()
                        } else {
                            None
                        },
                        demo_model_file: if demo_is_isolated {
                            demo_mfile.clone()
                        } else {
                            None
                        },
                    }
                };

                if req.text.is_empty() {
                    let mut ui = ctx.ui.write();
                    ui.tts_error = None;
                    ui.tts_status = "Type something first, then click Speak.".into();
                } else if !demo_is_isolated && !is_tts_backend_ready(&ctx).await {
                    let need_waiter = {
                        let mut ui = ctx.ui.write();
                        ui.tts_error = None;
                        ui.tts_pending = Some(req);
                        ui.tts_status =
                            "Model is loading — Speak request queued, will run when ready..."
                                .into();
                        if ui.tts_waiter_active {
                            false
                        } else {
                            ui.tts_waiter_active = true;
                            true
                        }
                    };
                    if need_waiter {
                        spawn_pending_tts_waiter(ctx.clone());
                    }
                } else {
                    {
                        let mut ui = ctx.ui.write();
                        ui.tts_error = None;
                        ui.tts_pending = None;
                        ui.tts_synthesizing = true;
                        ui.tts_status = format!(
                            "Synthesizing ({}, voice '{}')...",
                            req.language_label, req.voice
                        );
                    }
                    let ctx_run = ctx.clone();
                    tokio::spawn(async move {
                        execute_tts_request(ctx_run, req).await;
                    });
                }
            } else {
                let mut ui = ctx.ui.write();
                ui.tts_error = Some("Start a TTS model or pick a demo model first!".into());
                ui.tts_status = "Start a TTS model or pick a demo model first!".into();
                ui.tts_pending = None;
                ui.tts_synthesizing = false;
            }
        }
        _ => {}
    }

    ctx.persist_snapshot_best_effort();
    Json(build_state_json(&ctx))
}

/// Receives browser console/runtime/fetch errors into the in-memory console log view.
async fn handle_client_log(
    State(ctx): State<Arc<WebContext>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let level = body
        .get("level")
        .and_then(|v| v.as_str())
        .unwrap_or("ERROR")
        .to_ascii_uppercase();
    let msg = body
        .get("message")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if !msg.is_empty() && !crate::logger::is_sensitive_audio_log_line(msg) {
        if matches!(level.as_str(), "ERROR" | "WARN" | "WARNING" | "FATAL") {
            crate::logger::record_error("browser/client", &level, None, None, None, msg, None);
        }
        let formatted = format!("[BROWSER/{level}] {msg}");
        let mut logs = ctx.app.supervisor.logs.write();
        if logs.len() >= 500 {
            logs.pop_front();
        }
        logs.push_back(formatted);
    }
    Json(json!({ "ok": true }))
}

async fn handle_get_errors() -> Json<Value> {
    let errors = crate::logger::read_recent_errors(200);
    Json(json!({
        "log_path": crate::logger::error_log_path().display().to_string(),
        "retention_days": crate::logger::ERROR_RETENTION_SECS / 86_400,
        "count": errors.len(),
        "errors": errors,
    }))
}

#[expect(
    clippy::too_many_lines,
    reason = "assembles the complete addons, Whisper, and Webchat status/config JSON payload"
)]
async fn handle_addons_get(State(ctx): State<Arc<WebContext>>) -> Json<Value> {
    let (addons, online) = crate::addons::fetch_addon_catalog().await;
    let cfg = ctx.app.config.read().clone();
    let status = crate::addons::whisper_addon_status(&cfg);
    let wcfg = crate::addons::WhisperAddonConfig::load();
    let installed_models = crate::addons::list_installed_whisper_models();
    let whisper_families: Vec<Value> = crate::catalog::default_catalog()
        .into_iter()
        .filter(|f| f.category_key == "stt" && f.target_engine == Some(EngineKind::Whisper))
        .map(|f| {
            let quants: Vec<Value> = f
                .standard
                .quants
                .iter()
                .map(|q| {
                    let fname = q.files.first().map_or("", |fl| fl.filename.as_str());
                    let is_inst = installed_models.iter().any(|m| {
                        m.id.eq_ignore_ascii_case(&q.model_id)
                            || (!fname.is_empty() && m.filename.eq_ignore_ascii_case(fname))
                    });
                    json!({
                        "quant_id": q.quant_id,
                        "model_id": q.model_id,
                        "filename": fname,
                        "size_label": q.size_label,
                        "recommended": q.recommended,
                        "installed": is_inst,
                    })
                })
                .collect();
            json!({
                "id": f.id,
                "name": f.name,
                "quants": quants,
            })
        })
        .collect();

    let webchat_status = crate::addons::webchat_addon_status(&cfg);
    let webchat_cfg = crate::webchat::WebchatAddonConfig::load();
    let chim_status = crate::chim::chim_addon_status(&cfg);
    let chim_cfg = crate::chim::ChimAddonConfig::load();
    let chim_voices = crate::proxy::list_voice_wav_stems(&crate::chim::voices_dir());
    let codeweb_status = crate::codeweb::codeweb_addon_status(&cfg);
    let codeweb_cfg = crate::codeweb::CodewebAddonConfig::load();
    let audiocpp_models = crate::webchat::list_installed_audiocpp_models();
    let mut voices_by_model = std::collections::HashMap::new();
    for m in &audiocpp_models {
        voices_by_model.insert(m.id.clone(), crate::webchat::list_voices_for_model(m));
    }

    // Available LLM engines, LLM models, and GPUs for WebChat auto-launch & Voice VRAM pool UI
    let llm_engines: Vec<Value> = detect_engines(&cfg)
        .into_iter()
        .filter(|e| e.kind.is_llm())
        .map(|e| {
            json!({
                "id": e.kind.as_str(),
                "name": e.kind.display_name(),
                "installed": e.installed,
            })
        })
        .collect();
    let mut llm_disc_cfg = cfg;
    if !llm_disc_cfg.engine.is_llm() {
        llm_disc_cfg.engine = EngineKind::Pxa;
    }
    let llm_models: Vec<Value> = discover_models(&llm_disc_cfg)
        .into_iter()
        .map(|m| {
            json!({
                "id": m.id,
                "size_gb": bytes_to_gb(m.size_bytes),
            })
        })
        .collect();
    let gpus_list: Vec<Value> = sample_metrics()
        .gpus
        .into_iter()
        .enumerate()
        .map(|(idx, g)| {
            json!({
                "index": idx,
                "name": g.name,
                "vram_total_mib": g.vram_total_mib,
            })
        })
        .collect();

    Json(json!({
        "repo": crate::addons::ADDONS_REPO,
        "online": online,
        "addons": addons,
        "whisper": {
            "status": status,
            "config": wcfg,
            "config_path": crate::addons::whisper_config_path().display().to_string(),
            "installed_models": installed_models,
            "catalog_families": whisper_families,
        },
        "webchat": {
            "status": webchat_status,
            "config": webchat_cfg,
            "config_path": crate::webchat::webchat_config_path().display().to_string(),
            "chats_dir": crate::webchat::webchat_chats_dir().display().to_string(),
            "tts_models": audiocpp_models,
            "voices_by_model": voices_by_model,
            "llm_engines": llm_engines,
            "llm_models": llm_models,
            "gpus": gpus_list,
        },
        "chim": {
            "status": chim_status,
            "config": chim_cfg,
            "config_path": crate::chim::chim_config_path().display().to_string(),
            "tts_models": audiocpp_models,
            "voices": chim_voices,
            "gpus": gpus_list,
        },
        "codeweb": {
            "status": codeweb_status,
            "config": codeweb_cfg,
            "config_path": crate::codeweb::codeweb_config_path().display().to_string(),
        }
    }))
}

async fn handle_addons_install(
    State(ctx): State<Arc<WebContext>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let id = body
        .get("id")
        .and_then(|v| v.as_str())
        .unwrap_or("whisper")
        .to_string();
    match crate::addons::install_addon_from_github(&id).await {
        Ok(dest) => {
            ctx.ui.write().status_banner = format!("Installed addon '{}' → {}", id, dest.display());
            Json(json!({
                "ok": true,
                "id": id,
                "installed_to": dest.display().to_string(),
            }))
        }
        Err(e) => Json(json!({ "ok": false, "error": e.to_string() })),
    }
}

async fn handle_whisper_addon_save(
    State(ctx): State<Arc<WebContext>>,
    Json(wcfg): Json<crate::addons::WhisperAddonConfig>,
) -> Json<Value> {
    match wcfg.save() {
        Ok(()) => {
            let cfg = ctx.app.config.read().clone();
            let status = crate::addons::whisper_addon_status(&cfg);
            ctx.ui.write().status_banner = format!(
                "Saved Whisper addon config (model={}, port={})",
                wcfg.model_id, wcfg.port
            );
            Json(json!({ "ok": true, "config": wcfg, "status": status }))
        }
        Err(e) => Json(json!({ "ok": false, "error": e.to_string() })),
    }
}

async fn handle_whisper_addon_start(State(ctx): State<Arc<WebContext>>) -> Json<Value> {
    let cfg = ctx.app.config.read().clone();
    // If already running, restart so any saved config changes take effect.
    if crate::addons::is_whisper_addon_running() {
        let _ = crate::addons::stop_whisper_addon().await;
    }
    match crate::addons::start_whisper_addon(&cfg).await {
        Ok(st) => {
            ctx.ui.write().status_banner = format!(
                "Whisper addon live on {} (model={})",
                st.endpoint_url, st.model_id
            );
            Json(json!({ "ok": true, "status": st }))
        }
        Err(e) => Json(json!({ "ok": false, "error": e.to_string() })),
    }
}

async fn handle_whisper_addon_stop(State(ctx): State<Arc<WebContext>>) -> Json<Value> {
    let stopped = crate::addons::stop_whisper_addon().await;
    let cfg = ctx.app.config.read().clone();
    let st = crate::addons::whisper_addon_status(&cfg);
    ctx.ui.write().status_banner = if stopped {
        "Whisper addon stopped.".to_string()
    } else {
        "Whisper addon was not running.".to_string()
    };
    Json(json!({ "ok": true, "stopped": stopped, "status": st }))
}

async fn handle_webchat_addon_save(
    State(ctx): State<Arc<WebContext>>,
    Json(wcfg): Json<crate::webchat::WebchatAddonConfig>,
) -> Json<Value> {
    match wcfg.save() {
        Ok(()) => {
            let cfg = ctx.app.config.read().clone();
            let status = crate::addons::webchat_addon_status(&cfg);
            ctx.ui.write().status_banner = format!(
                "Saved Webchat addon config (port={}, tts={})",
                wcfg.port, wcfg.tts_model
            );
            Json(json!({ "ok": true, "config": wcfg, "status": status }))
        }
        Err(e) => Json(json!({ "ok": false, "error": e.to_string() })),
    }
}

async fn handle_webchat_addon_start(State(ctx): State<Arc<WebContext>>) -> Json<Value> {
    let cfg = ctx.app.config.read().clone();
    if crate::addons::is_webchat_addon_running() {
        let _ = crate::addons::stop_webchat_addon().await;
    }
    match crate::addons::start_webchat_addon(&cfg).await {
        Ok(st) => {
            ctx.ui.write().status_banner = format!(
                "Webchat addon live at {} (PID {})",
                st.endpoint_url,
                st.pid.unwrap_or(0)
            );
            Json(json!({ "ok": true, "status": st }))
        }
        Err(e) => Json(json!({ "ok": false, "error": e.to_string() })),
    }
}

async fn handle_webchat_addon_stop(State(ctx): State<Arc<WebContext>>) -> Json<Value> {
    let stopped = crate::addons::stop_webchat_addon().await;
    let cfg = ctx.app.config.read().clone();
    let st = crate::addons::webchat_addon_status(&cfg);
    ctx.ui.write().status_banner = if stopped {
        "Webchat addon stopped.".to_string()
    } else {
        "Webchat addon was not running.".to_string()
    };
    Json(json!({ "ok": true, "stopped": stopped, "status": st }))
}

async fn handle_chim_addon_save(
    State(ctx): State<Arc<WebContext>>,
    Json(ccfg): Json<crate::chim::ChimAddonConfig>,
) -> Json<Value> {
    match ccfg.save() {
        Ok(()) => {
            let server_cfg = ctx.app.config.read().clone();
            let status = crate::chim::chim_addon_status(&server_cfg);
            ctx.ui.write().status_banner = format!(
                "Saved CHIM addon config (port={}, model={})",
                ccfg.port, ccfg.tts_model
            );
            Json(json!({ "ok": true, "config": ccfg, "status": status }))
        }
        Err(e) => Json(json!({ "ok": false, "error": e.to_string() })),
    }
}

async fn handle_chim_addon_start(State(ctx): State<Arc<WebContext>>) -> Json<Value> {
    let cfg = ctx.app.config.read().clone();
    if crate::chim::is_chim_addon_running() {
        let _ = crate::chim::stop_chim_addon().await;
    }
    match crate::chim::start_chim_addon(&cfg).await {
        Ok(st) => {
            ctx.ui.write().status_banner = format!(
                "CHIM addon live at {} (PID {})",
                st.endpoint_url,
                st.pid.unwrap_or(0)
            );
            Json(json!({ "ok": true, "status": st }))
        }
        Err(e) => Json(json!({ "ok": false, "error": e.to_string() })),
    }
}

async fn handle_chim_addon_stop(State(ctx): State<Arc<WebContext>>) -> Json<Value> {
    let stopped = crate::chim::stop_chim_addon().await;
    let cfg = ctx.app.config.read().clone();
    let st = crate::chim::chim_addon_status(&cfg);
    ctx.ui.write().status_banner = if stopped {
        "CHIM addon stopped.".to_string()
    } else {
        "CHIM addon was not running.".to_string()
    };
    Json(json!({ "ok": true, "stopped": stopped, "status": st }))
}

async fn handle_codeweb_addon_save(
    State(ctx): State<Arc<WebContext>>,
    Json(cwcfg): Json<crate::codeweb::CodewebAddonConfig>,
) -> Json<Value> {
    match cwcfg.save() {
        Ok(()) => {
            let cfg = ctx.app.config.read().clone();
            let status = crate::codeweb::codeweb_addon_status(&cfg);
            ctx.ui.write().status_banner =
                format!("Saved CodeWeb addon config (port={})", cwcfg.port);
            Json(json!({ "ok": true, "config": cwcfg, "status": status }))
        }
        Err(e) => Json(json!({ "ok": false, "error": e.to_string() })),
    }
}

async fn handle_codeweb_addon_start(State(ctx): State<Arc<WebContext>>) -> Json<Value> {
    let cfg = ctx.app.config.read().clone();
    if crate::codeweb::is_codeweb_addon_running() {
        let _ = crate::codeweb::stop_codeweb_addon().await;
    }
    match crate::codeweb::start_codeweb_addon(&cfg).await {
        Ok(st) => {
            ctx.ui.write().status_banner = format!(
                "CodeWeb addon live at {} (PID {})",
                st.base_url,
                st.pid.unwrap_or(0)
            );
            Json(json!({ "ok": true, "status": st }))
        }
        Err(e) => Json(json!({ "ok": false, "error": e.to_string() })),
    }
}

async fn handle_codeweb_addon_stop(State(ctx): State<Arc<WebContext>>) -> Json<Value> {
    let stopped = crate::codeweb::stop_codeweb_addon().await;
    let cfg = ctx.app.config.read().clone();
    let st = crate::codeweb::codeweb_addon_status(&cfg);
    ctx.ui.write().status_banner = if stopped {
        "CodeWeb addon stopped.".to_string()
    } else {
        "CodeWeb addon was not running.".to_string()
    };
    Json(json!({ "ok": true, "stopped": stopped, "status": st }))
}

async fn handle_image_generate(Json(body): Json<Value>) -> Json<Value> {
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(300))
        .build()
    {
        Ok(c) => c,
        Err(e) => return Json(json!({ "ok": false, "error": e.to_string() })),
    };
    let t0 = std::time::Instant::now();
    match client
        .post("http://127.0.0.1:8083/v1/images/generations")
        .json(&body)
        .send()
        .await
    {
        Ok(resp) => {
            let status = resp.status();
            let v: Value = resp.json().await.unwrap_or_else(|_| json!({}));
            if status.is_success() {
                Json(json!({
                    "ok": true,
                    "elapsed_s": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
                    "b64_json": v.pointer("/data/0/b64_json"),
                    "engine": v.get("engine"),
                    "model": v.get("model"),
                }))
            } else {
                Json(json!({
                    "ok": false,
                    "error": v.get("error").and_then(|e| e.as_str()).unwrap_or("Image generation failed"),
                    "raw": v,
                }))
            }
        }
        Err(e) => Json(json!({ "ok": false, "error": format!("Failed to reach :8083 — {}", e) })),
    }
}

async fn handle_get_catalog(State(ctx): State<Arc<WebContext>>) -> Json<Value> {
    let cfg = ctx.app.config.read().clone();
    let catalog = ctx.app.downloads.catalog();
    let installed = crate::catalog::installed_map_for_catalog(&cfg, &catalog);
    let download_root =
        crate::catalog::download_root_for(&cfg, cfg.engine.category(), Some(cfg.engine));
    let download_roots = json!({
        "llm": crate::catalog::download_root_for(&cfg, EngineCategory::Llm, None),
        "stt": crate::catalog::download_root_for(&cfg, EngineCategory::Stt, None),
        "tts": crate::catalog::download_root_for(&cfg, EngineCategory::Tts, Some(EngineKind::AudioCpp)),
    });
    Json(json!({
        "catalog": catalog,
        "installed": installed,
        "download_root": download_root,
        "download_roots": download_roots,
    }))
}

async fn handle_installed_engines(State(ctx): State<Arc<WebContext>>) -> Json<Value> {
    let cfg = ctx.app.config.read().clone();
    let list =
        tokio::task::spawn_blocking(move || crate::engines::list_uninstallable_engines(&cfg))
            .await
            .unwrap_or_default();
    let total_bytes: u64 = list.iter().map(|e| e.size_bytes).sum();
    let items: Vec<Value> = list
        .into_iter()
        .map(|e| {
            json!({
                "kind": e.kind,
                "display_name": e.display_name,
                "category": e.category,
                "category_key": e.category_key,
                "size_bytes": e.size_bytes,
                "size_gb": bytes_to_gb(e.size_bytes),
                "paths": e.paths.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
            })
        })
        .collect();
    Json(json!({
        "total_bytes": total_bytes,
        "total_gb": bytes_to_gb(total_bytes),
        "engines": items,
    }))
}

/// Explicitly saves only the in-memory console logs to disk when the user clicks Save.
async fn handle_save_logs(State(ctx): State<Arc<WebContext>>) -> Json<Value> {
    let logs = ctx.app.supervisor.recent_logs(500);
    match crate::logger::save_console_logs(&logs) {
        Ok(path) => {
            let p_str = path.display().to_string();
            ctx.ui.write().status_banner = format!("Saved console logs → {p_str}");
            Json(json!({
                "ok": true,
                "saved_path": p_str,
            }))
        }
        Err(e) => Json(json!({
            "ok": false,
            "error": e.to_string(),
        })),
    }
}

async fn handle_clear_logs(State(ctx): State<Arc<WebContext>>) -> Json<Value> {
    ctx.app.supervisor.clear_logs();
    ctx.ui.write().status_banner = "Cleared console logs.".into();
    Json(build_state_json(&ctx))
}

/// Called by console `cobalt-server` when taking over the session in TUI mode.
/// Saves the exact session snapshot, detaches any running engine without killing it,
/// and shuts down the HTTPS web server cleanly.
async fn handle_handoff(State(ctx): State<Arc<WebContext>>) -> Json<Value> {
    let detached = ctx.app.supervisor.detach_all_for_handoff().await;
    let snap = ctx.build_snapshot(Some(detached));
    let _unused = save_session_snapshot(&snap);
    remove_webapp_pid();
    let handle = ctx.handle.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(80)).await;
        handle.shutdown();
    });
    Json(json!({ "ok": true, "mode": "handoff" }))
}

/// Called by `cobalt-server --stop` or the `WebApp` Quit button.
/// Stops the inference engine, clears runtime state, and exits the daemon.
async fn handle_shutdown(State(ctx): State<Arc<WebContext>>) -> Json<Value> {
    ctx.app.supervisor.stop().await;
    clear_session_snapshot();
    remove_webapp_pid();
    let handle = ctx.handle.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(80)).await;
        handle.shutdown();
    });
    Json(json!({ "ok": true, "mode": "shutdown" }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_wav(seconds: f64, sr: u32, ch: u16) -> Vec<u8> {
        let br = sr * u32::from(ch) * 2;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "test helper builds small synthetic WAV buffers with positive duration"
        )]
        let data_len = (f64::from(br) * seconds) as u32;
        let mut v = Vec::new();
        v.extend_from_slice(b"RIFF");
        v.extend_from_slice(&(36 + data_len).to_le_bytes());
        v.extend_from_slice(b"WAVEfmt ");
        v.extend_from_slice(&16u32.to_le_bytes());
        v.extend_from_slice(&1u16.to_le_bytes());
        v.extend_from_slice(&ch.to_le_bytes());
        v.extend_from_slice(&sr.to_le_bytes());
        v.extend_from_slice(&br.to_le_bytes());
        v.extend_from_slice(&(ch * 2).to_le_bytes());
        v.extend_from_slice(&16u16.to_le_bytes());
        v.extend_from_slice(b"LIST");
        v.extend_from_slice(&4u32.to_le_bytes());
        v.extend_from_slice(b"INFO");
        v.extend_from_slice(b"data");
        v.extend_from_slice(&data_len.to_le_bytes());
        v.resize(v.len() + data_len as usize, 0);
        v
    }

    #[test]
    fn wav_info_parses_duration_and_rejects_non_wav() {
        let (d, sr, ch) = wav_info(&make_wav(7.5, 24_000, 1)).unwrap();
        assert!((d - 7.5).abs() < 0.01);
        assert_eq!((sr, ch), (24_000, 1));
        let (d2, _, ch2) = wav_info(&make_wav(2.0, 44_100, 2)).unwrap();
        assert!((d2 - 2.0).abs() < 0.01 && ch2 == 2);
        assert!(wav_info(b"ID3\x03not a wav file at all").is_err());
    }

    #[test]
    fn voice_slug_is_filesystem_safe() {
        assert_eq!(voice_slug("Grandpa Joe"), "grandpa_joe");
        assert_eq!(voice_slug("  My-Voice #2!! "), "my_voice_2");
        assert_eq!(voice_slug("../../etc/passwd"), "etcpasswd");
        assert_eq!(voice_slug("日本語"), "");
    }

    #[test]
    fn extract_best_speech_window_picks_speech_and_keeps_short_clips() {
        // Short clip (7.5s) is returned untouched.
        let short = make_wav(7.5, 16_000, 1);
        let (out_s, trimmed_s, start_s, dur_s) = extract_best_speech_window_wav(&short).unwrap();
        assert!(!trimmed_s);
        assert!((start_s - 0.0).abs() < 0.01);
        assert!((dur_s - 7.5).abs() < 0.01);
        assert_eq!(out_s.len(), short.len());

        // Long clip (26s): silence 0..10s, steady speech-like tone 10..21s, silence 21..26s.
        let sr = 16_000u32;
        let total_samples = (sr * 26) as usize;
        let mut pcm = vec![0i16; total_samples];
        let start = sr as usize * 10;
        let end = sr as usize * 21;
        for (offset, sample) in pcm[start..end].iter_mut().enumerate() {
            let idx = u32::try_from(start + offset).unwrap();
            let t = f64::from(idx) / f64::from(sr);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "synthetic 220 Hz sine wave amplitude 12_000 fits strictly within i16"
            )]
            let val = ((t * 220.0 * std::f64::consts::TAU).sin() * 12_000.0) as i16;
            *sample = val;
        }
        let data_len = u32::try_from(pcm.len() * 2).unwrap();
        let mut wav = Vec::with_capacity(44 + data_len as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&sr.to_le_bytes());
        wav.extend_from_slice(&(sr * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        for s in pcm {
            wav.extend_from_slice(&s.to_le_bytes());
        }

        let (out_l, trimmed_l, start_l, dur_l) = extract_best_speech_window_wav(&wav).unwrap();
        assert!(trimmed_l);
        assert!((dur_l - 10.0).abs() < 0.05, "dur_l={dur_l}");
        assert!(
            (9.5..=11.5).contains(&start_l),
            "expected start near 10s, got {start_l}"
        );
        let (parsed_dur, parsed_sr, parsed_ch) = wav_info(&out_l).unwrap();
        assert!((parsed_dur - 10.0).abs() < 0.05);
        assert_eq!((parsed_sr, parsed_ch), (sr, 1));
    }
}
