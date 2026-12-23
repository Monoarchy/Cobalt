#!/usr/bin/env python3
"""Cobalt WebChat real-time voice call server powered by Pipecat.

Pipeline:
  Browser WS (16kHz PCM16, compressed mic)
    -> Silero VAD -> Whisper.cpp STT (RAM/CPU)
    -> Word-gated turn start (no cough/noise barge-in)
    -> Isolated LLM Context + Live Tools (web_search, web_fetch, get_datetime)
    -> Cobalt LLM (:8080)
    -> Block-chunked audio.cpp PocketTTS (warm RAM server :18086, 1-block prefetch)
    -> Token-efficient [cut off; unsaid: ...] continuation tracking
    -> Browser WS (PCM16 + control JSON)

Listens on 127.0.0.1:18085 (proxied by cobalt-server at /api/call/ws).
"""
from __future__ import annotations

import array
import asyncio
import io
import json
import os
import re
import subprocess
import time
import uuid
import wave
from pathlib import Path
from typing import Any, AsyncGenerator

import aiohttp
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from loguru import logger

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    LLMThoughtEndFrame,
    LLMThoughtStartFrame,
    LLMThoughtTextFrame,
    OutputAudioRawFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.services.tts_service import TTSService
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)
from pipecat.turns.user_start import MinWordsUserTurnStartStrategy
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

HOST = os.environ.get("PIPECAT_HOST", "127.0.0.1")
PORT = int(os.environ.get("PIPECAT_PORT", "18085"))
DEFAULT_LLM_BASE = os.environ.get("COBALT_LLM_BASE", "http://127.0.0.1:8080")
DEFAULT_BACKEND_PROPS_URL = os.environ.get(
    "COBALT_BACKEND_PROPS_URL", "http://127.0.0.1:18080/props"
)
COMPACT_THRESHOLD = float(os.environ.get("COBALT_CALL_COMPACT_THRESHOLD", "0.72"))
DEFAULT_CTX_WINDOW = 32768
DEFAULT_WHISPER_URL = os.environ.get(
    "COBALT_WHISPER_URL", "http://127.0.0.1:18181/inference"
)
AUDIOCPP_SERVER_BIN = os.environ.get(
    "COBALT_AUDIOCPP_SERVER", str(Path.home() / ".local/bin/audiocpp_server")
)
AUDIOCPP_CLI_BIN = os.environ.get(
    "COBALT_AUDIOCPP_CLI", str(Path.home() / ".local/bin/audiocpp_cli")
)
AUDIOCPP_SERVER_PORT = int(os.environ.get("COBALT_AUDIOCPP_PORT", "18086"))
AUDIOCPP_SERVER_BASE = f"http://127.0.0.1:{AUDIOCPP_SERVER_PORT}"
AUDIOCPP_MODELS_DIR = Path.home() / "cobalt-server/models/audiocpp"
AUDIOCPP_VOICES_DIR = Path.home() / "cobalt-server/voices"
POCKET_BUILTIN_VOICES = {
    "alba",
    "azelma",
    "cosette",
    "eponine",
    "fantine",
    "javert",
    "jean",
    "marius",
}
DEFAULT_TTS_MODEL = "PocketTTS-English"
DEFAULT_TTS_VOICE = "alba"
DEFAULT_TTS_THREADS = str(os.environ.get("COBALT_TTS_THREADS", "8"))
DEFAULT_WEBCHAT_BASES = [
    os.environ.get("COBALT_WEBCHAT_URL", "https://127.0.0.1:8084"),
    "http://127.0.0.1:8084",
]

VOICE_SYSTEM_SUFFIX = (
    "\n\n[VOICE CALL MODE]\n"
    "You are on a live voice call with the user. Speak naturally, warmly, and concisely "
    "(usually 1-3 short sentences unless they ask for detail). Do NOT output markdown tables, "
    "code blocks, emojis, URLs, or bullet lists — write plain conversational sentences that "
    "sound great when read aloud.\n"
    "You HAVE live tool access in this call (`web_search`, `web_fetch`, `get_datetime`). "
    "Always call them whenever the user asks for current events, facts you are unsure of, "
    "weather, prices, URLs, or the current date/time. NEVER claim you lack internet access or tools.\n"
    "If your previous assistant message ends with `[cut off; unsaid: ...]`, the user spoke while "
    "you were talking and you stopped at that point. If the user just gives a quick acknowledgment "
    "(like 'oh okay', 'yeah', 'uh huh', 'go on', 'keep going'), briefly acknowledge and continue "
    "naturally from the unsaid part without repeating what you already said."
)

THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
INLINE_CODE_RE = re.compile(r"`([^`]+)`")
WS_RE = re.compile(r"\s+")
NON_SPEECH_RE = re.compile(r"(\[[^\]]*\]|\([^)]*\)|\*[^*]*\*)")
REAL_WORD_RE = re.compile(r"[a-zA-Z0-9]{2,}|\b[aAiI]\b")
WHISPER_HALLUCINATIONS = {
    "you",
    "thank you",
    "thanks for watching",
    "blank_audio",
    "music",
    "applause",
    "cough",
    "coughing",
    "sigh",
    "laughter",
    "silence",
}


def clean_text_for_tts(text: str) -> str:
    s = THINK_RE.sub("", text or "")
    s = CODE_BLOCK_RE.sub(" ", s)
    s = MD_LINK_RE.sub(r"\1", s)
    s = INLINE_CODE_RE.sub(r"\1", s)
    s = s.replace("**", "").replace("*", "").replace("#", "")
    return WS_RE.sub(" ", s).strip()


def clean_whisper_transcript(raw: str) -> str:
    """Strip Whisper non-speech tags like [coughing] / (music) and reject empty noise."""
    txt = NON_SPEECH_RE.sub(" ", raw or "")
    txt = WS_RE.sub(" ", txt).strip()
    low = txt.lower().strip(" .!?,;:\"'")
    if not low or low in WHISPER_HALLUCINATIONS:
        return ""
    if not REAL_WORD_RE.search(txt):
        return ""
    return txt


def split_into_tts_blocks(
    text: str, first_max: int = 68, block_max: int = 135
) -> list[str]:
    """Split text into fast spoken blocks so block 0 plays ASAP while later blocks prefetch."""
    cleaned = WS_RE.sub(" ", (text or "").strip())
    if not cleaned:
        return []
    blocks: list[str] = []
    remaining = cleaned
    while remaining:
        limit = first_max if not blocks else block_max
        if len(remaining) <= limit:
            blocks.append(remaining)
            break
        window = remaining[:limit]
        split_at = -1
        # Prefer strong sentence breaks first
        for m in re.finditer(r"[.!?;:]\s+", window):
            split_at = m.end()
        # Next prefer comma/dash clause breaks once reasonably filled
        if split_at < 24:
            for m in re.finditer(r"(?:,|—|--|-)\s+", window):
                if m.end() >= 30:
                    split_at = m.end()
        # Fallback to last word boundary
        if split_at < 20:
            sp = window.rfind(" ")
            split_at = sp + 1 if sp > 12 else limit
        piece = remaining[:split_at].strip()
        if piece:
            blocks.append(piece)
        remaining = remaining[split_at:].strip()
    return blocks


def pcm16_to_wav(
    pcm_bytes: bytes, sample_rate: int = 16000, channels: int = 1
) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def parse_wav_to_mono_pcm16(wav_bytes: bytes) -> tuple[bytes, int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Unsupported WAV sample width: {sw}")
    if ch == 1:
        return raw, sr
    samples = array.array("h")
    samples.frombytes(raw)
    mono = array.array("h")
    for i in range(0, len(samples), ch):
        chunk = samples[i : i + ch]
        mono.append(sum(chunk) // len(chunk))
    return mono.tobytes(), sr


def resolve_audiocpp_model(requested: str) -> tuple[str, str]:
    """Return `(family, gguf_path)` preferring PocketTTS-English in RAM."""
    want = (requested or "").strip().lower()
    candidates: list[Path] = []
    if AUDIOCPP_MODELS_DIR.is_dir():
        for p in sorted(AUDIOCPP_MODELS_DIR.rglob("*.gguf")):
            if "embeddings" in p.parts:
                continue
            candidates.append(p)

    def pick_match(term: str) -> Path | None:
        for p in candidates:
            if term in p.parent.name.lower() or term in p.name.lower():
                return p
        return None

    chosen: Path | None = None
    if want:
        chosen = pick_match(want)
    if chosen is None:
        chosen = pick_match("pocket") or (candidates[0] if candidates else None)
    if chosen is None:
        return ("", "")
    lo = f"{chosen.parent.name} {chosen.name}".lower()
    family = "pocket_tts" if "pocket" in lo else "qwen3_tts"
    return (family, str(chosen))


async def ensure_warm_audiocpp_server() -> bool:
    """Ensure warm in-RAM PocketTTS `audiocpp_server` is listening on :18086."""
    try:
        async with aiohttp.ClientSession() as s:
            async with s.get(
                f"{AUDIOCPP_SERVER_BASE}/health",
                timeout=aiohttp.ClientTimeout(total=1.0),
            ) as r:
                if r.status == 200:
                    return True
    except Exception:
        pass

    family, model_path = resolve_audiocpp_model(DEFAULT_TTS_MODEL)
    if not model_path or not Path(AUDIOCPP_SERVER_BIN).is_file():
        return False

    cmd = [
        AUDIOCPP_SERVER_BIN,
        "--host",
        "127.0.0.1",
        "--port",
        str(AUDIOCPP_SERVER_PORT),
        "--backend",
        "cpu",
        "--threads",
        DEFAULT_TTS_THREADS,
        "--no-ui",
        "--model",
        model_path,
        "--family",
        family,
        "--model-id",
        DEFAULT_TTS_MODEL,
        "--task",
        "tts",
        "--voice-dir",
        str(AUDIOCPP_VOICES_DIR),
        "--voice-id",
        DEFAULT_TTS_VOICE,
    ]
    try:
        with open("/tmp/audiocpp-call.log", "ab") as log_f:
            subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_f,
                stderr=log_f,
                start_new_session=True,
            )
    except Exception as exc:
        logger.warning(f"Failed to launch warm audiocpp_server: {exc}")
        return False

    for _ in range(20):
        await asyncio.sleep(0.25)
        try:
            async with aiohttp.ClientSession() as s:
                async with s.get(
                    f"{AUDIOCPP_SERVER_BASE}/health",
                    timeout=aiohttp.ClientTimeout(total=0.8),
                ) as r:
                    if r.status == 200:
                        logger.info(
                            f"Warm in-RAM audiocpp_server ready on {AUDIOCPP_SERVER_BASE}"
                        )
                        return True
        except Exception:
            pass
    return False


async def resolve_active_model(session: aiohttp.ClientSession, api_key: str) -> str:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key.strip() else {}
    try:
        async with session.get(
            f"{DEFAULT_LLM_BASE}/api/v1/cobalt/status",
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=2.5),
        ) as resp:
            if resp.status == 200:
                data = await resp.json()
                m = (data.get("active_model") or "").strip()
                if m:
                    return m
    except Exception:
        pass
    try:
        async with session.get(
            f"{DEFAULT_LLM_BASE}/v1/models",
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=2.5),
        ) as resp:
            if resp.status == 200:
                data = await resp.json()
                items = data.get("data") or []
                if items and isinstance(items[0], dict):
                    return str(items[0].get("id") or "local-model")
    except Exception:
        pass
    return "local-model"


async def post_webchat_json(
    session: aiohttp.ClientSession,
    webchat_urls: list[str],
    path: str,
    payload: dict[str, Any],
    timeout_secs: float = 20.0,
) -> dict[str, Any]:
    last_err = "unreachable"
    for base in webchat_urls:
        url = f"{base.rstrip('/')}{path}"
        try:
            async with session.post(
                url,
                json=payload,
                ssl=False,
                timeout=aiohttp.ClientTimeout(total=timeout_secs),
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    if isinstance(data, dict):
                        return data
                    return {"ok": True, "result": data}
                last_err = f"HTTP {resp.status}: {(await resp.text())[:180]}"
        except Exception as exc:
            last_err = str(exc)
    return {"ok": False, "error": last_err}


async def resolve_context_window(session: aiohttp.ClientSession) -> int:
    try:
        async with session.get(
            DEFAULT_BACKEND_PROPS_URL,
            timeout=aiohttp.ClientTimeout(total=1.8),
        ) as resp:
            if resp.status == 200:
                data = await resp.json()
                n_ctx = int(
                    (data.get("default_generation_settings") or {}).get("n_ctx") or 0
                )
                if n_ctx >= 1024:
                    return n_ctx
    except Exception:
        pass
    return DEFAULT_CTX_WINDOW


def estimate_context_tokens(messages: list[Any]) -> int:
    total_chars = 0
    for m in messages:
        if isinstance(m, dict):
            content = m.get("content")
            if isinstance(content, str):
                total_chars += len(content)
            elif content is not None:
                total_chars += len(str(content))
            if m.get("tool_calls"):
                total_chars += len(json.dumps(m["tool_calls"]))
        else:
            total_chars += len(str(m))
    return int(total_chars / 3.5) + len(messages) * 12


async def compact_call_context(
    context: LLMContext,
    session: aiohttp.ClientSession,
    model: str,
    api_key: str,
    ws: WebSocket,
    n_ctx: int,
    compact_lock: asyncio.Lock,
) -> bool:
    """Summarize older turns when call context hits >= 72% of `n_ctx`."""
    if compact_lock.locked():
        return False
    async with compact_lock:
        msgs = list(context.get_messages())
        est = estimate_context_tokens(msgs)
        if n_ctx <= 0 or (est / n_ctx) < COMPACT_THRESHOLD or len(msgs) <= 6:
            return False

        await safe_send_json(
            ws,
            {
                "type": "state",
                "state": "compacting",
                "label": "Compacting Memory...",
            },
        )
        system_msg = msgs[0] if msgs and isinstance(msgs[0], dict) else {"role": "system", "content": VOICE_SYSTEM_SUFFIX}
        recent = msgs[-4:]
        older = msgs[1:-4]
        transcript_lines: list[str] = []
        for m in older:
            if not isinstance(m, dict):
                continue
            role = m.get("role", "note")
            content = str(m.get("content") or "").strip()
            if content:
                transcript_lines.append(f"{role.upper()}: {content[:800]}")
        convo_text = "\n".join(transcript_lines)
        if len(convo_text) > 12000:
            convo_text = convo_text[-12000:]

        summary = ""
        headers = {"Authorization": f"Bearer {api_key}"} if api_key.strip() else {}
        try:
            async with session.post(
                f"{DEFAULT_LLM_BASE}/v1/chat/completions",
                headers=headers,
                json={
                    "model": model,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "Summarize the key facts, user preferences, names, tool results, "
                                "and open topics from this voice call segment in 4-6 concise "
                                "plain sentences so the assistant can continue seamlessly."
                            ),
                        },
                        {"role": "user", "content": convo_text},
                    ],
                    "max_tokens": 450,
                    "temperature": 0.2,
                    "stream": False,
                },
                timeout=aiohttp.ClientTimeout(total=35),
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    choices = data.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        msg_obj = choices[0].get("message") or {}
                        summary = THINK_RE.sub(
                            "", str(msg_obj.get("content") or "")
                        ).strip()
        except Exception as exc:
            logger.warning(f"Call compaction summary failed: {exc}")

        if not summary:
            # Fallback: keep last 8 messages instead of failing the call
            summary = "Earlier conversation condensed automatically to stay within context limits."

        new_msgs: list[dict[str, Any]] = [
            system_msg,
            {
                "role": "system",
                "content": f"[Call memory summary so far]\n{summary}",
            },
            *recent,
        ]
        context.set_messages(new_msgs)
        new_est = estimate_context_tokens(new_msgs)
        new_pct = min(100, round((new_est / n_ctx) * 100, 1))
        logger.info(
            f"Compacted call context: {est} -> {new_est} est tokens ({new_pct}% of {n_ctx})"
        )
        await safe_send_json(
            ws,
            {
                "type": "context_usage",
                "tokens": new_est,
                "max_tokens": n_ctx,
                "percent": new_pct,
                "compacted": True,
            },
        )
        await safe_send_json(
            ws, {"type": "state", "state": "listening", "label": "Listening"}
        )
        return True


async def safe_send_json(ws: WebSocket, payload: dict[str, Any]) -> None:
    try:
        await ws.send_text(json.dumps(payload))
    except Exception:
        pass


WORD_TOK_RE = re.compile(r"[a-z0-9']+")
BARGE_IN_KEYWORDS = {
    "stop",
    "wait",
    "hold",
    "pause",
    "hey",
    "actually",
    "no",
    "quiet",
    "excuse",
}
ECHO_TAIL_SECS = 1.8


def tokenize_words(text: str) -> list[str]:
    return WORD_TOK_RE.findall((text or "").lower())


def is_self_echo(user_text: str, tracker: "TurnProgressTracker") -> bool:
    """Return True when Whisper's transcript looks like the AI hearing its own speaker."""
    if not tracker.is_echo_window_active():
        return False
    ref = tracker.echo_reference_text()
    if not ref:
        return False
    u_words = tokenize_words(user_text)
    if not u_words:
        return True
    ai_words = tokenize_words(ref)
    if not ai_words:
        return False
    ai_set = set(ai_words)
    if len(u_words) == 1:
        w = u_words[0]
        if w in BARGE_IN_KEYWORDS:
            return False
        return w in ai_set
    overlap = sum(1 for w in u_words if w in ai_set)
    ratio = overlap / len(u_words)
    if ratio >= 0.55:
        return True
    if ratio >= 0.40:
        ai_joined = " ".join(ai_words)
        for i in range(len(u_words) - 1):
            bg = f"{u_words[i]} {u_words[i + 1]}"
            if bg in ai_joined:
                return True
    return False


class TurnProgressTracker:
    """Tracks generated vs actually spoken words, cutoff markers, and active echo window."""

    def __init__(self) -> None:
        self.bot_speaking = False
        self.last_bot_spoke_at = 0.0
        self.recent_spoken_window = ""
        self.reset()

    def reset(self) -> None:
        self.generated_text = ""
        self.spoken_blocks: list[str] = []
        self.current_block = ""
        self.current_chunks_sent = 0
        self.current_chunks_total = 0

    def set_bot_speaking(self, speaking: bool) -> None:
        now = time.monotonic()
        if speaking:
            self.bot_speaking = True
            self.last_bot_spoke_at = now
        else:
            if self.bot_speaking:
                self.last_bot_spoke_at = now
            self.bot_speaking = False
            snap = self.echo_reference_text()
            if snap:
                self.recent_spoken_window = snap[-600:]

    def is_echo_window_active(self) -> bool:
        if self.bot_speaking:
            return True
        return (time.monotonic() - self.last_bot_spoke_at) <= ECHO_TAIL_SECS

    def echo_reference_text(self) -> str:
        parts = [self.recent_spoken_window]
        if self.spoken_blocks:
            parts.append(" ".join(self.spoken_blocks))
        if self.current_block:
            parts.append(self.current_block)
        if self.generated_text:
            parts.append(clean_text_for_tts(self.generated_text))
        return " ".join(p for p in parts if p).strip()

    def add_generated(self, text: str) -> None:
        if text:
            self.generated_text += text

    def begin_block(self, block: str, total_chunks: int) -> None:
        self.current_block = block
        self.current_chunks_sent = 0
        self.current_chunks_total = max(1, total_chunks)

    def note_chunk_sent(self) -> None:
        self.current_chunks_sent += 1

    def finish_block(self) -> None:
        if self.current_block:
            self.spoken_blocks.append(self.current_block)
        self.current_block = ""
        self.current_chunks_sent = 0
        self.current_chunks_total = 0

    def snapshot_cutoff(self) -> tuple[str, str]:
        """Return `(spoken_so_far, compact_unsaid_tail)`."""
        spoken_parts = list(self.spoken_blocks)
        if self.current_block and self.current_chunks_total > 0:
            words = self.current_block.split()
            if words:
                frac = min(1.0, self.current_chunks_sent / self.current_chunks_total)
                keep = max(1, int(round(len(words) * frac)))
                spoken_parts.append(" ".join(words[:keep]))
        spoken = WS_RE.sub(" ", " ".join(spoken_parts)).strip()

        full = clean_text_for_tts(self.generated_text)
        unsaid = ""
        if full and spoken:
            # Find where spoken ends inside full by prefix word count
            s_words = spoken.split()
            f_words = full.split()
            if len(f_words) > len(s_words):
                unsaid = " ".join(f_words[len(s_words) :]).strip()
        elif full and not spoken:
            unsaid = full

        if len(unsaid) > 280:
            unsaid = unsaid[:277].rstrip() + "..."
        return spoken, unsaid

    def format_cutoff_message(self) -> str:
        spoken, unsaid = self.snapshot_cutoff()
        if spoken and unsaid:
            return f"{spoken} [cut off; unsaid: {unsaid}]"
        if unsaid:
            return f"[cut off before speaking; unsaid: {unsaid}]"
        return spoken


class CobaltWebchatSerializer(FrameSerializer):
    """Binary PCM16 <-> Pipecat audio frames + JSON control events."""

    def __init__(self, sample_rate_in: int = 16000) -> None:
        self._sr_in = sample_rate_in
        self._last_sr_out: int | None = None

    async def serialize(self, frame: Frame) -> list[str | bytes]:
        if isinstance(frame, (TTSAudioRawFrame, OutputAudioRawFrame)):
            out: list[str | bytes] = []
            if frame.sample_rate != self._last_sr_out:
                self._last_sr_out = frame.sample_rate
                out.append(
                    json.dumps(
                        {"type": "audio_config", "sample_rate": frame.sample_rate}
                    )
                )
            out.append(frame.audio)
            return out
        if isinstance(frame, InterruptionFrame):
            return [json.dumps({"type": "clear_audio"})]
        return []

    async def deserialize(self, data: str | bytes) -> list[Frame]:
        if isinstance(data, (bytes, bytearray)):
            return [
                InputAudioRawFrame(
                    audio=bytes(data), sample_rate=self._sr_in, num_channels=1
                )
            ]
        if isinstance(data, str):
            try:
                obj = json.loads(data)
                if isinstance(obj, dict) and obj.get("type") == "interrupt":
                    return [InterruptionFrame()]
            except Exception:
                pass
        return []


class CobaltWhisperSTTService(SegmentedSTTService):
    """Adapts local Cobalt whisper.cpp HTTP `/inference` endpoint to Pipecat.

    Includes:
    - Non-speech tag stripping ([coughing], (music), *sigh*)
    - Self-echo filtering against recent AI speech
    - Fast ~0.5s mid-speech barge-in probe while the AI is speaking
    """

    def __init__(
        self,
        *,
        http_session: aiohttp.ClientSession,
        whisper_url: str,
        tracker: TurnProgressTracker,
        language: str = "en",
        sample_rate: int = 16000,
    ) -> None:
        super().__init__(sample_rate=sample_rate, trailing_silence_secs=0.35)
        self._http = http_session
        self._url = whisper_url.strip() or DEFAULT_WHISPER_URL
        self._language = (language or "en").strip()
        self._tracker = tracker
        self._in_vad_speech = False
        self._probe_buf = bytearray()
        self._probe_in_flight = False
        self._last_probe_at = 0.0

    async def _transcribe_pcm_or_wav(self, audio: bytes) -> tuple[str | None, str | None]:
        wav_bytes = (
            audio
            if audio[:4] == b"RIFF"
            else pcm16_to_wav(audio, sample_rate=self.sample_rate or 16000, channels=1)
        )
        form = aiohttp.FormData()
        form.add_field(
            "file", wav_bytes, filename="audio.wav", content_type="audio/wav"
        )
        form.add_field("response_format", "json")
        if self._language and self._language != "auto":
            form.add_field("language", self._language)

        try:
            async with self._http.post(
                self._url,
                data=form,
                timeout=aiohttp.ClientTimeout(total=15),
            ) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    logger.warning(f"Whisper HTTP {resp.status}: {body[:160]}")
                    return (None, None)
                ctype = resp.headers.get("Content-Type", "")
                if "json" in ctype:
                    data = await resp.json()
                    return (str(data.get("text") or ""), None)
                return (await resp.text(), None)
        except Exception as exc:
            logger.warning(f"Whisper STT error: {exc}")
            return (None, f"Whisper STT unreachable: {exc}")

    async def _run_barge_in_probe(self, pcm_snapshot: bytes) -> None:
        self._probe_in_flight = True
        try:
            raw_text, _err = await self._transcribe_pcm_or_wav(pcm_snapshot)
            if not raw_text or not self._tracker.bot_speaking:
                return
            cleaned = clean_whisper_transcript(raw_text)
            if not cleaned:
                return
            if is_self_echo(cleaned, self._tracker):
                logger.debug(f"Ignored speaker echo probe: {cleaned!r}")
                return
            logger.info(f"Fast barge-in detected: {cleaned!r}")
            self._probe_buf.clear()
            await self.push_frame(
                InterimTranscriptionFrame(
                    text=cleaned,
                    user_id="user",
                    timestamp=str(time.time()),
                )
            )
        finally:
            self._probe_in_flight = False

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, (VADUserStartedSpeakingFrame, UserStartedSpeakingFrame)):
            self._in_vad_speech = True
            self._probe_buf.clear()
        elif isinstance(frame, (VADUserStoppedSpeakingFrame, UserStoppedSpeakingFrame)):
            self._in_vad_speech = False
            self._probe_buf.clear()
        elif (
            isinstance(frame, InputAudioRawFrame)
            and self._tracker.bot_speaking
            and self._in_vad_speech
        ):
            self._probe_buf.extend(frame.audio)
            # Keep at most last ~1.5s of 16kHz PCM16 for fast mid-speech probing
            if len(self._probe_buf) > 48000:
                del self._probe_buf[:-48000]
            now = time.monotonic()
            if (
                len(self._probe_buf) >= 16000
                and not self._probe_in_flight
                and (now - self._last_probe_at) >= 0.55
            ):
                self._last_probe_at = now
                asyncio.create_task(self._run_barge_in_probe(bytes(self._probe_buf)))
        await super().process_frame(frame, direction)

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        if not audio or len(audio) < 4800:  # < 150ms of 16kHz PCM16
            yield None
            return
        raw_text, err = await self._transcribe_pcm_or_wav(audio)
        if err:
            yield ErrorFrame(error=err)
            return
        if not raw_text:
            yield None
            return

        cleaned = clean_whisper_transcript(raw_text)
        if not cleaned:
            yield None
            return

        if is_self_echo(cleaned, self._tracker):
            logger.debug(f"Filtered self-echo transcript: {cleaned!r}")
            yield None
            return

        yield TranscriptionFrame(
            text=cleaned,
            user_id="user",
            timestamp=str(time.time()),
            finalized=True,
        )


class CobaltAudioCppTTSService(TTSService):
    """Fast block-chunked audio.cpp PocketTTS in RAM with 1-block prefetch.

    Uses warm `audiocpp_server` on 127.0.0.1:18086 first; falls back to
    `audiocpp_cli --backend cpu` in `/dev/shm`.
    """

    def __init__(
        self,
        *,
        http_session: aiohttp.ClientSession,
        tts_model: str,
        tts_voice: str,
        tts_language: str,
        tracker: TurnProgressTracker,
    ) -> None:
        super().__init__(sample_rate=24000, push_text_frames=False)
        self._http = http_session
        self._model = (tts_model or "").strip() or DEFAULT_TTS_MODEL
        self._voice = (tts_voice or "").strip() or DEFAULT_TTS_VOICE
        self._language = tts_language or "en"
        self._tracker = tracker
        self._family, self._model_path = resolve_audiocpp_model(self._model)
        self._use_warm_server = self._family == "pocket_tts"
        logger.info(
            f"Call TTS ready (RAM/CPU): warm_server={self._use_warm_server} "
            f"family={self._family} model={self._model} voice={self._voice}"
        )

    async def _synth_via_warm_server(self, text: str) -> bytes | None:
        voice = (
            self._voice.lower()
            if self._voice.lower() in POCKET_BUILTIN_VOICES
            else DEFAULT_TTS_VOICE
        )
        payload = {
            "model": DEFAULT_TTS_MODEL,
            "input": text,
            "voice": voice,
            "response_format": "wav",
        }
        try:
            async with self._http.post(
                f"{AUDIOCPP_SERVER_BASE}/v1/audio/speech",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp:
                if resp.status == 200:
                    data = await resp.read()
                    if len(data) > 44:
                        return data
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug(f"Warm audiocpp_server unavailable, falling back to CLI: {exc}")
        return None

    async def _synth_via_cli_ram(self, text: str) -> bytes | None:
        if not self._model_path or not Path(AUDIOCPP_CLI_BIN).is_file():
            return None
        shm_dir = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path("/tmp")
        out_path = shm_dir / f"cobalt-call-tts-{uuid.uuid4().hex}.wav"
        cmd = [
            AUDIOCPP_CLI_BIN,
            "--task",
            "tts",
            "--family",
            self._family,
            "--model",
            self._model_path,
            "--backend",
            "cpu",
            "--threads",
            DEFAULT_TTS_THREADS,
            "--text",
            text,
            "--out",
            str(out_path),
        ]
        if self._family == "qwen3_tts":
            cmd.extend(["--language", self._language])

        voice = self._voice
        wav_ref = AUDIOCPP_VOICES_DIR / f"{voice}.wav"
        if wav_ref.is_file():
            cmd.extend(["--voice-ref", str(wav_ref)])
            txt_ref = AUDIOCPP_VOICES_DIR / f"{voice}.txt"
            if txt_ref.is_file():
                t = txt_ref.read_text(errors="ignore").strip()
                if t:
                    cmd.extend(["--reference-text", t])
        elif self._family == "pocket_tts":
            cmd.extend(
                [
                    "--voice-id",
                    voice.lower()
                    if voice.lower() in POCKET_BUILTIN_VOICES
                    else DEFAULT_TTS_VOICE,
                ]
            )
        elif voice:
            cmd.extend(["--voice-id", voice])

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await asyncio.wait_for(proc.communicate(), timeout=45.0)
            if proc.returncode != 0:
                err_txt = stderr.decode(errors="ignore").strip().splitlines()
                logger.warning(
                    f"audiocpp_cli CPU exit {proc.returncode}: "
                    f"{err_txt[-1] if err_txt else 'unknown'}"
                )
                return None
            if out_path.is_file():
                data = out_path.read_bytes()
                if len(data) > 44:
                    return data
            return None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(f"audiocpp_cli CPU error: {exc}")
            return None
        finally:
            try:
                if out_path.exists():
                    out_path.unlink()
            except Exception:
                pass

    async def _synthesize_block(self, block: str) -> tuple[bytes, int] | None:
        wav_bytes: bytes | None = None
        if self._use_warm_server:
            wav_bytes = await self._synth_via_warm_server(block)
        if not wav_bytes:
            wav_bytes = await self._synth_via_cli_ram(block)
        if not wav_bytes:
            return None
        try:
            return parse_wav_to_mono_pcm16(wav_bytes)
        except Exception as exc:
            logger.warning(f"WAV parse failed: {exc}")
            return None

    async def run_tts(
        self, text: str, context_id: str
    ) -> AsyncGenerator[Frame | None, None]:
        cleaned = clean_text_for_tts(text)
        if not cleaned:
            yield None
            return

        blocks = split_into_tts_blocks(cleaned)
        if not blocks:
            yield None
            return

        started = False
        next_task: asyncio.Task[tuple[bytes, int] | None] | None = asyncio.create_task(
            self._synthesize_block(blocks[0])
        )
        try:
            for idx, block in enumerate(blocks):
                result = await next_task if next_task else None
                next_task = None
                if idx + 1 < len(blocks):
                    next_task = asyncio.create_task(
                        self._synthesize_block(blocks[idx + 1])
                    )
                if not result:
                    if not started:
                        yield ErrorFrame(
                            error="audio.cpp PocketTTS (RAM/CPU) failed to synthesize audio"
                        )
                    continue

                pcm_bytes, sr = result
                chunk_bytes = max(1600, int(sr * 0.04) * 2)
                total_chunks = max(1, (len(pcm_bytes) + chunk_bytes - 1) // chunk_bytes)
                if not started:
                    started = True
                    yield TTSStartedFrame(context_id=context_id)

                self._tracker.begin_block(block, total_chunks)
                for off in range(0, len(pcm_bytes), chunk_bytes):
                    yield TTSAudioRawFrame(
                        audio=pcm_bytes[off : off + chunk_bytes],
                        sample_rate=sr,
                        num_channels=1,
                        context_id=context_id,
                    )
                    self._tracker.note_chunk_sent()
                    await asyncio.sleep(0)
                self._tracker.finish_block()
        finally:
            if next_task and not next_task.done():
                next_task.cancel()
                try:
                    await next_task
                except (asyncio.CancelledError, Exception):
                    pass

        if started:
            yield TTSStoppedFrame(context_id=context_id)


class CallEventBridge(FrameProcessor):
    """Forwards call state, reasoning/tool labels, word-gated barge-in, cutoff markers, and auto-compaction."""

    def __init__(
        self,
        ws: WebSocket,
        context: LLMContext,
        tracker: TurnProgressTracker,
        *,
        http_session: aiohttp.ClientSession,
        model: str,
        api_key: str,
        n_ctx: int,
    ) -> None:
        super().__init__()
        self._ws = ws
        self._context = context
        self._tracker = tracker
        self._http = http_session
        self._model = model
        self._api_key = api_key
        self._n_ctx = n_ctx
        self._in_thought = False
        self._compact_lock = asyncio.Lock()

    def _apply_cutoff_to_context(self, marker: str) -> None:
        if not marker:
            return
        msgs = self._context.get_messages()
        for i in range(len(msgs) - 1, -1, -1):
            m = msgs[i]
            if isinstance(m, dict) and m.get("role") == "assistant":
                m["content"] = marker
                return
        self._context.add_message({"role": "assistant", "content": marker})

    async def _report_and_maybe_compact(self) -> None:
        msgs = self._context.get_messages()
        est = estimate_context_tokens(msgs)
        pct = min(100, round((est / self._n_ctx) * 100, 1)) if self._n_ctx > 0 else 0.0
        await safe_send_json(
            self._ws,
            {
                "type": "context_usage",
                "tokens": est,
                "max_tokens": self._n_ctx,
                "percent": pct,
                "compacted": False,
            },
        )
        if self._n_ctx > 0 and (est / self._n_ctx) >= COMPACT_THRESHOLD and len(msgs) > 6:
            asyncio.create_task(
                compact_call_context(
                    self._context,
                    self._http,
                    self._model,
                    self._api_key,
                    self._ws,
                    self._n_ctx,
                    self._compact_lock,
                )
            )

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        # ONLY clear audio on confirmed word-gated InterruptionFrame (not raw VAD cough/noise)
        if isinstance(frame, InterruptionFrame):
            self._in_thought = False
            self._tracker.set_bot_speaking(False)
            marker = self._tracker.format_cutoff_message()
            spoken, _ = self._tracker.snapshot_cutoff()
            self._apply_cutoff_to_context(marker)
            await safe_send_json(self._ws, {"type": "clear_audio"})
            await safe_send_json(
                self._ws, {"type": "state", "state": "listening", "label": "Listening"}
            )
            if spoken:
                await safe_send_json(
                    self._ws,
                    {
                        "type": "transcript",
                        "role": "assistant",
                        "text": spoken,
                        "spoken": spoken,
                        "final": True,
                        "interrupted": True,
                    },
                )
            self._tracker.reset()

        elif isinstance(frame, UserStoppedSpeakingFrame):
            pass

        elif isinstance(frame, TranscriptionFrame):
            txt = (frame.text or "").strip()
            if txt:
                await safe_send_json(
                    self._ws, {"type": "transcript", "role": "user", "text": txt}
                )
                await safe_send_json(
                    self._ws,
                    {"type": "state", "state": "thinking", "label": "Thinking..."},
                )

        elif isinstance(frame, LLMFullResponseStartFrame):
            self._in_thought = False
            self._tracker.reset()
            await safe_send_json(
                self._ws,
                {"type": "state", "state": "thinking", "label": "Thinking..."},
            )

        elif isinstance(frame, (LLMThoughtStartFrame, LLMThoughtTextFrame)):
            if not self._in_thought:
                self._in_thought = True
                await safe_send_json(
                    self._ws,
                    {
                        "type": "state",
                        "state": "considering",
                        "label": "Considering how to word this...",
                    },
                )

        elif isinstance(frame, LLMThoughtEndFrame):
            self._in_thought = False

        elif isinstance(frame, (LLMTextFrame, TTSTextFrame)):
            if frame.text:
                if "<think>" in frame.text.lower() and not self._in_thought:
                    self._in_thought = True
                    await safe_send_json(
                        self._ws,
                        {
                            "type": "state",
                            "state": "considering",
                            "label": "Considering how to word this...",
                        },
                    )
                if "</think>" in frame.text.lower():
                    self._in_thought = False
                self._tracker.add_generated(frame.text)

        elif isinstance(frame, (BotStartedSpeakingFrame, TTSStartedFrame)):
            self._in_thought = False
            self._tracker.set_bot_speaking(True)
            await safe_send_json(
                self._ws, {"type": "state", "state": "speaking", "label": "Speaking"}
            )

        elif isinstance(frame, LLMFullResponseEndFrame):
            self._in_thought = False
            full = clean_text_for_tts(self._tracker.generated_text)
            if full:
                await safe_send_json(
                    self._ws,
                    {
                        "type": "transcript",
                        "role": "assistant",
                        "text": full,
                        "spoken": full,
                        "final": True,
                        "interrupted": False,
                    },
                )
            await self._report_and_maybe_compact()

        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._tracker.set_bot_speaking(False)
            await safe_send_json(
                self._ws, {"type": "state", "state": "listening", "label": "Listening"}
            )

        await self.push_frame(frame, direction)


def build_voice_tools() -> ToolsSchema:
    return ToolsSchema(
        standard_tools=[
            FunctionSchema(
                name="web_search",
                description=(
                    "Search the live internet for up-to-date information, news, weather, "
                    "prices, documentation, or facts. Returns titles, URLs, and snippets."
                ),
                properties={
                    "query": {
                        "type": "string",
                        "description": "Search query string",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Max results (1-8, default 4)",
                    },
                },
                required=["query"],
            ),
            FunctionSchema(
                name="web_fetch",
                description="Fetch and extract plain text from a public HTTP/HTTPS web page URL.",
                properties={
                    "url": {
                        "type": "string",
                        "description": "Public http:// or https:// URL to fetch",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "Max characters to return (500-8000, default 3500)",
                    },
                },
                required=["url"],
            ),
            FunctionSchema(
                name="get_datetime",
                description="Get the exact current date, time, day of week, timezone, and Unix timestamp.",
                properties={
                    "timezone": {
                        "type": "string",
                        "description": "Optional IANA timezone (e.g. 'America/New_York', 'UTC').",
                    }
                },
                required=[],
            ),
        ]
    )


def register_voice_tool_handlers(
    llm: OpenAILLMService,
    ws: WebSocket,
    http_session: aiohttp.ClientSession,
    webchat_urls: list[str],
) -> None:
    async def handle_web_search(params: FunctionCallParams) -> None:
        query = str(params.arguments.get("query") or "").strip()
        max_results = int(params.arguments.get("max_results") or 4)
        max_results = max(1, min(8, max_results))
        await safe_send_json(
            ws,
            {
                "type": "state",
                "state": "searching",
                "label": "Searching the Internet...",
            },
        )
        await safe_send_json(
            ws,
            {"type": "tool", "name": "web_search", "status": "running", "query": query},
        )
        res = await post_webchat_json(
            http_session,
            webchat_urls,
            "/api/web/search",
            {"query": query, "max_results": max_results},
            timeout_secs=25.0,
        )
        await safe_send_json(ws, {"type": "tool", "name": "web_search", "status": "done"})
        await safe_send_json(
            ws, {"type": "state", "state": "thinking", "label": "Thinking..."}
        )
        await params.result_callback(res)

    async def handle_web_fetch(params: FunctionCallParams) -> None:
        url = str(params.arguments.get("url") or "").strip()
        max_chars = int(params.arguments.get("max_chars") or 3500)
        max_chars = max(500, min(8000, max_chars))
        await safe_send_json(
            ws,
            {
                "type": "state",
                "state": "reading_web",
                "label": "Reading the Web...",
            },
        )
        await safe_send_json(
            ws, {"type": "tool", "name": "web_fetch", "status": "running", "query": url}
        )
        res = await post_webchat_json(
            http_session,
            webchat_urls,
            "/api/web/fetch",
            {"url": url, "max_chars": max_chars},
            timeout_secs=25.0,
        )
        await safe_send_json(ws, {"type": "tool", "name": "web_fetch", "status": "done"})
        await safe_send_json(
            ws, {"type": "state", "state": "thinking", "label": "Thinking..."}
        )
        await params.result_callback(res)

    async def handle_get_datetime(params: FunctionCallParams) -> None:
        tz = str(params.arguments.get("timezone") or "").strip() or None
        await safe_send_json(
            ws,
            {
                "type": "state",
                "state": "checking_time",
                "label": "Checking the Time...",
            },
        )
        await safe_send_json(
            ws, {"type": "tool", "name": "get_datetime", "status": "running"}
        )
        res = await post_webchat_json(
            http_session,
            webchat_urls,
            "/api/web/datetime",
            {"timezone": tz},
            timeout_secs=10.0,
        )
        await safe_send_json(ws, {"type": "tool", "name": "get_datetime", "status": "done"})
        await safe_send_json(
            ws, {"type": "state", "state": "thinking", "label": "Thinking..."}
        )
        await params.result_callback(res)

    llm.register_function("web_search", handle_web_search)
    llm.register_function("web_fetch", handle_web_fetch)
    llm.register_function("get_datetime", handle_get_datetime)


app = FastAPI(title="Cobalt Pipecat Call Server")


@app.on_event("startup")
async def on_startup() -> None:
    asyncio.create_task(ensure_warm_audiocpp_server())


@app.get("/health")
async def health() -> dict[str, Any]:
    warm_ok = False
    try:
        async with aiohttp.ClientSession() as s:
            async with s.get(
                f"{AUDIOCPP_SERVER_BASE}/health",
                timeout=aiohttp.ClientTimeout(total=0.7),
            ) as r:
                warm_ok = r.status == 200
    except Exception:
        pass
    return {"ok": True, "framework": "pipecat", "pocket_tts_warm": warm_ok}


@app.websocket("/ws")
async def call_ws(ws: WebSocket) -> None:
    await ws.accept()
    try:
        raw_init = await asyncio.wait_for(ws.receive_text(), timeout=15.0)
        init_cfg = json.loads(raw_init)
        if not isinstance(init_cfg, dict) or init_cfg.get("type") != "init":
            await safe_send_json(ws, {"type": "error", "error": "Expected init message"})
            await ws.close()
            return
    except Exception as exc:
        logger.warning(f"Call init failed: {exc}")
        try:
            await ws.close()
        except Exception:
            pass
        return

    api_key = str(init_cfg.get("api_key") or "").strip() or "cobalt"
    session_id = str(init_cfg.get("session_id") or "").strip()
    whisper_url = str(init_cfg.get("whisper_url") or "").strip() or DEFAULT_WHISPER_URL
    tts_model = str(init_cfg.get("tts_model") or "").strip() or DEFAULT_TTS_MODEL
    tts_voice = str(init_cfg.get("tts_voice") or "").strip() or DEFAULT_TTS_VOICE
    tts_language = str(init_cfg.get("tts_language") or "en").strip()
    enable_web_tools = bool(init_cfg.get("enable_web_tools", True))
    system_prompt = str(
        init_cfg.get("system_prompt") or "You are a helpful, concise AI assistant."
    ).strip()

    async with aiohttp.ClientSession() as http_session:
        model = str(init_cfg.get("model") or "").strip()
        if not model:
            model = await resolve_active_model(http_session, api_key)

        webchat_urls = list(DEFAULT_WEBCHAT_BASES)
        custom_wc = str(init_cfg.get("webchat_url") or "").strip()
        if custom_wc:
            webchat_urls.insert(0, custom_wc)

        # Isolated call context (empty unless caller explicitly passes seed messages)
        seed_messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt + VOICE_SYSTEM_SUFFIX}
        ]
        for m in init_cfg.get("messages") or []:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            content = str(m.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                seed_messages.append({"role": role, "content": content})

        tools = build_voice_tools() if enable_web_tools else None
        context = (
            LLMContext(messages=seed_messages, tools=tools)
            if tools is not None
            else LLMContext(messages=seed_messages)
        )

        # Silero VAD + snappy word-gated interruption (with interim mid-speech probe)
        vad = SileroVADAnalyzer(
            params=VADParams(
                confidence=0.68, start_secs=0.15, stop_secs=0.40, min_volume=0.55
            )
        )
        turn_strategies = UserTurnStrategies(
            start=[
                MinWordsUserTurnStartStrategy(
                    min_words=1, use_interim=True, enable_interruptions=True
                )
            ],
            stop=[
                SpeechTimeoutUserTurnStopStrategy(
                    user_speech_timeout=0.45, wait_for_transcript=True
                )
            ],
        )
        aggregators = LLMContextAggregatorPair(
            context,
            user_params=LLMUserAggregatorParams(
                vad_analyzer=vad,
                user_turn_strategies=turn_strategies,
            ),
        )

        serializer = CobaltWebchatSerializer(sample_rate_in=16000)
        transport = FastAPIWebsocketTransport(
            websocket=ws,
            params=FastAPIWebsocketParams(
                audio_in_enabled=True,
                audio_in_sample_rate=16000,
                audio_in_channels=1,
                audio_out_enabled=True,
                audio_out_sample_rate=24000,
                audio_out_channels=1,
                add_wav_header=False,
                serializer=serializer,
                session_timeout=3600,
            ),
        )

        tracker = TurnProgressTracker()
        stt = CobaltWhisperSTTService(
            http_session=http_session,
            whisper_url=whisper_url,
            tracker=tracker,
            language=tts_language,
            sample_rate=16000,
        )

        default_headers = {"X-Session-ID": session_id} if session_id else None
        llm = OpenAILLMService(
            api_key=api_key,
            base_url=f"{DEFAULT_LLM_BASE}/v1",
            model=model,
            default_headers=default_headers,
        )
        if enable_web_tools:
            register_voice_tool_handlers(llm, ws, http_session, webchat_urls)

        n_ctx = await resolve_context_window(http_session)
        bridge = CallEventBridge(
            ws=ws,
            context=context,
            tracker=tracker,
            http_session=http_session,
            model=model,
            api_key=api_key,
            n_ctx=n_ctx,
        )

        tts = CobaltAudioCppTTSService(
            http_session=http_session,
            tts_model=tts_model,
            tts_voice=tts_voice,
            tts_language=tts_language,
            tracker=tracker,
        )

        pipeline = Pipeline(
            [
                transport.input(),
                stt,
                aggregators.user(),
                llm,
                tts,
                bridge,
                transport.output(),
                aggregators.assistant(),
            ]
        )

        task = PipelineTask(
            pipeline,
            params=PipelineParams(
                audio_in_sample_rate=16000,
                audio_out_sample_rate=24000,
                enable_metrics=False,
                enable_usage_metrics=False,
            ),
        )

        @transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(_transport: Any, _client: Any) -> None:
            await task.cancel()

        init_est = estimate_context_tokens(seed_messages)
        init_pct = min(100, round((init_est / n_ctx) * 100, 1)) if n_ctx > 0 else 0.0
        await safe_send_json(
            ws,
            {
                "type": "ready",
                "model": model,
                "framework": "pipecat",
                "tools": enable_web_tools,
                "max_tokens": n_ctx,
                "compact_threshold": COMPACT_THRESHOLD,
            },
        )
        await safe_send_json(
            ws,
            {
                "type": "context_usage",
                "tokens": init_est,
                "max_tokens": n_ctx,
                "percent": init_pct,
                "compacted": False,
            },
        )
        await safe_send_json(
            ws, {"type": "state", "state": "listening", "label": "Listening"}
        )

        runner = PipelineRunner(handle_sigint=False)
        try:
            await runner.run(task)
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.warning(f"Pipecat pipeline ended with error: {exc}")
            await safe_send_json(ws, {"type": "error", "error": str(exc)})


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
