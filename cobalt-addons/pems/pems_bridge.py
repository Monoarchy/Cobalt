#!/usr/bin/env python3
"""Always-on PEMS v1 (Pinecone Embodied Mind Schema) bridge addon for Cobalt.

Bridges fast local System-1 policies in Pinecone Engine (newline-delimited JSON TCP)
with a shared System-2 LLM served by Cobalt (/v1/chat/completions), exposing an HTTP
management & memory API on port 8087 by default.

Pure Python 3 standard library only (zero third-party dependencies).
"""

import argparse
import collections
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

ADDON_DIR = Path(__file__).resolve().parent
PEMS_SCHEMA_VERSION = "pems_v1"

PEMS_INTENTS = (
    "noop",
    "wait",
    "move_to",
    "follow",
    "flee",
    "take_cover",
    "patrol",
    "engage",
    "defend",
    "interact",
    "use_item",
    "pickup",
    "drop",
    "inspect",
    "craft",
    "speak",
    "emote",
    "control_macro",
)
INTENT_TO_ID = {name: idx for idx, name in enumerate(PEMS_INTENTS)}
ID_TO_INTENT = {idx: name for idx, name in enumerate(PEMS_INTENTS)}

PEMS_STANCES = ("passive", "cautious", "aggressive", "stealth")
STANCE_TO_ID = {name: idx for idx, name in enumerate(PEMS_STANCES)}

PEMS_CONTROLS = (
    "w", "a", "s", "d",
    "up", "down", "left", "right",
    "confirm", "ctrl", "shift", "sprint",
    "e", "r", "f", "tab",
    "left_click", "right_click", "wheel_up", "wheel_down",
)

PEMS_MEM_FILES = ("WORKING", "THREATS", "SOCIAL", "EPISODIC")
PEMS_ALL_FILES = ("SOUL",) + PEMS_MEM_FILES
PEMS_MEM_OPS = ("upsert", "remove", "append")
PEMS_FILE_LINE_LIMITS = {
    "SOUL": 40,
    "WORKING": 10,
    "THREATS": 12,
    "SOCIAL": 12,
    "EPISODIC": 25,
}

# Bit flags for ai.entity affordance bitmask
AFFORD_ENGAGE = 1 << 0
AFFORD_FLEE = 1 << 1
AFFORD_COVER = 1 << 2
AFFORD_INTERACT = 1 << 3
AFFORD_PICKUP = 1 << 4
AFFORD_SPEAK = 1 << 5
AFFORD_FOLLOW = 1 << 6
AFFORD_USE = 1 << 7

_AFFORD_LABELS = (
    (AFFORD_ENGAGE, "engage"),
    (AFFORD_FLEE, "flee"),
    (AFFORD_COVER, "cover"),
    (AFFORD_INTERACT, "interact"),
    (AFFORD_PICKUP, "pickup"),
    (AFFORD_SPEAK, "speak"),
    (AFFORD_FOLLOW, "follow"),
    (AFFORD_USE, "use"),
)

_COMPASS_8 = ("F", "FR", "R", "BR", "B", "BL", "L", "FL")
_SLUG_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_REQUIRED_OUTPUT_KEYS = (
    "why",
    "intent",
    "target",
    "threat",
    "stance",
    "params",
    "constraints",
    "controls",
    "ttl_s",
    "fallback",
    "speak",
    "mem_ops",
)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_MAX_BODY_BYTES = 1024 * 1024


def load_tier0_prompt(path=None):
    """Load the immutable Tier-0 PEMS v1 system prompt text."""
    target = Path(path) if path is not None else (ADDON_DIR / "system_prompt_tier0.txt")
    return target.read_text(encoding="utf-8").strip()


def load_output_json_schema(path=None):
    """Load the strict PEMS v1 output JSON Schema dict for Cobalt / llama.cpp."""
    target = Path(path) if path is not None else (ADDON_DIR / "pems_v1_output.schema.json")
    return json.loads(target.read_text(encoding="utf-8"))


def parse_host_port(addr):
    """Parse ``host:port`` or ``[ipv6]:port`` into ``(host, port)``."""
    text = str(addr or "").strip()
    if text.startswith("["):
        end = text.find("]")
        if end < 0 or end + 1 >= len(text) or text[end + 1] != ":":
            raise ValueError(f"invalid host:port address: {addr!r}")
        host = text[1:end]
        port_text = text[end + 2:]
    else:
        if ":" not in text:
            raise ValueError(f"invalid host:port address: {addr!r}")
        host, port_text = text.rsplit(":", 1)
    host = host.strip()
    port = int(port_text.strip())
    if port < 1 or port > 65535:
        raise ValueError(f"port out of range: {port}")
    if host == "0.0.0.0":
        host = "127.0.0.1"
    elif host == "::":
        host = "::1"
    return host, port


def quantize_polar(dist, bearing_deg=0.0, dz=0.0):
    """Format quantized egocentric polar coordinates like ``4.5m@FR+0m``."""
    d = max(0.0, float(dist))
    rounded_d = round(d * 2.0) / 2.0
    ang = float(bearing_deg) % 360.0
    sector_idx = int((ang + 22.5) // 45.0) % 8
    sector = _COMPASS_8[sector_idx]
    dz_val = float(dz)
    if abs(dz_val) >= 1.0:
        sign = "+" if dz_val >= 0.0 else ""
        return f"{rounded_d:.1f}m@{sector}{sign}{round(dz_val)}m"
    return f"{rounded_d:.1f}m@{sector}+0m"


def decode_afford_bits(bits):
    """Convert an entity affordance bitmask into a compact pipe-delimited string."""
    mask = int(bits)
    if mask <= 0:
        return "-"
    parts = [label for bit, label in _AFFORD_LABELS if mask & bit]
    return "|".join(parts) if parts else "-"


def validate_npc_id(npc_id):
    """Validate an NPC slug strictly to prevent path traversal."""
    slug = str(npc_id or "").strip()
    if not _SLUG_RE.match(slug):
        raise ValueError(f"invalid npc_id slug: {npc_id!r}")
    return slug


def normalize_mem_file(name):
    """Normalize a memory file identifier (e.g. ``soul.md`` -> ``SOUL``)."""
    key = str(name or "").strip().upper()
    if key.endswith(".MD"):
        key = key[:-3]
    if key not in PEMS_ALL_FILES:
        raise ValueError(f"unsupported NPC memory file: {name!r}")
    return key


def validate_pems_output(data, valid_entity_ids=None):
    """Validate and normalize a decoded PEMS v1 System-2 JSON object.

    Returns ``(ok: bool, errors: list[str], normalized: dict)``.
    """
    errors = []
    if not isinstance(data, dict):
        return False, ["output must be a JSON object"], {}

    extra = set(data.keys()) - set(_REQUIRED_OUTPUT_KEYS)
    if extra:
        errors.append(f"unexpected keys: {sorted(extra)}")
    missing = [k for k in _REQUIRED_OUTPUT_KEYS if k not in data]
    if missing:
        errors.append(f"missing keys: {missing}")

    why = str(data.get("why") or "")[:120]
    if not isinstance(data.get("why"), str):
        errors.append("why must be a string")

    intent = data.get("intent")
    if intent not in INTENT_TO_ID:
        errors.append(f"invalid intent: {intent!r}")
        intent = "wait"

    fallback = data.get("fallback")
    if fallback not in INTENT_TO_ID:
        errors.append(f"invalid fallback: {fallback!r}")
        fallback = "wait"

    target = data.get("target")
    if target is not None:
        if not isinstance(target, str) or len(target) > 64:
            errors.append("target must be string(<=64) or null")
            target = None
        elif valid_entity_ids is not None and target not in valid_entity_ids and target not in _COMPASS_8:
            errors.append(f"target {target!r} not in visible entities or compass sectors")

    threat = data.get("threat")
    if threat is not None:
        if not isinstance(threat, str) or len(threat) > 64:
            errors.append("threat must be string(<=64) or null")
            threat = None
        elif valid_entity_ids is not None and threat not in valid_entity_ids:
            errors.append(f"threat {threat!r} not in visible entities")

    stance = data.get("stance")
    if stance not in STANCE_TO_ID:
        errors.append(f"invalid stance: {stance!r}")
        stance = "cautious"

    raw_params = data.get("params")
    params = []
    if not isinstance(raw_params, list):
        errors.append("params must be an array")
    else:
        if len(raw_params) > 7:
            errors.append("params max length is 7")
        for item in raw_params[:7]:
            if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
                errors.append(f"invalid param value: {item!r}")
                continue
            params.append(float(item))

    raw_constraints = data.get("constraints")
    constraints = []
    if not isinstance(raw_constraints, list):
        errors.append("constraints must be an array")
    else:
        if len(raw_constraints) > 3:
            errors.append("constraints max length is 3")
        for item in raw_constraints[:3]:
            if not isinstance(item, str) or len(item) > 64:
                errors.append(f"invalid constraint: {item!r}")
                continue
            constraints.append(item)

    raw_controls = data.get("controls")
    controls = {}
    if not isinstance(raw_controls, dict):
        errors.append("controls must be an object")
    else:
        for key, val in raw_controls.items():
            if key not in PEMS_CONTROLS:
                errors.append(f"unknown control: {key!r}")
                continue
            if isinstance(val, bool) or val not in (0, 1):
                errors.append(f"control {key!r} must be 0 or 1")
                continue
            controls[key] = int(val)

    ttl_raw = data.get("ttl_s")
    ttl_s = 5.0
    if isinstance(ttl_raw, bool) or not isinstance(ttl_raw, (int, float)) or not math.isfinite(ttl_raw):
        errors.append("ttl_s must be a finite number")
    else:
        ttl_s = float(ttl_raw)
        if ttl_s < 0.5 or ttl_s > 30.0:
            errors.append("ttl_s must be within [0.5, 30.0]")
            ttl_s = max(0.5, min(30.0, ttl_s))

    speak = data.get("speak")
    if speak is not None:
        if not isinstance(speak, str) or len(speak) > 160:
            errors.append("speak must be string(<=160) or null")
            speak = None if not isinstance(speak, str) else speak[:160]

    raw_mem_ops = data.get("mem_ops")
    mem_ops = []
    if not isinstance(raw_mem_ops, list):
        errors.append("mem_ops must be an array")
    else:
        if len(raw_mem_ops) > 3:
            errors.append("mem_ops max length is 3")
        for idx, op in enumerate(raw_mem_ops[:3]):
            if not isinstance(op, dict):
                errors.append(f"mem_ops[{idx}] must be an object")
                continue
            f_name = op.get("f")
            op_kind = op.get("op")
            k = op.get("k")
            v = op.get("v")
            if f_name not in PEMS_MEM_FILES:
                errors.append(f"mem_ops[{idx}].f invalid: {f_name!r}")
                continue
            if op_kind not in PEMS_MEM_OPS:
                errors.append(f"mem_ops[{idx}].op invalid: {op_kind!r}")
                continue
            if not isinstance(k, str) or len(k) > 48:
                errors.append(f"mem_ops[{idx}].k must be string(<=48)")
                continue
            if not isinstance(v, str) or len(v) > 120:
                errors.append(f"mem_ops[{idx}].v must be string(<=120)")
                continue
            mem_ops.append({"f": f_name, "op": op_kind, "k": k, "v": v})

    normalized = {
        "why": why,
        "intent": intent,
        "target": target,
        "threat": threat,
        "stance": stance,
        "params": params,
        "constraints": constraints,
        "controls": controls,
        "ttl_s": ttl_s,
        "fallback": fallback,
        "speak": speak,
        "mem_ops": mem_ops,
    }
    return len(errors) == 0, errors, normalized


def decision_to_goal_params(decision):
    """Pack a validated PEMS v1 decision into Pinecone's ``(goal_id, params[0..7])`` contract."""
    goal_id = INTENT_TO_ID.get(decision.get("intent", "wait"), 1)
    p = list(decision.get("params") or [])[:3]
    while len(p) < 3:
        p.append(0.0)
    stance_id = float(STANCE_TO_ID.get(decision.get("stance", "cautious"), 1))
    ttl_s = float(decision.get("ttl_s", 5.0))
    fallback_id = float(INTENT_TO_ID.get(decision.get("fallback", "wait"), 1))
    urgency = 1.0 if decision.get("intent") in ("flee", "take_cover", "defend") else 0.5
    return goal_id, [p[0], p[1], p[2], stance_id, ttl_s, fallback_id, urgency]


class CausalWorldLedger:
    """Thread-safe cross-episode causal threat and affordance discovery ledger."""

    def __init__(self, path=None):
        self._lock = threading.RLock()
        self.path = Path(path) if path is not None else None
        self.threats = {}
        self.affordances = {}
        if self.path is not None and self.path.is_file():
            try:
                self.load(self.path)
            except (OSError, json.JSONDecodeError):
                pass

    def record_damage(self, src_class, amount, cue="", range_m=None, status="none"):
        """Update threat estimate and observed attack cues for ``src_class``."""
        cls = str(src_class or "unknown").strip()[:48] or "unknown"
        amt = max(0.0, float(amount))
        sample_threat = max(0.05, min(1.0, amt / 25.0))
        with self._lock:
            entry = self.threats.get(cls)
            if entry is None:
                entry = {
                    "threat": sample_threat,
                    "confidence": 0.35,
                    "samples": 1,
                    "attacks": [],
                    "counters": [],
                }
                self.threats[cls] = entry
            else:
                n = entry["samples"] + 1
                entry["samples"] = n
                entry["threat"] = max(0.0, min(1.0, entry["threat"] * 0.65 + sample_threat * 0.35))
                entry["confidence"] = min(0.99, 1.0 - 1.0 / (n + 1.0))

            cue_name = str(cue or "hit").strip()[:32] or "hit"
            atk = {"cue": cue_name, "hp_delta": -round(amt, 1), "status": str(status or "none")[:24]}
            if range_m is not None:
                atk["range_m"] = round(float(range_m), 1)
            if not any(a["cue"] == atk["cue"] for a in entry["attacks"]):
                entry["attacks"].append(atk)
                entry["attacks"] = entry["attacks"][-4:]
            else:
                for existing in entry["attacks"]:
                    if existing["cue"] == atk["cue"]:
                        existing["hp_delta"] = round(existing["hp_delta"] * 0.6 + atk["hp_delta"] * 0.4, 1)
                        if "range_m" in atk:
                            existing["range_m"] = atk["range_m"]

    def record_counter(self, src_class, note):
        """Attach a concise counterplay note to ``src_class``."""
        cls = str(src_class or "").strip()[:48]
        txt = str(note or "").strip()[:48]
        if not cls or not txt:
            return
        with self._lock:
            entry = self.threats.setdefault(
                cls, {"threat": 0.5, "confidence": 0.3, "samples": 1, "attacks": [], "counters": []}
            )
            if txt not in entry["counters"]:
                entry["counters"].append(txt)
                entry["counters"] = entry["counters"][-3:]

    def record_affordance(self, obj_class, action, effect, confidence=0.7):
        """Record a discovered object affordance."""
        cls = str(obj_class or "").strip()[:48]
        if not cls:
            return
        with self._lock:
            self.affordances[cls] = {
                "action": str(action)[:32],
                "effect": str(effect)[:48],
                "confidence": round(max(0.0, min(1.0, float(confidence))), 2),
            }

    def ingest_agent_threats(self, agent_frame):
        """Merge engine-reported ``threats`` and ``damages`` from a Pinecone ``obs`` agent entry."""
        with self._lock:
            for th in agent_frame.get("threats") or ():
                cls = str(th.get("cls") or "").strip()[:48]
                if not cls:
                    continue
                existing = self.threats.get(cls)
                engine_threat = max(0.0, min(1.0, float(th.get("threat", 0.5))))
                hits = max(1, int(th.get("hits", 1)))
                if existing is None:
                    self.threats[cls] = {
                        "threat": engine_threat,
                        "confidence": min(0.99, 1.0 - 1.0 / (hits + 1.0)),
                        "samples": hits,
                        "attacks": [],
                        "counters": [],
                    }
                else:
                    existing["threat"] = max(existing["threat"], engine_threat)
                    existing["samples"] = max(existing["samples"], hits)
                    existing["confidence"] = min(0.99, 1.0 - 1.0 / (existing["samples"] + 1.0))

            for dmg in agent_frame.get("damages") or ():
                tag = str(dmg.get("tag") or "unknown:hit")
                if ":" in tag:
                    src_cls, cue = tag.split(":", 1)
                else:
                    src_cls, cue = tag, "hit"
                self.record_damage(src_cls, dmg.get("amount", 0.0), cue=cue)

    def format_toon_rows(self, max_rows=5):
        """Render top threat entries as compact ``KNOWN_THREATS`` TOON lines."""
        with self._lock:
            if not self.threats:
                return []
            ordered = sorted(
                self.threats.items(),
                key=lambda kv: (kv[1]["threat"], kv[1]["confidence"]),
                reverse=True,
            )[:max_rows]
            lines = [f"KNOWN_THREATS[{len(ordered)}]{{cls,threat,conf,notes}}:"]
            for cls, info in ordered:
                notes = []
                for atk in info["attacks"][:2]:
                    rng = f",{atk['range_m']}m" if "range_m" in atk else ""
                    notes.append(f"{atk['cue']}({atk['hp_delta']}hp{rng})")
                notes.extend(info["counters"][:2])
                note_text = ";".join(notes) if notes else "observed"
                lines.append(f"{cls},{info['threat']:.2f},{info['confidence']:.2f},{note_text}")
            return lines

    def count(self):
        with self._lock:
            return len(self.threats)

    def to_dict(self):
        with self._lock:
            return json.loads(
                json.dumps(
                    {
                        "schema": PEMS_SCHEMA_VERSION,
                        "threats": self.threats,
                        "affordances": self.affordances,
                    }
                )
            )

    def save(self, path=None):
        target = Path(path) if path is not None else self.path
        if target is None:
            return
        data = self.to_dict()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(target)

    def load(self, path=None):
        target = Path(path) if path is not None else self.path
        if target is None or not target.is_file():
            return
        data = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            with self._lock:
                self.threats = dict(data.get("threats") or {})
                self.affordances = dict(data.get("affordances") or {})


class NpcMemoryStore:
    """Thread-safe per-NPC Markdown memory folder manager (``<root>/<npc_id>/*.md`` + ``archive/``)."""

    def __init__(self, root_dir):
        self._lock = threading.RLock()
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def npc_dir(self, npc_id):
        slug = validate_npc_id(npc_id)
        return self.root_dir / slug

    def exists(self, npc_id):
        return self.npc_dir(npc_id).is_dir()

    def ensure_npc(self, npc_id, soul_text=""):
        with self._lock:
            folder = self.npc_dir(npc_id)
            (folder / "archive").mkdir(parents=True, exist_ok=True)
            soul_path = folder / "SOUL.md"
            if not soul_path.exists():
                default_soul = soul_text.strip() or f"# {npc_id}\nRole: NPC\nVoice: concise, grounded.\n"
                soul_path.write_text(default_soul + "\n", encoding="utf-8")
            for fname in PEMS_MEM_FILES:
                fpath = folder / f"{fname}.md"
                if not fpath.exists():
                    fpath.write_text("", encoding="utf-8")
            return folder

    def list_npcs(self):
        with self._lock:
            if not self.root_dir.is_dir():
                return []
            return sorted(
                entry.name
                for entry in self.root_dir.iterdir()
                if entry.is_dir() and _SLUG_RE.match(entry.name)
            )

    def read_file(self, npc_id, name):
        key = normalize_mem_file(name)
        with self._lock:
            path = self.npc_dir(npc_id) / f"{key}.md"
            if not path.is_file():
                return ""
            return path.read_text(encoding="utf-8").strip()

    def write_file(self, npc_id, name, content):
        key = normalize_mem_file(name)
        with self._lock:
            folder = self.ensure_npc(npc_id)
            limit = PEMS_FILE_LINE_LIMITS[key]
            lines = [line.rstrip() for line in str(content or "").splitlines() if line.strip()]
            if key != "SOUL" and len(lines) > limit:
                overflow = lines[:-limit]
                lines = lines[-limit:]
                if key == "EPISODIC":
                    self._append_archive(npc_id, overflow)
            target = folder / f"{key}.md"
            tmp = target.with_suffix(".md.tmp")
            text = ("\n".join(lines) + "\n") if lines else ""
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(target)
            return text.strip()

    def apply_mem_ops(self, npc_id, mem_ops, tick=None):
        """Deterministically apply bounded inline ``mem_ops`` (0..3 ops)."""
        with self._lock:
            self.ensure_npc(npc_id)
            applied = 0
            for op in (mem_ops or ())[:3]:
                if not isinstance(op, dict):
                    continue
                f_name = str(op.get("f") or "").upper()
                op_kind = str(op.get("op") or "").lower()
                k = str(op.get("k") or "").strip()[:48]
                v = str(op.get("v") or "").strip()[:120]
                if f_name not in PEMS_MEM_FILES or op_kind not in PEMS_MEM_OPS:
                    continue
                current = self.read_file(npc_id, f_name)
                lines = [ln.strip() for ln in current.splitlines() if ln.strip()]
                prefix = f"- {k}:" if k else None

                if op_kind == "remove":
                    if prefix:
                        lines = [ln for ln in lines if not ln.startswith(prefix)]
                elif op_kind == "upsert":
                    if not k:
                        continue
                    new_line = f"- {k}: {v}"
                    replaced = False
                    for idx, ln in enumerate(lines):
                        if ln.startswith(prefix):
                            lines[idx] = new_line
                            replaced = True
                            break
                    if not replaced:
                        lines.append(new_line)
                elif op_kind == "append":
                    stamp = f"[t{int(tick)}] " if tick is not None else ""
                    body = f"{k}: {v}" if k and v else (v or k)
                    if body:
                        lines.append(f"- {stamp}{body}")

                limit = PEMS_FILE_LINE_LIMITS[f_name]
                if f_name == "EPISODIC" and len(lines) > limit:
                    overflow = lines[:-limit]
                    lines = lines[-limit:]
                    self._append_archive(npc_id, overflow)
                elif len(lines) > limit:
                    lines = lines[-limit:]

                target = self.npc_dir(npc_id) / f"{f_name}.md"
                tmp = target.with_suffix(".md.tmp")
                tmp.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
                tmp.replace(target)
                applied += 1
            return applied

    def _append_archive(self, npc_id, overflow_lines):
        if not overflow_lines:
            return
        archive_path = self.npc_dir(npc_id) / "archive" / "rollover.md"
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        with archive_path.open("a", encoding="utf-8") as fh:
            for line in overflow_lines:
                fh.write(line + "\n")

    def consolidate_episodic(self, npc_id, keep_recent=10):
        """Idle 'dreaming' pass: archive older EPISODIC lines keeping the most recent ones."""
        with self._lock:
            self.ensure_npc(npc_id)
            raw = self.read_file(npc_id, "EPISODIC")
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            keep = max(1, int(keep_recent))
            if len(lines) <= keep:
                return 0
            overflow = lines[:-keep]
            self._append_archive(npc_id, overflow)
            self.write_file(npc_id, "EPISODIC", "\n".join(lines[-keep:]))
            return len(overflow)

    def render_tier2_soul(self, npc_id):
        return self.read_file(npc_id, "SOUL")

    def render_hot_memory(self, npc_id, mode="combat"):
        """Selectively render Tier-3 memory blocks to minimize prompt tokens."""
        sections = []
        working = self.read_file(npc_id, "WORKING")
        if working:
            sections.append(f"WORKING:\n{working}")
        if mode == "social":
            social = self.read_file(npc_id, "SOCIAL")
            episodic = self.read_file(npc_id, "EPISODIC")
            if social:
                sections.append(f"SOCIAL:\n{social}")
            if episodic:
                sections.append(f"EPISODIC:\n{episodic}")
        else:
            threats = self.read_file(npc_id, "THREATS")
            if threats:
                sections.append(f"THREATS:\n{threats}")
        return "\n".join(sections)


def encode_toon_frame(
    agent_frame,
    *,
    tick=0,
    ledger=None,
    trigger="P2:TTL",
    reflex="none",
    events=(),
    ext_names=(),
    prev_entities=None,
):
    """Encode one Pinecone agent ``obs`` dict into compact PEMS v1 Hybrid KV + TOON text."""
    obs = list(agent_frame.get("obs") or [])

    def _ch(idx, default=0.0):
        return float(obs[idx]) if idx < len(obs) else default

    hp_norm = _ch(0, 1.0)
    stamina = _ch(2, 1.0)
    hunger = _ch(3, 0.0)
    novelty = _ch(55, 0.0)
    stuck_s = _ch(54, 0.0) * 5.0
    goal = agent_frame.get("goal") or {}
    goal_id = int(goal.get("id", -1))
    intent_name = ID_TO_INTENT.get(goal_id, "none")

    lines = [
        f"TICK {int(tick)} | TRIGGER {trigger} | REFLEX={reflex}",
        f"SELF hp={round(hp_norm * 100)}% stam={round(stamina * 100)}% hunger={round(hunger * 100)}% "
        f"intent={intent_name}(stuck:{stuck_s:.1f}s) s1_nov={novelty:.2f}",
    ]

    if ext_names:
        ext_pairs = []
        for offset, name in enumerate(ext_names[:8]):
            val = _ch(56 + offset, 0.0)
            ext_pairs.append(f"{name}={val:.2f}")
        lines.append("EXT " + " ".join(ext_pairs))

    if len(obs) >= 32:
        safe = []
        haz = []
        for idx, sector in enumerate(_COMPASS_8):
            danger = _ch(16 + idx, 0.0)
            cover = _ch(24 + idx, 0.0)
            if danger >= 0.35:
                haz.append(f"{sector}({danger:.1f})")
            elif cover >= 0.55:
                safe.append(f"{sector}(cov:{cover:.1f})")
        lines.append(
            f"SECTORS safe={','.join(safe) if safe else 'none'} hazard={','.join(haz) if haz else 'none'}"
        )

    raw_entities = list(agent_frame.get("entities") or [])
    if raw_entities:
        if prev_entities is not None:
            prev_map = {str(e.get("tag", "").split(":", 1)[0]): e for e in prev_entities}
            curr_map = {str(e.get("tag", "").split(":", 1)[0]): e for e in raw_entities}
            deltas = []
            for eid, ent in curr_map.items():
                parts = str(ent.get("tag") or eid).split(":")
                cls = parts[1] if len(parts) > 1 else "ent"
                state = parts[2] if len(parts) > 2 else "ok"
                rel = quantize_polar(ent.get("dist", 0.0), ent.get("bearing", 0.0), ent.get("dz", 0.0))
                threat = float(ent.get("threat", 0.0))
                aff = decode_afford_bits(ent.get("afford", 0))
                if eid not in prev_map:
                    deltas.append(f"+{eid},{cls},{rel},-,{state},{threat:.2f},{aff}")
                else:
                    old = prev_map[eid]
                    if (
                        abs(float(old.get("dist", 0.0)) - float(ent.get("dist", 0.0))) >= 0.5
                        or abs(float(old.get("threat", 0.0)) - threat) >= 0.1
                        or str(old.get("tag")) != str(ent.get("tag"))
                    ):
                        deltas.append(f"~{eid},{cls},{rel},-,{state},{threat:.2f},{aff}")
            for eid in prev_map:
                if eid not in curr_map:
                    deltas.append(f"-{eid}")
            if deltas:
                lines.append(f"ENTITIES_DELTA[{len(deltas)}]:")
                lines.extend(deltas)
        else:
            lines.append(f"ENTITIES[{len(raw_entities)}]{{id,cls,rel,hp,state,threat,afford}}:")
            for ent in raw_entities:
                parts = str(ent.get("tag") or f"e{ent.get('idx', 0)}").split(":")
                eid = parts[0] or f"e{ent.get('idx', 0)}"
                cls = parts[1] if len(parts) > 1 else "ent"
                state = parts[2] if len(parts) > 2 else "ok"
                rel = quantize_polar(ent.get("dist", 0.0), ent.get("bearing", 0.0), ent.get("dz", 0.0))
                threat = float(ent.get("threat", 0.0))
                aff = decode_afford_bits(ent.get("afford", 0))
                lines.append(f"{eid},{cls},{rel},-,{state},{threat:.2f},{aff}")

    if ledger is not None:
        lines.extend(ledger.format_toon_rows())

    ev_list = list(events or ())[-4:]
    for dmg in (agent_frame.get("damages") or ())[-2:]:
        ev_list.append({"text": f"dmg(-{float(dmg.get('amount', 0.0)):.0f}hp,{dmg.get('tag', 'hit')})"})
    if ev_list:
        lines.append(f"EVENTS[{len(ev_list)}]{{msg}}:")
        for ev in ev_list:
            txt = ev.get("text") if isinstance(ev, dict) else str(ev)
            lines.append(str(txt)[:160])

    return "\n".join(lines)


class InterruptScheduler:
    """Hysteresis-gated P0 / P1 / P2 escalation trigger evaluator with per-NPC cooldowns."""

    def __init__(self, p0_cooldown_s=0.6, p1_cooldown_s=2.0, default_ttl_s=8.0, novelty_threshold=0.70):
        self.p0_cooldown_s = float(p0_cooldown_s)
        self.p1_cooldown_s = float(p1_cooldown_s)
        self.default_ttl_s = float(default_ttl_s)
        self.novelty_threshold = float(novelty_threshold)
        self._lock = threading.Lock()
        self._last_wake = {}
        self._last_hp = {}
        self._ttl_deadline = {}

    def set_ttl(self, npc_key, ttl_s, now=None):
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            self._ttl_deadline[npc_key] = ts + max(0.5, float(ttl_s))

    def evaluate(self, npc_key, agent_frame, events=(), now=None):
        """Return ``(priority, reason)`` or ``None`` if System 2 should stay asleep."""
        ts = time.monotonic() if now is None else float(now)
        obs = list(agent_frame.get("obs") or [])
        hp_norm = float(obs[0]) if len(obs) > 0 else 1.0
        with self._lock:
            last = self._last_wake.get(npc_key, -1e9)
            elapsed = ts - last
            prev_hp = self._last_hp.get(npc_key, hp_norm)
            self._last_hp[npc_key] = hp_norm
            hp_drop = prev_hp - hp_norm

            damages = agent_frame.get("damages") or ()
            if (damages or hp_drop >= 0.15) and elapsed >= self.p0_cooldown_s:
                self._last_wake[npc_key] = ts
                if damages:
                    tag = damages[-1].get("tag", "damage")
                    amt = float(damages[-1].get("amount", 0.0))
                    return "P0", f"P0:DAMAGE(-{amt:.0f}hp,{tag})"
                return "P0", f"P0:HP_DROP(-{hp_drop * 100:.0f}%)"

            novelty = float(obs[55]) if len(obs) > 55 else 0.0
            stuck = float(obs[54]) if len(obs) > 54 else 0.0
            speech_pending = float(obs[53]) if len(obs) > 53 else 0.0
            if elapsed >= self.p1_cooldown_s:
                if speech_pending >= 0.5 or any(
                    "said" in str(e.get("text", "")).lower() or "speak" in str(e.get("text", "")).lower()
                    for e in (events or ())
                    if isinstance(e, dict)
                ):
                    self._last_wake[npc_key] = ts
                    return "P1", "P1:SPEECH"
                if stuck >= 0.8:
                    self._last_wake[npc_key] = ts
                    return "P1", "P1:STUCK"
                if novelty >= self.novelty_threshold:
                    self._last_wake[npc_key] = ts
                    return "P1", f"P1:NOVELTY({novelty:.2f})"

            deadline = self._ttl_deadline.get(npc_key, 0.0)
            if ts >= deadline and elapsed >= self.p1_cooldown_s:
                self._last_wake[npc_key] = ts
                self._ttl_deadline[npc_key] = ts + self.default_ttl_s
                return "P2", "P2:TTL"
            return None


class PemsTraceLogger:
    """Thread-safe append-only TraceLogger v2 writing PEMS v1 JSONL records."""

    def __init__(self, path):
        self._lock = threading.Lock()
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")

    def log(
        self,
        *,
        game,
        npc_id,
        episode,
        tick,
        trigger,
        messages,
        s1_snapshot=None,
        outcome_5s=None,
    ):
        record = {
            "schema": PEMS_SCHEMA_VERSION,
            "game": str(game),
            "npc_id": str(npc_id),
            "episode": int(episode),
            "tick": int(tick),
            "trigger": str(trigger),
            "messages": list(messages),
        }
        if s1_snapshot is not None:
            record["s1_snapshot"] = s1_snapshot
        if outcome_5s is not None:
            record["outcome_5s"] = outcome_5s
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            if self._fh is not None and not self._fh.closed:
                self._fh.write(line)
                self._fh.flush()

    def read_tail(self, limit=50, npc_id=None):
        """Return up to ``limit`` most recent trace records."""
        max_items = max(1, min(500, int(limit)))
        if not self.path.is_file():
            return []
        buf = collections.deque(maxlen=max_items)
        with self._lock:
            with self.path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    text = line.strip()
                    if not text:
                        continue
                    try:
                        rec = json.loads(text)
                    except json.JSONDecodeError:
                        continue
                    if npc_id and rec.get("npc_id") != npc_id:
                        continue
                    buf.append(rec)
        return list(buf)

    def close(self):
        with self._lock:
            if self._fh is not None and not self._fh.closed:
                self._fh.close()


class PemsCobaltOrchestrator:
    """Drives PEMS v1 NPCs via a Cobalt OpenAI-compatible ``/v1/chat/completions`` endpoint."""

    def __init__(
        self,
        base_url="http://127.0.0.1:8080/v1",
        model="",
        *,
        game_name="pinecone_game",
        game_lexicon="",
        ext_names=(),
        memory_store=None,
        ledger=None,
        trace_logger=None,
        scheduler=None,
        api_key="",
        timeout=30.0,
        enable_thinking=False,
    ):
        normalized = str(base_url).strip().rstrip("/")
        self.base_url = normalized if normalized.endswith("/v1") else f"{normalized}/v1"
        self.endpoint = f"{self.base_url}/chat/completions"
        self.root_url = self.base_url[:-3]
        self.model = str(model or "")
        self.game_name = str(game_name)
        self.game_lexicon = str(game_lexicon or "").strip()
        self.ext_names = tuple(ext_names or ())
        self.memory_store = memory_store
        self.ledger = ledger if ledger is not None else CausalWorldLedger()
        self.trace_logger = trace_logger
        self.scheduler = scheduler if scheduler is not None else InterruptScheduler()
        self.api_key = str(api_key or "")
        self.timeout = float(timeout)
        self.enable_thinking = bool(enable_thinking)
        self.tier0_prompt = load_tier0_prompt()
        self.output_schema = load_output_json_schema()
        self._prev_entities = {}

    def probe_slots(self):
        """Query Cobalt's ``/slots`` endpoint if available."""
        req = urllib.request.Request(f"{self.root_url}/slots", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=min(self.timeout, 3.0)) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (OSError, urllib.error.URLError, json.JSONDecodeError):
            return None

    def build_messages(
        self,
        npc_id,
        agent_frame,
        *,
        tick=0,
        trigger="P2:TTL",
        events=(),
        mode="combat",
        prev_entities=None,
    ):
        """Assemble the 5-tier KV-cache-friendly prompt ordered static -> dynamic."""
        tiers = []
        if self.game_lexicon:
            tiers.append(f"[GAME]\n{self.game_lexicon}")
        if self.memory_store is not None and npc_id:
            try:
                soul = self.memory_store.render_tier2_soul(npc_id)
                hot = self.memory_store.render_hot_memory(npc_id, mode=mode)
            except ValueError:
                soul, hot = "", ""
            if soul:
                tiers.append(f"[SOUL]\n{soul}")
            if hot:
                tiers.append(f"[MEMORY]\n{hot}")
        toon = encode_toon_frame(
            agent_frame,
            tick=tick,
            ledger=self.ledger,
            trigger=trigger,
            events=events,
            ext_names=self.ext_names,
            prev_entities=prev_entities,
        )
        tiers.append(toon)
        return [
            {"role": "system", "content": self.tier0_prompt},
            {"role": "user", "content": "\n\n".join(tiers)},
        ]

    @staticmethod
    def _parse_json_content(content):
        text = str(content or "").strip()
        if not text:
            return None
        fenced = _FENCED_JSON_RE.search(text)
        candidates = [fenced.group(1).strip(), text] if fenced else [text]
        for cand in candidates:
            try:
                obj = json.loads(cand)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
        return None

    def decide(
        self,
        agent_frame,
        *,
        tick=0,
        episode=0,
        trigger="P2:TTL",
        events=(),
        mode="combat",
        use_delta=False,
    ):
        """Call Cobalt, validate output, apply inline ``mem_ops``, and log trace."""
        npc_id = str(agent_frame.get("npc_id") or f"agent_{agent_frame.get('slot', 0)}")
        self.ledger.ingest_agent_threats(agent_frame)
        if self.ledger.path is not None:
            try:
                self.ledger.save()
            except OSError:
                pass

        prev_ents = self._prev_entities.get(npc_id) if (use_delta and not trigger.startswith("P0:")) else None
        messages = self.build_messages(
            npc_id,
            agent_frame,
            tick=tick,
            trigger=trigger,
            events=events,
            mode=mode,
            prev_entities=prev_ents,
        )
        if agent_frame.get("entities") is not None:
            self._prev_entities[npc_id] = list(agent_frame.get("entities") or [])

        body = {
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 280,
            "cache_prompt": True,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "pems_v1_decision",
                    "strict": True,
                    "schema": self.output_schema,
                },
            },
        }
        if self.model:
            body["model"] = self.model
        if not self.enable_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        choices = payload.get("choices") or []
        raw_content = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
        parsed = self._parse_json_content(raw_content)
        valid_ids = {
            str(e.get("tag", "").split(":", 1)[0])
            for e in (agent_frame.get("entities") or ())
            if e.get("tag")
        }
        ok, errors, normalized = validate_pems_output(parsed or {}, valid_entity_ids=valid_ids or None)

        mem_ops_applied = 0
        if self.memory_store is not None and normalized.get("mem_ops"):
            try:
                mem_ops_applied = self.memory_store.apply_mem_ops(npc_id, normalized["mem_ops"], tick=tick)
            except ValueError:
                pass

        self.scheduler.set_ttl(npc_id, normalized.get("ttl_s", 5.0))
        goal_id, params = decision_to_goal_params(normalized)

        if self.trace_logger is not None:
            full_messages = messages + [
                {"role": "assistant", "content": json.dumps(normalized, separators=(",", ":"))}
            ]
            self.trace_logger.log(
                game=self.game_name,
                npc_id=npc_id,
                episode=episode,
                tick=tick,
                trigger=trigger,
                messages=full_messages,
                s1_snapshot={"obs": list(agent_frame.get("obs") or [])},
                outcome_5s={"schema_valid": ok, "errors": errors},
            )

        return {
            "ok": ok,
            "errors": errors,
            "npc_id": npc_id,
            "tick": int(tick),
            "trigger": trigger,
            "mem_ops_applied": mem_ops_applied,
            "decision": normalized,
            "goal": {"slot": int(agent_frame.get("slot", 0)), "id": goal_id, "params": params},
            "controls": dict(normalized.get("controls") or {}),
        }

    def step_obs_frame(self, obs_frame, *, force=False):
        """Process one Pinecone ``obs`` frame and return ``(goals, controls, decisions)``."""
        tick = int(obs_frame.get("tick", 0))
        episode = int(obs_frame.get("episode", 0))
        all_events = obs_frame.get("events") or []
        goals = []
        controls = {}
        decisions = []

        for agent in obs_frame.get("agents") or ():
            profile = agent.get("profile")
            if profile not in (PEMS_SCHEMA_VERSION, "", None):
                continue
            slot = int(agent.get("slot", 0))
            npc_id = str(agent.get("npc_id") or f"agent_{slot}")
            slot_events = [e for e in all_events if e.get("slot") in (slot, None, -1)]
            trig = ("P2", "P2:FORCED") if force else self.scheduler.evaluate(npc_id, agent, events=slot_events)
            if trig is None:
                continue
            mode = "social" if trig[1] == "P1:SPEECH" else "combat"
            result = self.decide(
                agent,
                tick=tick,
                episode=episode,
                trigger=trig[1],
                events=slot_events,
                mode=mode,
                use_delta=False,
            )
            goals.append(result["goal"])
            controls.update(result["controls"])
            decisions.append(result)
        return goals, controls, decisions


class PineconeTcpWorker:
    """Background TCP client thread connecting to a Pinecone Engine AI bridge."""

    def __init__(self, app, addr, force=False):
        self.app = app
        self.addr = str(addr).strip()
        self.host, self.port = parse_host_port(self.addr)
        self.force = bool(force)
        self._stop = threading.Event()
        self._sock_lock = threading.Lock()
        self._sock = None
        self._thread = threading.Thread(target=self._run, name=f"pems-tcp-{self.port}", daemon=True)

    def start(self):
        self._thread.start()

    def stop(self, timeout=2.0):
        self._stop.set()
        with self._sock_lock:
            sock = self._sock
            self._sock = None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self.app.update_state(connected=False)

    def _send_json(self, sock, payload):
        raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        sock.sendall(raw)

    def _run(self):
        while not self._stop.is_set():
            sock = None
            try:
                sock = socket.create_connection((self.host, self.port), timeout=5.0)
                sock.settimeout(1.0)
                with self._sock_lock:
                    if self._stop.is_set():
                        sock.close()
                        return
                    self._sock = sock
                self.app.update_state(connected=True, pinecone_addr=self.addr, last_error="")
                buf = b""
                while not self._stop.is_set():
                    try:
                        chunk = sock.recv(65536)
                    except socket.timeout:
                        continue
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        raw_line, buf = buf.split(b"\n", 1)
                        line = raw_line.strip()
                        if not line:
                            continue
                        try:
                            frame = json.loads(line.decode("utf-8"))
                        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                            self.app.record_error(f"invalid TCP frame: {exc}")
                            continue
                        self._handle_frame(sock, frame)
            except OSError as exc:
                if not self._stop.is_set():
                    self.app.record_error(f"TCP {self.addr}: {exc}")
            finally:
                self.app.update_state(connected=False)
                with self._sock_lock:
                    if self._sock is sock:
                        self._sock = None
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
            if not self._stop.is_set():
                self._stop.wait(1.0)

    def _handle_frame(self, sock, frame):
        msg_type = frame.get("type")
        if msg_type == "ping":
            self._send_json(sock, {"type": "pong"})
            return
        if msg_type != "obs":
            return

        tick = int(frame.get("tick", 0))
        lockstep = bool(frame.get("lockstep", False))
        self.app.record_tick(tick)
        try:
            goals, controls, decisions = self.app.orchestrator.step_obs_frame(frame, force=self.force)
        except Exception as exc:
            self.app.record_error(f"decide error: {exc}")
            if lockstep:
                self._send_json(sock, {"type": "step", "reset": False})
            return

        for dec in decisions:
            self.app.record_decision(dec)

        if lockstep:
            payload = {"type": "step", "reset": False}
            if goals:
                payload["goals"] = goals
            if controls:
                payload["controls"] = controls
            self._send_json(sock, payload)
        elif goals or controls:
            payload = {"type": "act"}
            if goals:
                payload["goals"] = goals
            if controls:
                payload["controls"] = controls
            self._send_json(sock, payload)


class PemsBridgeApp:
    """Shared application state for the HTTP server and TCP bridge worker."""

    def __init__(self, args):
        self.args = args
        self.host = args.host
        self.port = int(args.port)
        self.started_at = time.time()
        self._lock = threading.RLock()
        self._worker = None

        npc_dir = Path(os.path.expanduser(args.npc_dir))
        trace_path = Path(os.path.expanduser(args.trace_path))
        ledger_path = Path(os.path.expanduser(args.ledger_path)) if args.ledger_path else (npc_dir.parent / "ledger.json")

        self.memory_store = NpcMemoryStore(npc_dir)
        self.ledger = CausalWorldLedger(path=ledger_path)
        self.trace_logger = PemsTraceLogger(trace_path)
        self.scheduler = InterruptScheduler()
        self.orchestrator = PemsCobaltOrchestrator(
            base_url=args.llm_url,
            model=args.model,
            game_name=args.game_name,
            game_lexicon=args.game_lexicon,
            memory_store=self.memory_store,
            ledger=self.ledger,
            trace_logger=self.trace_logger,
            scheduler=self.scheduler,
            api_key=args.api_key,
            timeout=args.timeout,
            enable_thinking=args.enable_thinking,
        )

        self.state = {
            "connected": False,
            "pinecone_addr": args.pinecone_addr or "",
            "ticks": 0,
            "last_tick": 0,
            "decisions": 0,
            "errors": 0,
            "last_error": "",
            "last_decision": None,
        }

        if args.pinecone_addr:
            try:
                self.connect(args.pinecone_addr)
            except ValueError as exc:
                self.record_error(str(exc))

    def update_state(self, **kwargs):
        with self._lock:
            self.state.update(kwargs)

    def record_tick(self, tick):
        with self._lock:
            self.state["ticks"] += 1
            self.state["last_tick"] = int(tick)

    def record_decision(self, dec):
        with self._lock:
            self.state["decisions"] += 1
            self.state["last_decision"] = {
                "npc_id": dec.get("npc_id"),
                "tick": dec.get("tick"),
                "trigger": dec.get("trigger"),
                "intent": (dec.get("decision") or {}).get("intent"),
                "target": (dec.get("decision") or {}).get("target"),
                "ok": dec.get("ok"),
            }

    def record_error(self, msg):
        with self._lock:
            self.state["errors"] += 1
            self.state["last_error"] = str(msg)[:240]

    def connect(self, addr, *, game_name=None, game_lexicon=None, ext_names=None, force=False):
        target = str(addr or "").strip()
        parse_host_port(target)  # Validate before replacing existing worker.
        with self._lock:
            if game_name:
                self.orchestrator.game_name = str(game_name)
            if game_lexicon is not None:
                self.orchestrator.game_lexicon = str(game_lexicon).strip()
            if ext_names is not None:
                self.orchestrator.ext_names = tuple(str(x) for x in ext_names[:8])
            old_worker = self._worker
            self._worker = None
        if old_worker is not None:
            old_worker.stop()
        worker = PineconeTcpWorker(self, target, force=force)
        with self._lock:
            self._worker = worker
            self.state["pinecone_addr"] = target
            self.state["last_error"] = ""
        worker.start()
        return {"ok": True, "pinecone_addr": target, "connecting": True}

    def disconnect(self):
        with self._lock:
            old_worker = self._worker
            self._worker = None
        if old_worker is not None:
            old_worker.stop()
        self.update_state(connected=False)
        return {"ok": True, "connected": False}

    def status(self):
        with self._lock:
            snap = dict(self.state)
        snap.update(
            {
                "schema": PEMS_SCHEMA_VERSION,
                "host": self.host,
                "port": self.port,
                "llm_url": self.orchestrator.base_url,
                "model_id": self.orchestrator.model,
                "game_name": self.orchestrator.game_name,
                "npc_dir": str(self.memory_store.root_dir),
                "npc_count": len(self.memory_store.list_npcs()),
                "threat_count": self.ledger.count(),
                "trace_path": str(self.trace_logger.path),
                "uptime_s": round(max(0.0, time.time() - self.started_at), 2),
            }
        )
        return snap

    def close(self):
        self.disconnect()
        if self.ledger.path is not None:
            try:
                self.ledger.save()
            except OSError:
                pass
        self.trace_logger.close()


class PemsHttpServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, app):
        self.app = app
        super().__init__(server_address, PemsRequestHandler)


class PemsRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):  # noqa: A002
        return

    def _send_json(self, code, payload):
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _read_body(self):
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError:
            raise ValueError("invalid Content-Length")
        if length < 0 or length > _MAX_BODY_BYTES:
            raise ValueError("request body too large")
        return self.rfile.read(length) if length > 0 else b""

    def _read_json(self):
        raw = self._read_body()
        if not raw:
            return {}
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_OPTIONS(self):  # noqa: N802
        try:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        app = self.server.app

        if path == "/health":
            st = app.status()
            self._send_json(
                200,
                {
                    "ok": True,
                    "status": "ok",
                    "schema": PEMS_SCHEMA_VERSION,
                    "port": app.port,
                    "connected": st["connected"],
                },
            )
            return

        if path == "/api/status":
            self._send_json(200, app.status())
            return

        if path == "/api/npcs":
            self._send_json(200, {"npcs": app.memory_store.list_npcs()})
            return

        if path.startswith("/api/npcs/"):
            parts = [urllib.parse.unquote(p) for p in path[len("/api/npcs/"):].split("/")]
            if len(parts) != 2:
                self._send_json(400, {"error": "expected /api/npcs/:id/:file"})
                return
            try:
                npc_id = validate_npc_id(parts[0])
                mem_file = normalize_mem_file(parts[1])
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            if not app.memory_store.exists(npc_id):
                self._send_json(404, {"error": f"npc not found: {npc_id}"})
                return
            content = app.memory_store.read_file(npc_id, mem_file)
            self._send_json(200, {"npc_id": npc_id, "file": mem_file, "content": content})
            return

        if path == "/api/threats":
            self._send_json(200, app.ledger.to_dict())
            return

        if path == "/api/traces":
            raw_limit = (qs.get("limit") or ["50"])[0]
            npc_filter = (qs.get("npc_id") or [None])[0]
            try:
                limit = int(raw_limit)
            except ValueError:
                self._send_json(400, {"error": "limit must be an integer"})
                return
            traces = app.trace_logger.read_tail(limit=limit, npc_id=npc_filter)
            self._send_json(
                200,
                {"traces": traces, "count": len(traces), "path": str(app.trace_logger.path)},
            )
            return

        self._send_json(404, {"error": "not found"})

    def do_PUT(self):  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        app = self.server.app

        if path.startswith("/api/npcs/"):
            parts = [urllib.parse.unquote(p) for p in path[len("/api/npcs/"):].split("/")]
            if len(parts) != 2:
                self._send_json(400, {"error": "expected /api/npcs/:id/:file"})
                return
            try:
                npc_id = validate_npc_id(parts[0])
                mem_file = normalize_mem_file(parts[1])
                raw = self._read_body()
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return

            ctype = (self.headers.get("Content-Type") or "").lower()
            if "application/json" in ctype or (raw.startswith(b"{") and raw.endswith(b"}")):
                try:
                    body = json.loads(raw.decode("utf-8")) if raw else {}
                    if not isinstance(body, dict) or "content" not in body:
                        raise ValueError("JSON body must contain 'content'")
                    content = str(body["content"])
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
            else:
                try:
                    content = raw.decode("utf-8")
                except UnicodeDecodeError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return

            saved = app.memory_store.write_file(npc_id, mem_file, content)
            self._send_json(200, {"ok": True, "npc_id": npc_id, "file": mem_file, "content": saved})
            return

        self._send_json(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        app = self.server.app

        if path == "/api/connect":
            try:
                body = self._read_json()
                addr = body.get("addr") or body.get("pinecone_addr") or ""
                res = app.connect(
                    addr,
                    game_name=body.get("game_name"),
                    game_lexicon=body.get("game_lexicon"),
                    ext_names=body.get("ext_names"),
                    force=bool(body.get("force", False)),
                )
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(200, res)
            return

        if path == "/api/disconnect":
            self._send_json(200, app.disconnect())
            return

        if path.startswith("/api/dream/"):
            npc_raw = urllib.parse.unquote(path[len("/api/dream/"):])
            try:
                npc_id = validate_npc_id(npc_raw)
                body = self._read_json()
                keep_recent = int(body.get("keep_recent", 10))
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            archived = app.memory_store.consolidate_episodic(npc_id, keep_recent=keep_recent)
            self._send_json(200, {"ok": True, "npc_id": npc_id, "archived": archived})
            return

        self._send_json(404, {"error": "not found"})


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Cobalt PEMS v1 System-2 bridge daemon")
    parser.add_argument("--host", default="0.0.0.0", help="HTTP bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8087, help="HTTP listen port (default: 8087)")
    parser.add_argument(
        "--llm-url",
        default="http://127.0.0.1:8080/v1",
        help="Cobalt OpenAI-compatible base URL (default: http://127.0.0.1:8080/v1)",
    )
    parser.add_argument("--model", default="", help="Optional model ID to pass in /v1/chat/completions")
    parser.add_argument("--api-key", default="", help="Optional Bearer API key for Cobalt")
    parser.add_argument(
        "--pinecone-addr",
        default="",
        help="Optional Pinecone Engine TCP address (host:port) to connect to on startup",
    )
    parser.add_argument(
        "--npc-dir",
        default="~/cobalt-server/pems/npcs",
        help="Directory for per-NPC Markdown memory folders",
    )
    parser.add_argument(
        "--trace-path",
        default="~/cobalt-server/pems/traces.jsonl",
        help="Output JSONL trace log path",
    )
    parser.add_argument(
        "--ledger-path",
        default="",
        help="Optional JSON persistence path for CausalWorldLedger",
    )
    parser.add_argument("--game-name", default="pinecone_game", help="Game name tag for trace logs")
    parser.add_argument("--game-lexicon", default="", help="Optional Tier-1 game lexicon/rules text")
    parser.add_argument("--timeout", type=float, default=30.0, help="Cobalt HTTP request timeout in seconds")
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Do not pass chat_template_kwargs.enable_thinking=false to Cobalt",
    )
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    app = PemsBridgeApp(args)
    server = PemsHttpServer((args.host, int(args.port)), app)
    actual_host, actual_port = server.server_address[:2]
    app.host = actual_host
    app.port = actual_port

    stop_event = threading.Event()

    def _handle_signal(signum, _frame):
        if not stop_event.is_set():
            stop_event.set()
            threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    print(f"PEMS v1 bridge listening on http://{actual_host}:{actual_port}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
