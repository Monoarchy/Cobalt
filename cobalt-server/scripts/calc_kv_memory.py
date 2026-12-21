#!/usr/bin/env python3
"""GGUF KV-cache & VRAM memory estimator/classifier (stdlib only).

Reads GGUF binary headers (supports single and split `-00001-of-0000N.gguf` files)
and prints exact/estimated VRAM budgets for FP16, Q8_0, and Q4_0 KV caches.
Benchmarked profiles measured on 2x Tesla P100-PCIE-16GB take precedence when
requested with `--prefer-measured` (default: True).
"""

import argparse
import glob
import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

GGUF_MAGIC = b"GGUF"

# GGUF metadata value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# KV cache byte ratio relative to FP16 (2 bytes/elem)
KV_RATIOS = {
    "fp16": 1.0,
    "f16": 1.0,
    "q8_0": 0.53125,  # 34 bytes / 64 bytes (32 elements + 2-byte scale)
    "q8": 0.53125,
    "q4_0": 0.28125,  # 18 bytes / 64 bytes (32 elements + 2-byte scale)
    "q4": 0.28125,
}

# Measured/benchmarked defaults on 2x Tesla P100-PCIE-16GB
MEASURED_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "Qwen4-35B-A3B-abliterated-UD-Q4_K_M": {
        "base_vram_mib": 23399.0,
        "kv_mib_per_1k": 12.75,
        "baseline_kv": "q8",
        "compute_mib_per_1k": 1.18,
        "host_ram_base_mib": 10987.0,
        "source": "measured",
    },
    "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M": {
        "base_vram_mib": 23350.0,
        "kv_mib_per_1k": 12.75,
        "baseline_kv": "q8",
        "compute_mib_per_1k": 1.18,
        "host_ram_base_mib": 13425.0,
        "source": "measured",
    },
    "Inkling-2-Mini-UD-Q2_K_XL": {
        "base_vram_mib": 9960.0,
        "kv_mib_per_1k": 32.02,
        "baseline_kv": "fp16",
        "compute_mib_per_1k": 14.55,
        "host_ram_base_mib": 235.0,
        "source": "measured",
    },
}


def _read_u32(f) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_i32(f) -> int:
    return struct.unpack("<i", f.read(4))[0]


def _read_u64(f) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _read_string(f) -> str:
    n = _read_u64(f)
    if n > 16 * 1024 * 1024:
        raise ValueError(f"Unreasonable GGUF string length: {n}")
    return f.read(n).decode("utf-8", errors="replace")


def _read_value(f, vtype: int, keep_arrays: bool = True) -> Any:
    if vtype == GGUF_TYPE_UINT8:
        return struct.unpack("<B", f.read(1))[0]
    if vtype == GGUF_TYPE_INT8:
        return struct.unpack("<b", f.read(1))[0]
    if vtype == GGUF_TYPE_UINT16:
        return struct.unpack("<H", f.read(2))[0]
    if vtype == GGUF_TYPE_INT16:
        return struct.unpack("<h", f.read(2))[0]
    if vtype == GGUF_TYPE_UINT32:
        return _read_u32(f)
    if vtype == GGUF_TYPE_INT32:
        return _read_i32(f)
    if vtype == GGUF_TYPE_FLOAT32:
        return struct.unpack("<f", f.read(4))[0]
    if vtype == GGUF_TYPE_BOOL:
        return struct.unpack("<?", f.read(1))[0]
    if vtype == GGUF_TYPE_STRING:
        return _read_string(f)
    if vtype == GGUF_TYPE_UINT64:
        return _read_u64(f)
    if vtype == GGUF_TYPE_INT64:
        return struct.unpack("<q", f.read(8))[0]
    if vtype == GGUF_TYPE_FLOAT64:
        return struct.unpack("<d", f.read(8))[0]
    if vtype == GGUF_TYPE_ARRAY:
        elem_type = _read_u32(f)
        count = _read_u64(f)
        # Skip huge vocab/merge arrays quickly for fixed-width types
        fixed_sizes = {
            GGUF_TYPE_UINT8: 1,
            GGUF_TYPE_INT8: 1,
            GGUF_TYPE_BOOL: 1,
            GGUF_TYPE_UINT16: 2,
            GGUF_TYPE_INT16: 2,
            GGUF_TYPE_UINT32: 4,
            GGUF_TYPE_INT32: 4,
            GGUF_TYPE_FLOAT32: 4,
            GGUF_TYPE_UINT64: 8,
            GGUF_TYPE_INT64: 8,
            GGUF_TYPE_FLOAT64: 8,
        }
        if not keep_arrays and count > 256:
            if elem_type in fixed_sizes:
                f.seek(count * fixed_sizes[elem_type], os.SEEK_CUR)
                return None
            if elem_type == GGUF_TYPE_STRING:
                for _ in range(count):
                    n = _read_u64(f)
                    f.seek(n, os.SEEK_CUR)
                return None
        return [_read_value(f, elem_type, keep_arrays=False) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata type: {vtype}")


def read_gguf_metadata(path: Path) -> Tuple[int, int, Dict[str, Any]]:
    meta: Dict[str, Any] = {}
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path}: not a GGUF file (magic={magic!r})")
        version = _read_u32(f)
        tensor_count = _read_u64(f)
        kv_count = _read_u64(f)
        for _ in range(kv_count):
            key = _read_string(f)
            vtype = _read_u32(f)
            # Skip massive tokenizer arrays; keep everything else (incl. head_count_kv arrays)
            keep = not key.startswith("tokenizer.")
            val = _read_value(f, vtype, keep_arrays=keep)
            if keep and val is not None:
                meta[key] = val
    return version, tensor_count, meta


def total_model_size_bytes(path: Path) -> Tuple[int, int]:
    """Return (total_bytes, shard_count) for a single or split GGUF model."""
    name = path.name
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", name)
    if m:
        prefix, _, total_str = m.groups()
        pattern = str(path.parent / f"{prefix}-*-of-{total_str}.gguf")
        shards = sorted(glob.glob(pattern))
        if shards:
            return sum(os.path.getsize(s) for s in shards), len(shards)
    return os.path.getsize(path), 1


def _get_arch_val(meta: Dict[str, Any], arch: str, suffix: str, default: Any = None) -> Any:
    return meta.get(f"{arch}.{suffix}", default)


def estimate_from_metadata(
    path: Path,
    meta: Dict[str, Any],
    total_bytes: int,
    shard_count: int,
    engine: str = "auto",
    prefer_measured: bool = True,
) -> Dict[str, Any]:
    arch = str(meta.get("general.architecture", "unknown"))
    model_name = path.name
    for suffix in (".gguf",):
        if model_name.endswith(suffix):
            model_name = model_name[: -len(suffix)]
    model_name = re.sub(r"-00001-of-\d{5}$", "", model_name)
    model_total_mib = total_bytes / (1024.0 * 1024.0)

    is_qwen4 = "qwen4" in model_name.lower() or "qwen4" in arch.lower()
    is_lfm3 = "lfm3" in model_name.lower() or "lfm" in arch.lower()
    is_ink2 = "inkling" in model_name.lower() or "ink2" in model_name.lower()
    is_muse = "muse" in model_name.lower() or "glimmer" in model_name.lower()

    if engine == "auto":
        if "nvfp4" in model_name.lower() or "scream" in str(path).lower():
            engine = "scream"
        else:
            engine = "pxa"

    block_count = int(_get_arch_val(meta, arch, "block_count", 0) or 0)
    emb_len = int(_get_arch_val(meta, arch, "embedding_length", 0) or 0)
    raw_n_heads = _get_arch_val(meta, arch, "attention.head_count", 0)
    n_heads = int(raw_n_heads[0] if isinstance(raw_n_heads, list) and raw_n_heads else (raw_n_heads or 0))
    raw_kv_heads = _get_arch_val(meta, arch, "attention.head_count_kv", n_heads)
    def _as_layer_list(val: Any, default_val: int) -> List[int]:
        if isinstance(val, list) and len(val) > 0:
            return [int(x or 0) for x in val]
        v = int(val or default_val)
        return [v] * max(1, block_count)

    key_len_raw = _get_arch_val(meta, arch, "attention.key_length", 0)
    fallback_dim = emb_len // n_heads if n_heads > 0 else 0
    val_len_raw = _get_arch_val(meta, arch, "attention.value_length", key_len_raw or fallback_dim)
    key_lens = _as_layer_list(key_len_raw, fallback_dim)
    val_lens = _as_layer_list(val_len_raw, key_lens[0] if key_lens else fallback_dim)
    key_len = key_lens[0] if key_lens else fallback_dim
    val_len = val_lens[0] if val_lens else key_len
    swa_raw = _get_arch_val(meta, arch, "attention.sliding_window", 0)
    swa_list = _as_layer_list(swa_raw, 0)
    sliding_window = max(swa_list) if swa_list else 0
    ctx_train = int(_get_arch_val(meta, arch, "context_length", 0) or 0)

    # Determine effective full-attention KV head-sum across layers
    swa_layers = 0
    full_layers = 0
    recurrent_layers = 0
    kv_fp16_bytes_per_token = 0.0
    swa_fixed_mib = 0.0

    # Check per-layer boolean/int arrays used by hybrid models
    swa_pattern = _get_arch_val(meta, arch, "attention.sliding_window_pattern", None)
    full_interval = _get_arch_val(meta, arch, "full_attention_interval", None)

    if isinstance(raw_kv_heads, list) and len(raw_kv_heads) > 0:
        for i, hk in enumerate(raw_kv_heads):
            hk_i = int(hk or 0)
            if hk_i == 0:
                recurrent_layers += 1
                continue
            kl = key_lens[i] if i < len(key_lens) else key_len
            vl = val_lens[i] if i < len(val_lens) else val_len
            sw = swa_list[i] if i < len(swa_list) else 0
            is_swa = False
            if isinstance(swa_pattern, list) and i < len(swa_pattern):
                is_swa = bool(swa_pattern[i])
            elif sw > 0 and isinstance(swa_raw, list):
                is_swa = True
            if is_swa and sw > 0:
                swa_layers += 1
                swa_fixed_mib += (sw * hk_i * (kl + vl) * 2.0) / (1024.0 * 1024.0)
            else:
                full_layers += 1
                # K + V in FP16 (2 bytes each)
                kv_fp16_bytes_per_token += hk_i * (kl + vl) * 2.0
    else:
        hk_i = int(raw_kv_heads or 0)
        if full_interval and int(full_interval) > 1 and block_count > 0:
            full_layers = block_count // int(full_interval)
            recurrent_layers = block_count - full_layers
        elif isinstance(swa_pattern, list) and len(swa_pattern) == block_count:
            swa_layers = sum(1 for x in swa_pattern if bool(x))
            full_layers = block_count - swa_layers
        elif is_muse and block_count == 52:
            # Muse Glimmer 1.5: 39 SWA layers (2048 window) + 13 global layers
            swa_layers = 39
            full_layers = 13
        elif is_ink2 and block_count >= 48:
            # Inkling 2 Mini: 40 SWA layers + 8 full attention layers
            swa_layers = 40
            full_layers = block_count - swa_layers
        elif is_qwen4 and block_count > 0:
            # Qwen4-35B-A3B hybrid: 1/4 full attention layers, 3/4 linear/delta layers
            full_layers = max(1, block_count // 4)
            recurrent_layers = block_count - full_layers
        else:
            full_layers = block_count
        kv_fp16_bytes_per_token = full_layers * hk_i * (key_len + val_len) * 2.0
        if swa_layers > 0 and sliding_window > 0:
            swa_fixed_mib = (swa_layers * sliding_window * hk_i * (key_len + val_len) * 2.0) / (
                1024.0 * 1024.0
            )

    kv_fp16_mib_per_1k = (kv_fp16_bytes_per_token * 1024.0) / (1024.0 * 1024.0)

    # Estimate base VRAM (weights + CUDA context + fixed SWA/recurrent states)
    if is_qwen4 and model_total_mib > 16000:
        est_ngram_mib = 20752 if model_total_mib > 48000 else (14649 if model_total_mib > 38000 else 10987)
        base_vram_mib = max(model_total_mib - est_ngram_mib, model_total_mib * 0.5)
    elif engine == "scream" and is_ink2:
        # Scream-P100 loads NVFP4-Q8_0 (~16.8 GiB) + dflash2/mmproj + CUDA workspace
        base_vram_mib = model_total_mib + 1400.0
    else:
        base_vram_mib = model_total_mib + swa_fixed_mib + 550.0

    # Heuristic compute buffer per 1K tokens
    if is_qwen4:
        compute_mib_per_1k = 1.18
    elif is_ink2:
        compute_mib_per_1k = 14.55 if engine == "pxa" else 4.0
    elif is_lfm3:
        compute_mib_per_1k = 4.0
    elif is_muse:
        compute_mib_per_1k = 4.0
    else:
        compute_mib_per_1k = 3.0

    source = "calculated-gguf"
    if prefer_measured and model_name in MEASURED_DEFAULTS and engine == "pxa":
        m = MEASURED_DEFAULTS[model_name]
        base_ratio = 1.0 / KV_RATIOS[m["baseline_kv"]]
        base_vram_mib = m["base_vram_mib"]
        kv_fp16_mib_per_1k = m["kv_mib_per_1k"] * base_ratio
        compute_mib_per_1k = m["compute_mib_per_1k"]
        source = "measured"

    return {
        "model_id": model_name,
        "path": str(path),
        "engine": engine,
        "architecture": arch,
        "shards": shard_count,
        "total_size_mib": round(model_total_mib, 1),
        "context_length_train": ctx_train,
        "block_count": block_count,
        "full_layers": full_layers,
        "swa_layers": swa_layers,
        "recurrent_layers": recurrent_layers,
        "sliding_window": sliding_window,
        "head_count_kv": raw_kv_heads if not isinstance(raw_kv_heads, list) else f"per-layer({len(raw_kv_heads)})",
        "key_length": key_len,
        "value_length": val_len,
        "swa_fixed_fp16_mib": round(swa_fixed_mib, 2),
        "base_vram_mib": round(base_vram_mib, 1),
        "kv_fp16_mib_per_1k": round(kv_fp16_mib_per_1k, 2),
        "kv_q8_mib_per_1k": round(kv_fp16_mib_per_1k * KV_RATIOS["q8_0"], 2),
        "kv_q4_mib_per_1k": round(kv_fp16_mib_per_1k * KV_RATIOS["q4_0"], 2),
        "compute_mib_per_1k": round(compute_mib_per_1k, 2),
        "bytes_per_token_fp16": round(kv_fp16_mib_per_1k * 1024.0 * 1024.0 / 1024.0, 1),
        "gib_per_100k_fp16": round(kv_fp16_mib_per_1k * 100.0 / 1024.0, 3),
        "gib_per_100k_q8": round(kv_fp16_mib_per_1k * KV_RATIOS["q8_0"] * 100.0 / 1024.0, 3),
        "gib_per_100k_q4": round(kv_fp16_mib_per_1k * KV_RATIOS["q4_0"] * 100.0 / 1024.0, 3),
        "source": source,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Calculate GGUF KV cache & VRAM requirements")
    parser.add_argument("paths", nargs="+", help="GGUF model files to inspect")
    parser.add_argument("--engine", default="auto", choices=["auto", "pxa", "scream", "llama"])
    parser.add_argument("--ctx", type=int, default=0, help="Optional context size to print total estimate")
    parser.add_argument("--kv", default="fp16", choices=["fp16", "q8_0", "q4_0"])
    parser.add_argument("--no-measured", action="store_true", help="Ignore pre-seeded measured defaults")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args()

    results: List[Dict[str, Any]] = []
    for p in args.paths:
        path = Path(p)
        if not path.is_file():
            print(f"ERROR: file not found: {path}", file=sys.stderr)
            continue
        try:
            _, _, meta = read_gguf_metadata(path)
            size_bytes, shards = total_model_size_bytes(path)
            res = estimate_from_metadata(
                path, meta, size_bytes, shards, engine=args.engine, prefer_measured=not args.no_measured
            )
            if args.ctx > 0:
                k = args.ctx / 1024.0
                kv_rate = res["kv_fp16_mib_per_1k"] * KV_RATIOS[args.kv]
                est_kv = k * (kv_rate + res["compute_mib_per_1k"])
                res["eval_ctx"] = args.ctx
                res["eval_kv_type"] = args.kv
                res["eval_kv_plus_compute_mib"] = round(est_kv, 1)
                res["eval_total_vram_mib"] = round(res["base_vram_mib"] + est_kv, 1)
            results.append(res)
        except Exception as exc:
            print(f"ERROR: {path}: {exc}", file=sys.stderr)

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for r in results:
            print(
                f"{r['model_id']} [{r['source']} | {r['engine']} | arch={r['architecture']}]\n"
                f"  size={r['total_size_mib']:.1f} MiB ({r['shards']} shard(s)) | train_ctx={r['context_length_train']} | "
                f"layers: full={r['full_layers']} swa={r['swa_layers']} rec={r['recurrent_layers']} (total={r['block_count']})\n"
                f"  heads_kv={r['head_count_kv']} key_dim={r['key_length']} val_dim={r['value_length']} swa_win={r['sliding_window']}\n"
                f"  base_vram={r['base_vram_mib']:.1f} MiB | swa_fixed_fp16={r['swa_fixed_fp16_mib']:.1f} MiB | compute={r['compute_mib_per_1k']:.2f} MiB/1K\n"
                f"  KV/1K: fp16={r['kv_fp16_mib_per_1k']:.2f} MiB | q8_0={r['kv_q8_mib_per_1k']:.2f} MiB | q4_0={r['kv_q4_mib_per_1k']:.2f} MiB\n"
                f"  KV/100K: fp16={r['gib_per_100k_fp16']:.3f} GiB | q8_0={r['gib_per_100k_q8']:.3f} GiB | q4_0={r['gib_per_100k_q4']:.3f} GiB"
            )
            if "eval_ctx" in r:
                print(
                    f"  @ ctx={r['eval_ctx']} ({r['eval_kv_type']}): "
                    f"kv+compute={r['eval_kv_plus_compute_mib']:.1f} MiB | est_total={r['eval_total_vram_mib']:.1f} MiB"
                )
    return 0 if results else 1


if __name__ == "__main__":
    raise SystemExit(main())
