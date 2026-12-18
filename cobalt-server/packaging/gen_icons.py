#!/usr/bin/env python3
"""Generate crisp pixel-art RGBA PNG icons for Cobalt Server (stdlib only)."""
import os
import struct
import sys
import zlib

GRID = [
    "  OOOOOO  ",
    " OOOOOOOO ",
    " O..CC..O ",
    " O......O ",
    " OC.CC.CO ",
    " OC.CC.CO ",
    " O......O ",
    " O..CC..O ",
    " OOOOOOOO ",
    "  OOOOOO  ",
]

PALETTE = {
    "O": bytes((0x3B, 0x82, 0xF6, 0xFF)),
    "C": bytes((0xF0, 0xE6, 0xD2, 0xFF)),
    ".": bytes((0x1A, 0x1A, 0x1A, 0xFF)),
    " ": bytes((0x00, 0x00, 0x00, 0x00)),
}


def png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def write_png(path: str, size: int, pad_ratio: float = 0.08) -> None:
    pad = int(round(size * pad_ratio))
    inner = max(1, size - 2 * pad)
    rows = []
    trans = PALETTE[" "]
    for y in range(size):
        row = bytearray(b"\x00")  # filter type 0
        if pad <= y < pad + inner:
            gy = min(9, (y - pad) * 10 // inner)
            grid_row = GRID[gy]
            for x in range(size):
                if pad <= x < pad + inner:
                    gx = min(9, (x - pad) * 10 // inner)
                    row.extend(PALETTE[grid_row[gx]])
                else:
                    row.extend(trans)
        else:
            row.extend(trans * size)
        rows.append(bytes(row))

    raw = b"".join(rows)
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    data = (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", ihdr)
        + png_chunk(b"IDAT", zlib.compress(raw, 9))
        + png_chunk(b"IEND", b"")
    )
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def main() -> None:
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <iconset|png> ...", file=sys.stderr)
        sys.exit(1)
    mode = sys.argv[1]
    if mode == "png":
        # png <out_path> <size>
        write_png(sys.argv[2], int(sys.argv[3]))
    elif mode == "iconset":
        # iconset <out_dir.iconset>
        out_dir = sys.argv[2]
        os.makedirs(out_dir, exist_ok=True)
        for s in (16, 32, 128, 256, 512):
            write_png(os.path.join(out_dir, f"icon_{s}x{s}.png"), s)
            write_png(os.path.join(out_dir, f"icon_{s}x{s}@2x.png"), s * 2)
    else:
        print(f"Unknown mode: {mode}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
