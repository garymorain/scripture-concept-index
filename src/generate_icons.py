"""Generate crisp PNG PWA icons for web/icons/ using Python stdlib only."""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path

OUT_DIR = Path("web/icons")


def write_png(path: Path, width: int, height: int, rgba: bytearray) -> None:
    """Write an RGBA PNG file using zlib."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    raw = bytearray()
    stride = width * 4
    for y in range(height):
        raw.append(0)  # Filter type 0 (None)
        raw.extend(rgba[y * stride : (y + 1) * stride])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _sd_round_rect(px: float, py: float, bx: float, by: float, r: float) -> float:
    qx = abs(px) - bx + r
    qy = abs(py) - by + r
    return math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - r


def _blend(dst: tuple[float, float, float], src: tuple[float, float, float], a: float) -> tuple[float, float, float]:
    a = max(0.0, min(1.0, a))
    return (
        dst[0] * (1.0 - a) + src[0] * a,
        dst[1] * (1.0 - a) + src[1] * a,
        dst[2] * (1.0 - a) + src[2] * a,
    )


def render_icon(size: int, maskable: bool = False) -> bytearray:
    """Render an editorial deep-navy & cream open-book + gold bookmark icon."""
    buf = bytearray(size * size * 4)
    scale = 0.78 if maskable else 0.92
    aa = 1.6 / size

    bg_top = (25.0, 52.0, 86.0)      # Deep navy #193456
    bg_bot = (36.0, 75.0, 118.0)     # Rich slate blue #244b76
    cream = (250.0, 246.0, 238.0)    # Warm cream page #faf6ee
    cream_shade = (229.0, 221.0, 208.0)
    gold = (212.0, 166.0, 78.0)      # Gold bookmark ribbon #d4a64e
    line_col = (165.0, 158.0, 148.0) # Subtle text lines

    for y in range(size):
        ny = (y + 0.5) / size * 2.0 - 1.0  # [-1, 1]
        t_bg = (y + 0.5) / size
        bg_r = bg_top[0] * (1 - t_bg) + bg_bot[0] * t_bg
        bg_g = bg_top[1] * (1 - t_bg) + bg_bot[1] * t_bg
        bg_b = bg_top[2] * (1 - t_bg) + bg_bot[2] * t_bg

        for x in range(size):
            nx = (x + 0.5) / size * 2.0 - 1.0  # [-1, 1]

            # Outer rounded tile (full-bleed square for maskable, rounded for any)
            if maskable:
                alpha_bg = 1.0
            else:
                d_bg = _sd_round_rect(nx, ny, 0.96, 0.96, 0.24)
                alpha_bg = max(0.0, min(1.0, 0.5 - d_bg / (aa * 2.0)))

            col = (bg_r, bg_g, bg_b)

            # Scale coordinates for central emblem
            ex = nx / scale
            ey = ny / scale

            # Slight upward arch in center for open-book silhouette
            arch = 0.045 * (1.0 - min(1.0, (abs(ex) / 0.62) ** 2))
            by = ey + arch

            # Left and right book pages (slightly separated by spine groove)
            d_left = _sd_round_rect(ex + 0.305, by, 0.275, 0.38, 0.055)
            d_right = _sd_round_rect(ex - 0.305, by, 0.275, 0.38, 0.055)
            d_pages = min(d_left, d_right)

            # Soft drop shadow under book
            d_shadow = min(
                _sd_round_rect(ex + 0.305, by - 0.035, 0.275, 0.38, 0.055),
                _sd_round_rect(ex - 0.305, by - 0.035, 0.275, 0.38, 0.055),
            )
            a_shadow = max(0.0, min(1.0, 0.5 - d_shadow / (aa * 5.0))) * 0.28
            col = _blend(col, (10.0, 20.0, 35.0), a_shadow)

            # Page fill with subtle shading near center spine
            a_page = max(0.0, min(1.0, 0.5 - d_pages / (aa * 2.0)))
            if a_page > 0.0:
                spine_shade = max(0.0, 1.0 - abs(ex) / 0.16) * 0.55
                p_col = _blend(cream, cream_shade, spine_shade)
                col = _blend(col, p_col, a_page)

                # Subtle horizontal text lines on left and right pages
                for line_y in (-0.20, -0.09, 0.02, 0.13, 0.24):
                    d_ll = _sd_round_rect(ex + 0.31, by - line_y, 0.17, 0.018, 0.015)
                    d_rl = _sd_round_rect(ex - 0.31, by - line_y, 0.17, 0.018, 0.015)
                    a_line = max(0.0, min(1.0, 0.5 - min(d_ll, d_rl) / (aa * 2.0))) * 0.55
                    if a_line > 0.0:
                        col = _blend(col, line_col, a_line * a_page)

            # Gold bookmark ribbon hanging from top of right page with notched swallowtail bottom
            rx = ex - 0.22
            ry = ey + 0.12
            if abs(rx) <= 0.11 and -0.45 <= ry <= 0.24:
                # Swallowtail notch at bottom
                notch_y = 0.24 - (0.09 - abs(rx) * 0.9)
                d_rib_x = abs(rx) - 0.075
                d_rib_top = -0.40 - ry
                d_rib_bot = ry - notch_y
                d_rib = max(d_rib_x, d_rib_top, d_rib_bot)
                a_rib = max(0.0, min(1.0, 0.5 - d_rib / (aa * 2.0)))
                if a_rib > 0.0:
                    col = _blend(col, gold, a_rib)

            idx = (y * size + x) * 4
            buf[idx] = int(round(col[0]))
            buf[idx + 1] = int(round(col[1]))
            buf[idx + 2] = int(round(col[2]))
            buf[idx + 3] = int(round(alpha_bg * 255.0))

    return buf


def main() -> None:
    specs = [
        ("icon-192.png", 192, False),
        ("icon-512.png", 512, False),
        ("icon-maskable-512.png", 512, True),
    ]
    for filename, sz, maskable in specs:
        rgba = render_icon(sz, maskable=maskable)
        out = OUT_DIR / filename
        write_png(out, sz, sz, rgba)
        print(f"Wrote {out} ({sz}x{sz}, maskable={maskable}, {out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
