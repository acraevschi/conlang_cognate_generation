"""Zero-dependency ISO/IEC 18004 QR Code (Byte mode, ECC Level M, Versions 1-6) SVG generator.

Generates high-contrast inline ``<svg>`` QR codes for URLs up to 106 UTF-8 bytes so
presenters can display a scannable seminar projector QR code with zero external
runtime dependencies or CDN calls.
"""

from __future__ import annotations

import html

# (total_codewords, ec_codewords_per_block, num_blocks_g1, data_cw_g1, num_blocks_g2, data_cw_g2, align_centers)
_VERSION_M_SPECS: dict[int, tuple[int, int, int, int, int, int, tuple[int, ...]]] = {
    1: (26, 10, 1, 16, 0, 0, ()),
    2: (44, 16, 1, 28, 0, 0, (6, 18)),
    3: (70, 26, 1, 44, 0, 0, (6, 22)),
    4: (100, 18, 2, 32, 0, 0, (6, 26)),
    5: (134, 24, 2, 43, 0, 0, (6, 30)),
    6: (172, 16, 4, 27, 0, 0, (6, 34)),
}


def _build_gf_tables() -> tuple[list[int], list[int]]:
    exp = [0] * 512
    log = [0] * 256
    val = 1
    for i in range(255):
        exp[i] = val
        log[val] = i
        val <<= 1
        if val & 0x100:
            val ^= 0x11D
    for i in range(255, 512):
        exp[i] = exp[i - 255]
    return exp, log


_GF_EXP, _GF_LOG = _build_gf_tables()


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_generator_poly(degree: int) -> list[int]:
    poly = [1]
    for i in range(degree):
        root = _GF_EXP[i]
        nxt = [0] * (len(poly) + 1)
        for j, coeff in enumerate(poly):
            nxt[j] ^= coeff
            nxt[j + 1] ^= _gf_mul(coeff, root)
        poly = nxt
    return poly


def _rs_remainder(data: list[int], ec_len: int) -> list[int]:
    gen = _rs_generator_poly(ec_len)
    rem = [0] * ec_len
    for byte in data:
        factor = byte ^ rem[0]
        rem = rem[1:] + [0]
        for j in range(ec_len):
            rem[j] ^= _gf_mul(gen[j + 1], factor)
    return rem


def _format_bits_level_m(mask: int) -> int:
    # ECC level M = 0b00 in QR format information; 5-bit header = (0b00 << 3) | mask
    data = mask & 0x7
    rem = data << 10
    for i in range(4, -1, -1):
        if rem & (1 << (i + 10)):
            rem ^= 0x537 << i
    return ((data << 10) | rem) ^ 0x5412


def encode_qr_matrix(text: str) -> list[list[bool]]:
    """Encode a UTF-8 string (1..106 bytes) into a square boolean QR matrix (``True`` = dark)."""
    if not text:
        raise ValueError("QR text payload must be non-empty")
    payload = text.encode("utf-8")
    n_bytes = len(payload)

    version = 0
    for v, spec in _VERSION_M_SPECS.items():
        _, _, nb1, dc1, nb2, dc2, _ = spec
        cap_bytes = nb1 * dc1 + nb2 * dc2 - 2
        if n_bytes <= cap_bytes:
            version = v
            break
    if version == 0:
        raise ValueError(f"QR URL/text exceeds 106-byte Version-6-M capacity ({n_bytes} bytes)")

    total_cw, ec_cw, nb1, dc1, nb2, dc2, align_centers = _VERSION_M_SPECS[version]
    data_capacity_cw = nb1 * dc1 + nb2 * dc2

    bits: list[int] = []

    def push_bits(val: int, width: int) -> None:
        for shift in range(width - 1, -1, -1):
            bits.append((val >> shift) & 1)

    push_bits(0b0100, 4)  # Byte mode indicator
    push_bits(n_bytes, 8)  # 8-bit byte count (Versions 1-9)
    for byte in payload:
        push_bits(byte, 8)

    max_bits = data_capacity_cw * 8
    push_bits(0, min(4, max_bits - len(bits)))
    while len(bits) % 8 != 0:
        bits.append(0)

    data_cws = [
        sum(bits[i + k] << (7 - k) for k in range(8))
        for i in range(0, len(bits), 8)
    ]
    pad_seq = (0xEC, 0x11)
    pad_idx = 0
    while len(data_cws) < data_capacity_cw:
        data_cws.append(pad_seq[pad_idx & 1])
        pad_idx += 1

    blocks_data: list[list[int]] = []
    blocks_ec: list[list[int]] = []
    offset = 0
    for _ in range(nb1):
        blk = data_cws[offset : offset + dc1]
        offset += dc1
        blocks_data.append(blk)
        blocks_ec.append(_rs_remainder(blk, ec_cw))
    for _ in range(nb2):
        blk = data_cws[offset : offset + dc2]
        offset += dc2
        blocks_data.append(blk)
        blocks_ec.append(_rs_remainder(blk, ec_cw))

    interleaved: list[int] = []
    max_dc = max(dc1, dc2)
    for col in range(max_dc):
        for blk in blocks_data:
            if col < len(blk):
                interleaved.append(blk[col])
    for col in range(ec_cw):
        for ec in blocks_ec:
            interleaved.append(ec[col])
    if len(interleaved) != total_cw:
        raise RuntimeError(f"QR interleaving mismatch: {len(interleaved)} != {total_cw}")

    stream_bits: list[int] = []
    for cw in interleaved:
        for shift in range(7, -1, -1):
            stream_bits.append((cw >> shift) & 1)
    if version >= 2:
        stream_bits.extend([0] * 7)

    size = 17 + 4 * version
    modules: list[list[bool]] = [[False] * size for _ in range(size)]
    is_func: list[list[bool]] = [[False] * size for _ in range(size)]

    def set_func(r: int, c: int, dark: bool) -> None:
        if 0 <= r < size and 0 <= c < size:
            modules[r][c] = dark
            is_func[r][c] = True

    def place_finder(top: int, left: int) -> None:
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = top + dr, left + dc
                if 0 <= r < size and 0 <= c < size:
                    in_outer = 0 <= dr <= 6 and 0 <= dc <= 6
                    on_ring = dr in (0, 6) or dc in (0, 6)
                    in_core = 2 <= dr <= 4 and 2 <= dc <= 4
                    set_func(r, c, in_outer and (on_ring or in_core))

    place_finder(0, 0)
    place_finder(0, size - 7)
    place_finder(size - 7, 0)

    for i in range(8, size - 8):
        set_func(6, i, i % 2 == 0)
        set_func(i, 6, i % 2 == 0)

    for ar in align_centers:
        for ac in align_centers:
            if (
                (ar == 6 and ac == 6)
                or (ar == 6 and ac == align_centers[-1])
                or (ar == align_centers[-1] and ac == 6)
            ):
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    set_func(ar + dr, ac + dc, max(abs(dr), abs(dc)) in (0, 2))

    set_func(4 * version + 9, 8, True)
    for i in range(9):
        if not is_func[8][i]:
            set_func(8, i, False)
        if not is_func[i][8]:
            set_func(i, 8, False)
    for i in range(8):
        set_func(8, size - 1 - i, False)
        set_func(size - 1 - i, 8, False)

    bit_idx = 0
    going_up = True
    col = size - 1
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if going_up else range(size)
        for r in rows:
            for dc in (0, 1):
                c = col - dc
                if not is_func[r][c]:
                    modules[r][c] = bool(stream_bits[bit_idx]) if bit_idx < len(stream_bits) else False
                    bit_idx += 1
        going_up = not going_up
        col -= 2

    def mask_pred(mask_id: int, r: int, c: int) -> bool:
        if mask_id == 0:
            return (r + c) % 2 == 0
        if mask_id == 1:
            return r % 2 == 0
        if mask_id == 2:
            return c % 3 == 0
        if mask_id == 3:
            return (r + c) % 3 == 0
        if mask_id == 4:
            return (r // 2 + c // 3) % 2 == 0
        if mask_id == 5:
            return (r * c) % 2 + (r * c) % 3 == 0
        if mask_id == 6:
            return ((r * c) % 2 + (r * c) % 3) % 2 == 0
        return ((r + c) % 2 + (r * c) % 3) % 2 == 0

    def write_format(mat: list[list[bool]], mask_id: int) -> None:
        fmt = _format_bits_level_m(mask_id)
        for i in range(6):
            mat[8][i] = bool((fmt >> (14 - i)) & 1)
        mat[8][7] = bool((fmt >> 8) & 1)
        mat[8][8] = bool((fmt >> 7) & 1)
        mat[7][8] = bool((fmt >> 6) & 1)
        for i in range(6):
            mat[5 - i][8] = bool((fmt >> (5 - i)) & 1)
        for i in range(7):
            mat[size - 1 - i][8] = bool((fmt >> (14 - i)) & 1)
        for i in range(8):
            mat[8][size - 8 + i] = bool((fmt >> (7 - i)) & 1)

    def score_penalty(mat: list[list[bool]]) -> int:
        score = 0
        for r in range(size):
            run = 1
            for c in range(1, size):
                if mat[r][c] == mat[r][c - 1]:
                    run += 1
                    if run == 5:
                        score += 3
                    elif run > 5:
                        score += 1
                else:
                    run = 1
        for c in range(size):
            run = 1
            for r in range(1, size):
                if mat[r][c] == mat[r - 1][c]:
                    run += 1
                    if run == 5:
                        score += 3
                    elif run > 5:
                        score += 1
                else:
                    run = 1
        for r in range(size - 1):
            for c in range(size - 1):
                v = mat[r][c]
                if mat[r][c + 1] == v and mat[r + 1][c] == v and mat[r + 1][c + 1] == v:
                    score += 3
        return score

    best_mat: list[list[bool]] | None = None
    best_pen = 10**9
    for mask_id in range(8):
        cand = [row[:] for row in modules]
        for r in range(size):
            for c in range(size):
                if not is_func[r][c] and mask_pred(mask_id, r, c):
                    cand[r][c] = not cand[r][c]
        write_format(cand, mask_id)
        pen = score_penalty(cand)
        if pen < best_pen:
            best_pen = pen
            best_mat = cand
    if best_mat is None:
        raise RuntimeError("Failed to evaluate QR mask candidates")
    return best_mat


def render_qr_svg(
    text: str,
    *,
    quiet_zone: int = 4,
    aria_label: str | None = None,
    svg_class: str = "w-full h-auto max-w-[260px] mx-auto rounded-xl border border-[var(--border)]",
) -> str:
    """Render an ISO/IEC 18004 QR code as a crisp, high-contrast inline ``<svg>``."""
    mat = encode_qr_matrix(text)
    size = len(mat)
    total = size + 2 * quiet_zone
    cmds: list[str] = []
    for r, row in enumerate(mat):
        y = r + quiet_zone
        for c, dark in enumerate(row):
            if dark:
                x = c + quiet_zone
                cmds.append(f"M{x},{y}h1v1h-1z")
    d_attr = "".join(cmds)
    safe_label = html.escape(aria_label or f"QR code for {text}")
    safe_class = html.escape(svg_class)
    # Fixed high-contrast quiet zone + modules for optical camera scannability on both light & dark themes
    return (
        f'<svg viewBox="0 0 {total} {total}" role="img" aria-label="{safe_label}" '
        f'class="{safe_class}" shape-rendering="crispEdges">'
        f'<rect width="{total}" height="{total}" fill="#ffffff"/>'
        f'<path d="{d_attr}" fill="#0f172a"/>'
        f"</svg>"
    )
