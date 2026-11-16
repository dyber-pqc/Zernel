#!/usr/bin/env python3
"""Zernel brand marks and icons: the source of truth.

Copyright (C) 2026 Dyber, Inc.

Every Zernel mark is drawn by this script, so the whole family shares one
construction. Edit the drawing code here, then run:

    python3 zernel-desktop/brand/build_marks.py            # rewrite the SVGs
    python3 zernel-desktop/brand/build_marks.py --sheet F  # also write a review sheet to F

The system ("The Integers")
---------------------------
The Zernel mark is a double-struck Z, the symbol for the integers. Lattice
cryptography (ML-KEM, ML-DSA) is built on integer lattices. The gap in the
doubled diagonal is a pane of glass.

Rules every mark follows:
  * a 96 x 96 box, strokes 8 units thick;
  * one angle for every diagonal: a horizontal run of 28 over a height of 52;
  * free stroke ends are cut along that same angle;
  * each mark has exactly one piece of glass (the "pane"), usually the gap
    in a doubled diagonal.

Output is plain SVG (gradients and opacity only: no filters, no clip paths)
so QtSvg and librsvg render it the same way.
"""
import argparse
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DESKTOP = os.path.dirname(HERE)

K = 28.0 / 52.0          # horizontal run per unit of height, for every diagonal
STROKE = 8.0

INK = "#e8f3fb"          # marks on dark backgrounds
NAVY = "#0b2a44"         # marks on light backgrounds
BLUE = "#1a74b8"
PANE = "url(#pane)"      # the glass gradient, see pane_defs()


# ----------------------------------------------------------------- drawing
def poly(points, fill, opacity=None):
    pts = " ".join("%.2f,%.2f" % p for p in points)
    extra = "" if opacity is None else ' fill-opacity="%s"' % opacity
    return '<polygon points="%s" fill="%s"%s/>' % (pts, fill, extra)


def rect(x, y, w, h, fill, rx=0, opacity=None):
    extra = "" if opacity is None else ' fill-opacity="%s"' % opacity
    r = ' rx="%s"' % rx if rx else ""
    return '<rect x="%s" y="%s" width="%s" height="%s"%s fill="%s"%s/>' % (x, y, w, h, r, fill, extra)


def frame(x, y, w, h, ink, rx=4, width=STROKE):
    """Outlined rectangle. x, y, w, h describe the centre line of the stroke."""
    return ('<rect x="%s" y="%s" width="%s" height="%s" rx="%s" fill="none" stroke="%s" stroke-width="%s"/>'
            % (x, y, w, h, rx, ink, width))


def ring(cx, cy, r, ink, width=STROKE, dash=None):
    d = ' stroke-dasharray="%s"' % dash if dash else ""
    return '<circle cx="%s" cy="%s" r="%s" fill="none" stroke="%s" stroke-width="%s"%s/>' % (cx, cy, r, ink, width, d)


def path(d, ink, width=STROKE):
    return '<path d="%s" fill="none" stroke="%s" stroke-width="%s"/>' % (d, ink, width)


def diag(x, y0, y1, w, lean=1):
    """A sheared stroke as four points. (x, y0) is its top-left corner.

    lean=1 leans like "/" (the Z diagonal), lean=-1 like a backslash.
    """
    dx = K * (y1 - y0) * lean
    return [(x, y0), (x + w, y0), (x + w - dx, y1), (x - dx, y1)]


def band(x, y0, y1, ink_w, pane_w, lean, ink, pane, op):
    """The signature: two parallel strokes with a pane of glass between them."""
    return (poly(diag(x, y0, y1, ink_w, lean), ink)
            + poly(diag(x + ink_w + pane_w, y0, y1, ink_w, lean), ink)
            + poly(diag(x + ink_w, y0, y1, pane_w, lean), pane, op))


def bar(x0, x1, y, ink, cut_left=False, cut_right=False, h=STROKE):
    """Horizontal stroke whose ends can be cut along the system angle."""
    c = K * h
    return poly([(x0 + (c if cut_left else 0), y), (x1, y), (x1 - (c if cut_right else 0), y + h), (x0, y + h)], ink)


# ------------------------------------------------------------- core marks
def mark_z(ink, pane, op=None):
    """The Zernel mark."""
    top, bot = 22.0, 74.0
    out = bar(20, 76, top, ink, cut_left=True, cut_right=True)
    out += bar(20, 76, bot - STROKE, ink, cut_left=True, cut_right=True)
    out += poly(diag(67, top, bot, 9), ink) + poly(diag(48, top, bot, 9), ink)
    out += poly(diag(57 - K * STROKE, top + STROKE, bot - STROKE, 10), pane, op)
    return out


def mark_n(ink, pane, op=None):
    """Double-struck N: the natural numbers. NXPU."""
    out = rect(20, 22, 8, 52, ink) + rect(68, 22, 8, 52, ink)
    out += poly(diag(20, 22, 74, 9, -1), ink) + poly(diag(39, 22, 74, 9, -1), ink)
    out += poly(diag(29, 22, 74, 10, -1), pane, op)
    return out


def mark_q(ink, pane, op=None):
    """Double-struck Q: the rationals. The Quanta hardware line."""
    out = ring(46, 44, 22, ink)
    out += band(44, 48, 78, 8, 9, -1, ink, pane, op)
    return out


# ---------------------------------------------------------------- wordmark
# ZERNEL in custom lettering: capitals drawn with the mark's own rules, so
# no font is involved. The Z is the mark itself. Letters sit on y 22..74.
def _letter_e(x, ink):
    return (rect(x, 22, 8, 52, ink) + bar(x, x + 34, 22, ink, cut_right=True)
            + bar(x, x + 27, 44, ink, cut_right=True) + bar(x, x + 34, 66, ink, cut_right=True)), 34.0


def _letter_r(x, ink):
    bowl = path("M%s 26 H%s a11 11 0 0 1 0 22 H%s" % (x + 4, x + 24, x + 4), ink)
    return rect(x, 22, 8, 52, ink) + bowl + poly(diag(x + 19, 52, 74, 9.5, -1), ink), 40.4


def _letter_n(x, ink):
    return (rect(x, 22, 8, 52, ink) + rect(x + 29.2, 22, 8, 52, ink)
            + poly(diag(x, 22, 74, 9.2, -1), ink)), 37.2


def _letter_l(x, ink):
    return rect(x, 22, 8, 52, ink) + bar(x, x + 31, 66, ink, cut_right=True), 31.0


# letter, space after it
_WORD = ((_letter_e, 11), (_letter_r, 9), (_letter_n, 11), (_letter_e, 11), (_letter_l, 0))
WORDMARK_WIDTH = 56 + 11 + sum(fn(0, "")[1] + gap for fn, gap in _WORD)


def wordmark(ink, pane, op=None):
    """The Zernel wordmark, WORDMARK_WIDTH wide, starting at x = 0."""
    out = '<g transform="translate(-20 0)">%s</g>' % mark_z(ink, pane, op)
    x = 56 + 11
    for fn, gap in _WORD:
        letter, width = fn(x, ink)
        out += letter
        x += width + gap
    return out


def wordmark_svg(body, defs="", comment=""):
    """A wordmark file: cropped to the lettering with an 8-unit margin."""
    head = '<?xml version="1.0" encoding="UTF-8"?>\n'
    head += "<!--\n  %s\n  Copyright (C) 2026 Dyber, Inc. Original artwork.\n  Generated by zernel-desktop/brand/build_marks.py. Edit the script, not this file.\n-->\n" % comment
    d = "<defs>%s</defs>" % defs if defs else ""
    w, h = WORDMARK_WIDTH + 16, 68
    return ('%s<svg xmlns="http://www.w3.org/2000/svg" width="%.1f" height="%d" viewBox="-8 14 %.1f %d">%s%s</svg>\n'
            % (head, w, h, w, h, d, body))


# -------------------------------------------------------------- app glyphs
def g_readiness(ink, pane, op=None):
    """Quantum Readiness Center: a check whose long arm is glass."""
    short = diag(14, 48, 72, 10, -1)
    x = short[3][0] + K * 48
    return poly(short, ink) + band(x, 24, 72, 10, 9, 1, ink, pane, op)


def g_inventory(ink, pane, op=None):
    """Crypto Inventory: a list under a lens; the handle is glass."""
    out = ""
    for y, w in ((22, 16), (38, 10), (54, 16)):
        out += bar(10, 10 + w, y, ink, cut_right=True)
    out += ring(52, 40, 18, ink)
    out += band(58, 57, 77, 7, 7, -1, ink, pane, op)
    return out


def g_key(ink, pane, op=None):
    """Key Vault: a key whose bit is glass."""
    out = ring(28, 42, 13, ink)
    out += bar(41, 86, 38, ink, cut_right=True)
    out += band(58, 46, 64, 7, 8, 1, ink, pane, op)
    return out


def _pins(ink, x, y, w, h, sides="tblr", n=(36, 60), long=11, wide=8):
    out = ""
    for c in n:
        if "t" in sides:
            out += rect(c - wide / 2.0, y - STROKE / 2.0 - long, wide, long, ink)
        if "b" in sides:
            out += rect(c - wide / 2.0, y + h + STROKE / 2.0, wide, long, ink)
        if "l" in sides:
            out += rect(x - STROKE / 2.0 - long, c - wide / 2.0, long, wide, ink)
        if "r" in sides:
            out += rect(x + w + STROKE / 2.0, c - wide / 2.0, long, wide, ink)
    return out


def g_hardware(ink, pane, op=None):
    """Dyber Hardware Manager: a chip with a pane of glass on its die."""
    out = frame(26, 26, 44, 44, ink) + _pins(ink, 26, 26, 44, 44)
    out += band(47.5, 30, 66, 6, 6, 1, ink, pane, op)
    return out


def g_mlstudio(ink, pane, op=None):
    """Zernel ML Studio: a chart of leaning columns, the middle one glass."""
    out = rect(12, 16, 8, 64, ink) + rect(12, 72, 74, 8, ink)
    for x, h, glass in ((26, 16, False), (40, 28, True), (54, 40, False)):
        pts = diag(x + K * h, 72 - h, 72, 10)
        out += poly(pts, pane if glass else ink, op if glass else None)
    return out


def g_virt(ink, pane, op=None):
    """QuantaVirt Manager: a machine inside a machine; the guest is glass."""
    out = frame(14, 18, 54, 40, ink)
    out += rect(42, 42, 44, 36, pane, rx=4, opacity=op)
    out += frame(46, 46, 36, 28, ink)
    return out


def g_terminal(ink, pane, op=None):
    """Zernel Terminal: a prompt; the cursor is glass."""
    upper = diag(16, 22, 46, 11, -1)
    lower = diag(upper[3][0], 46, 70, 11, 1)
    return poly(upper, ink) + poly(lower, ink) + rect(48, 54, 32, 16, pane, opacity=op)


def g_store(ink, pane, op=None):
    """Zernel Store: a bag."""
    out = path("M24 38 H72 L79 80 H17 Z", ink)
    out += path("M36 38 V32 a12 12 0 0 1 24 0 V38", ink)
    out += band(49, 44, 74, 6, 6, 1, ink, pane, op)
    return out


def g_vpn(ink, pane, op=None):
    """DyberVPN: a tunnel; the lane through it is glass."""
    out = path("M18 84 V46 a30 30 0 0 1 60 0 V84", ink)
    out += band(51, 46, 84, 6, 6, 1, ink, pane, op)
    return out


# --------------------------------------------------------- hardware glyphs
def h_quac(ink, pane, op=None):
    """QUAC 100: an accelerator card with its edge connector."""
    out = frame(14, 22, 68, 36, ink)
    for x in (22, 34, 46, 64):
        out += rect(x, 62, 8, 14, ink)
    out += band(56, 26, 54, 6, 6, 1, ink, pane, op)
    return out


def h_tpm(ink, pane, op=None):
    """QuantaTPM: a chip that is also a lock."""
    out = frame(26, 42, 44, 38, ink)
    out += path("M36 42 V30 a12 12 0 0 1 24 0 V42", ink)
    out += _pins(ink, 26, 42, 44, 38, sides="lr", n=(53, 69), long=10, wide=7)
    out += band(50, 46, 76, 6, 6, 1, ink, pane, op)
    return out


def h_se(ink, pane, op=None):
    """QuantaSE: a secure element, a small card with a cut corner."""
    out = '<path d="M26 18 H58 L72 34 V78 H26 Z" fill="none" stroke="%s" stroke-width="%s" stroke-linejoin="round"/>' % (ink, STROKE)
    out += band(48, 44, 70, 6, 6, 1, ink, pane, op)
    return out


def h_qrng(ink, pane, op=None):
    """QRNG: a ring broken into uneven runs, like raw entropy."""
    out = ring(48, 48, 30, ink, dash="27 7 9 7 35 8 15 7 6 7 31 9 13 7.5")
    out += band(47.6, 32, 64, 6, 6, 1, ink, pane, op)
    return out


def h_nxpu(ink, pane, op=None):
    """NXPU: six tiles, one of them lit."""
    out = ""
    w, h, gap = 15.0, 18.0, 6.0
    for row, y in enumerate((27.0, 51.0)):
        for col in range(3):
            x = 8 + col * (w + 5) + K * (69 - y)
            glass = (row == 0 and col == 2)
            out += poly(diag(x, y, y + h, w), pane if glass else ink, op if glass else None)
    return out


# ---------------------------------------------------------- edition badges
def _corner(kind, ink, pane, op):
    if kind == "community":      # a circle of people: an open ring
        return ring(74, 74, 11, ink, width=6)
    if kind == "workstation":    # a screen on a stand
        return frame(61, 61, 26, 17, ink, rx=2, width=6) + rect(66, 84, 16, 6, ink)
    if kind == "server":         # one machine
        return frame(61, 66, 26, 16, ink, rx=2, width=6)
    if kind == "datacenter":     # many machines
        return rect(58, 58, 32, 7, ink) + rect(58, 70.5, 32, 7, ink) + rect(58, 83, 32, 7, ink)
    if kind == "headless":       # a prompt and nothing else
        upper = diag(58, 60, 74, 7, -1)
        lower = diag(upper[3][0], 74, 88, 7, 1)
        return poly(upper, ink) + poly(lower, ink) + rect(76, 81, 14, 7, ink)
    raise ValueError(kind)


def edition(kind, ink, pane, op=None, ground="#0a2440"):
    """Edition badge: the Zernel mark, with the edition's sign on a disc at its corner.

    The pane takes the edition's colour. `ground` is the colour behind the
    badge; the disc is filled with it so the sign reads clearly over the mark.
    """
    out = '<g transform="translate(4.8 2.8) scale(0.86)">%s</g>' % mark_z(ink, pane, op)
    out += '<circle cx="74" cy="74" r="20" fill="%s"/>' % ground
    out += '<circle cx="74" cy="74" r="18.5" fill="none" stroke="%s" stroke-width="2.5"/>' % pane
    out += '<g transform="translate(74 74) scale(0.6) translate(-74 -74)">%s</g>' % _corner(kind, ink, pane, op)
    return out


# ------------------------------------------------------------------ files
def pane_defs(a="#6ed7ff", b="#1ec8aa"):
    return ('<linearGradient id="pane" x1="0" y1="0" x2="1" y2="1">'
            '<stop offset="0" stop-color="%s"/><stop offset="1" stop-color="%s"/></linearGradient>' % (a, b))


def mix(color, other, t):
    c = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    o = [int(other[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(int(round(c[i] + (o[i] - c[i]) * t)) for i in range(3))


def svg(body, defs="", size=96, comment=""):
    head = '<?xml version="1.0" encoding="UTF-8"?>\n'
    head += "<!--\n  %s\n  Copyright (C) 2026 Dyber, Inc. Original artwork.\n  Generated by zernel-desktop/brand/build_marks.py. Edit the script, not this file.\n-->\n" % comment
    d = "<defs>%s</defs>" % defs if defs else ""
    return '%s<svg xmlns="http://www.w3.org/2000/svg" width="%s" height="%s" viewBox="0 0 %s %s">%s%s</svg>\n' % (head, size, size, size, size, d, body)


def tile_body(glyph_svg, color):
    """A glass app tile: colour, soft gloss on the top half, bright rim."""
    return ('<rect x="6" y="6" width="84" height="84" rx="19" fill="url(#tile)"/>'
            '<rect x="6" y="6" width="84" height="84" rx="19" fill="url(#gloss)"/>'
            '<g transform="translate(48 48) scale(0.72) translate(-48 -48)">%s</g>'
            '<rect x="6.75" y="6.75" width="82.5" height="82.5" rx="18.25" fill="none" stroke="#ffffff" stroke-opacity="0.45" stroke-width="1.5"/>'
            % glyph_svg)


def tile_defs(color):
    return ('<linearGradient id="tile" x1="0" y1="0" x2="0" y2="1">'
            '<stop offset="0" stop-color="%s"/><stop offset="0.55" stop-color="%s"/><stop offset="1" stop-color="%s"/></linearGradient>'
            '<linearGradient id="gloss" x1="0" y1="0" x2="0" y2="1">'
            '<stop offset="0" stop-color="#ffffff" stop-opacity="0.34"/><stop offset="0.5" stop-color="#ffffff" stop-opacity="0.06"/>'
            '<stop offset="0.5" stop-color="#ffffff" stop-opacity="0"/></linearGradient>'
            % (mix(color, "#ffffff", 0.3), color, mix(color, "#000000", 0.28)))


ORB_DEFS = (
    '<radialGradient id="halo" gradientUnits="userSpaceOnUse" cx="32" cy="32" r="32">'
    '<stop offset="0.86" stop-color="#33c9ff" stop-opacity="0.6"/><stop offset="1" stop-color="#33c9ff" stop-opacity="0"/></radialGradient>'
    '<radialGradient id="body" gradientUnits="userSpaceOnUse" cx="32" cy="48" r="58">'
    '<stop offset="0" stop-color="#33c9ff"/><stop offset="0.72" stop-color="#0a3d66"/></radialGradient>'
    '<radialGradient id="shade" gradientUnits="userSpaceOnUse" cx="32" cy="23" r="40">'
    '<stop offset="0.62" stop-color="#000000" stop-opacity="0"/><stop offset="1" stop-color="#000000" stop-opacity="0.45"/></radialGradient>'
    '<radialGradient id="gloss" gradientUnits="userSpaceOnUse" cx="0" cy="0" r="1" gradientTransform="translate(32 15) scale(39 23)">'
    '<stop offset="0" stop-color="#ffffff" stop-opacity="0.7"/><stop offset="1" stop-color="#ffffff" stop-opacity="0"/></radialGradient>'
)


def orb_body(mark_svg):
    """The launcher orb (64 box): glass ball, mark inside, gloss over the top."""
    return ('<circle cx="32" cy="32" r="32" fill="url(#halo)"/>'
            '<circle cx="32" cy="32" r="29" fill="url(#body)"/>'
            '<circle cx="32" cy="32" r="29" fill="url(#shade)"/>'
            '<g transform="translate(11.8 12.3) scale(0.42)">%s</g>'
            '<circle cx="32" cy="32" r="29" fill="url(#gloss)"/>'
            '<circle cx="32" cy="32" r="28.5" fill="none" stroke="#ffffff" stroke-opacity="0.7" stroke-width="1"/>'
            % mark_svg)


# name, glyph, tile colour (design/tokens.json appIcons), title
APPS = [
    ("zernel-readiness-center", g_readiness, "#1fa58f", "Quantum Readiness Center"),
    ("zernel-crypto-inventory", g_inventory, "#e07a1f", "Crypto Inventory"),
    ("zernel-key-vault", g_key, "#c8402f", "Key Vault"),
    ("dyber-hardware-manager", g_hardware, "#2a5d8f", "Dyber Hardware Manager"),
    ("zernel-ml-studio", g_mlstudio, "#0f8a5f", "Zernel ML Studio"),
    ("quantavirt-manager", g_virt, "#6a5be0", "QuantaVirt Manager"),
    ("zernel-terminal", g_terminal, "#1d2733", "Zernel Terminal"),
    ("zernel-store", g_store, "#1a74b8", "Zernel Store"),
    ("dybervpn", g_vpn, "#1a74b8", "DyberVPN"),
]

HARDWARE = [
    ("dyber-quac100", h_quac, "QUAC 100"),
    ("dyber-quantatpm", h_tpm, "QuantaTPM"),
    ("dyber-quantase", h_se, "QuantaSE"),
    ("dyber-qrng", h_qrng, "QRNG"),
    ("dyber-nxpu", h_nxpu, "NXPU"),
]

# name, pane gradient, title
EDITIONS = [
    ("community", ("#8ff0d6", "#2fd6a8"), "Community"),
    ("workstation", ("#6ed7ff", "#1ec8aa"), "Workstation"),
    ("server", ("#b9d9f2", "#7fb8e6"), "Server"),
    ("datacenter", ("#7fb8e6", "#6a5be0"), "Server Datacenter"),
    ("headless", ("#ffd78a", "#ffb347"), "Headless"),
]


def boot_splash():
    """Boot menu background (640 x 480; live-build also renders it at 800 x 600).

    live-build fills in @VERSION@ and @ARCHITECTURE@. The lower half stays
    plain: the boot menu is drawn there.
    """
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            "<!--\n  Zernel boot menu background.\n  Copyright (C) 2026 Dyber, Inc. Original artwork.\n"
            "  Generated by zernel-desktop/brand/build_marks.py. Edit the script, not this file.\n-->\n"
            '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="480" viewBox="0 0 640 480">'
            "<defs>"
            '<linearGradient id="base" gradientUnits="userSpaceOnUse" x1="228" y1="-90" x2="412" y2="570">'
            '<stop offset="0" stop-color="#0d4166"/><stop offset="0.55" stop-color="#062640"/><stop offset="1" stop-color="#03152a"/></linearGradient>'
            '<radialGradient id="glowA" gradientUnits="userSpaceOnUse" cx="0" cy="0" r="1" gradientTransform="translate(141 134) scale(384 240)">'
            '<stop offset="0" stop-color="#6ed7ff" stop-opacity="0.45"/><stop offset="0.7" stop-color="#6ed7ff" stop-opacity="0"/></radialGradient>'
            '<radialGradient id="glowB" gradientUnits="userSpaceOnUse" cx="0" cy="0" r="1" gradientTransform="translate(499 346) scale(352 288)">'
            '<stop offset="0" stop-color="#1ec8aa" stop-opacity="0.3"/><stop offset="0.7" stop-color="#1ec8aa" stop-opacity="0"/></radialGradient>'
            '<pattern id="lattice" width="28" height="48.5" patternUnits="userSpaceOnUse">'
            '<path d="M14 0 L28 8 L28 24 L14 32 L0 24 L0 8 Z M14 32 L14 48.5" fill="none" stroke="#a0e6ff" stroke-opacity="0.07" stroke-width="0.6"/></pattern>'
            + pane_defs() +
            "</defs>"
            '<rect width="640" height="480" fill="url(#base)"/>'
            '<rect width="640" height="480" fill="url(#glowB)"/>'
            '<rect width="640" height="480" fill="url(#glowA)"/>'
            '<rect width="640" height="480" fill="url(#lattice)"/>'
            '<g transform="translate(48 30) scale(0.82)">' + wordmark(INK, PANE) + "</g>"
            '<text x="49" y="116" font-family="Selawik, DejaVu Sans, sans-serif" font-size="14" fill="#8fb3cc">powered by Dyber</text>'
            # top right: the bottom rows belong to the boot menu's own hint line
            '<text x="600" y="60" font-family="Selawik, DejaVu Sans, sans-serif" font-size="11" fill="#8fb3cc" text-anchor="end">Version @VERSION@ (@ARCHITECTURE@)</text>'
            "</svg>\n")


def write(rel, content):
    full = os.path.join(DESKTOP, rel)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)


def build():
    write("brand/mark/zernel-mark.svg",
          svg(mark_z(INK, PANE), pane_defs(), comment="Zernel mark, for dark backgrounds."))
    write("brand/mark/zernel-mark-on-light.svg",
          svg(mark_z(NAVY, BLUE, 0.85), comment="Zernel mark, for light backgrounds."))
    write("brand/mark/zernel-mark-mono.svg",
          svg(mark_z("currentColor", "currentColor", 0.4), comment="Zernel mark, one colour (uses currentColor)."))
    write("brand/mark/zernel-wordmark.svg",
          wordmark_svg(wordmark(INK, PANE), pane_defs(), comment="Zernel wordmark, for dark backgrounds."))
    write("brand/mark/zernel-wordmark-on-light.svg",
          wordmark_svg(wordmark(NAVY, BLUE, 0.85), comment="Zernel wordmark, for light backgrounds."))
    write("brand/mark/zernel-wordmark-mono.svg",
          wordmark_svg(wordmark("currentColor", "currentColor", 0.4), comment="Zernel wordmark, one colour (uses currentColor)."))
    write("brand/mark/nxpu-mark.svg",
          svg(mark_n(INK, PANE), pane_defs(), comment="NXPU line mark: double-struck N."))
    write("brand/mark/quanta-mark.svg",
          svg(mark_q(INK, PANE), pane_defs(), comment="Quanta hardware line mark: double-struck Q."))
    orb = svg(orb_body(mark_z("#ffffff", "#ffffff", 0.4)), ORB_DEFS, size=64,
              comment="Zernel orb: the Zernel mark in a glass ball. Used for the launcher and as the system logo.")
    write("themes/icons/zernel-launcher.svg", orb)
    # The icon named by LOGO= in /etc/os-release (About this System).
    write("themes/icons/zernel.svg", orb)
    # Login splash and boot menu use the mark too.
    write("themes/lookandfeel/org.dyber.zernel.lattice/contents/splash/images/zernel-mark.svg",
          svg(mark_z(INK, PANE), pane_defs(), comment="Zernel mark, for the login splash."))
    write("../distro/iso/bootloaders/splash.svg", boot_splash())
    for name, glyph, color, title in APPS:
        write("themes/icons/apps/%s.svg" % name,
              svg(tile_body(glyph("#ffffff", "#ffffff", 0.42), color), tile_defs(color), comment="%s app icon." % title))
    # ML Studio is an extension of a code editor. The editor draws the icon
    # of its side bar from the shape alone, in its own colour.
    write("apps/ml-studio/extension/media/ml-studio.svg",
          svg(g_mlstudio("currentColor", "currentColor", 0.42),
              comment="Zernel ML Studio glyph, one colour, for the side bar of the editor."))
    # The editor's window and its About box show a picture of their own,
    # not a theme icon: the app icon again, which the ML Studio package
    # turns into the PNG the editor reads when it is built.
    for name, glyph, color, title in APPS:
        if name == "zernel-ml-studio":
            write("apps/ml-studio/lib/zernel-ml-studio.svg",
                  svg(tile_body(glyph("#ffffff", "#ffffff", 0.42), color), tile_defs(color),
                      comment="%s app icon, for the window and the About box of the editor." % title))
    # The faint picture in an empty editor, where VSCodium shows its own:
    # the same grey and strength as VSCodium's, for each kind of theme.
    for variant, grey, strength in (("light", "#B2B2B2", "0.1"), ("dark", "#B2B2B2", "0.3"),
                                    ("hcLight", "#B2B2B2", "1"), ("hcDark", "#3C3C3C", "1")):
        write("apps/ml-studio/lib/letterpress/letterpress-%s.svg" % variant,
              svg('<g opacity="%s">%s</g>' % (strength, g_mlstudio(grey, grey, 0.42)),
                  comment="Zernel ML Studio glyph for an empty editor, %s themes." % variant))
    for name, glyph, title in HARDWARE:
        write("themes/icons/devices/%s.svg" % name,
              svg(glyph(INK, PANE), pane_defs(), comment="%s hardware mark, for dark backgrounds." % title))
    for name, (a, b), title in EDITIONS:
        write("brand/editions/zernel-%s.svg" % name,
              svg(edition(name, INK, PANE), pane_defs(a, b), comment="Zernel %s edition badge, for dark backgrounds." % title))


# ------------------------------------------------------------ review sheet
def sheet(out_path):
    """One page showing the whole family, for review. Not shipped."""
    bg, muted, accent = "#06182b", "#8fb3cc", "#33c9ff"
    p = ['<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="1180" viewBox="0 0 1600 1180">',
         "<defs>%s%s" % (pane_defs(), ORB_DEFS.replace('id="', 'id="o-').replace("url(#", "url(#o-")),
         '<linearGradient id="card" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#103555"/><stop offset="1" stop-color="#081f36"/></linearGradient>']
    for name, (a, b), _ in EDITIONS:
        p.append(pane_defs(a, b).replace('id="pane"', 'id="pane-%s"' % name))
    for name, _, color, _ in APPS:
        p.append(tile_defs(color).replace('id="tile"', 'id="tile-%s"' % name).replace('id="gloss"', 'id="gloss-%s"' % name))
    p.append("</defs>")
    p.append('<rect width="1600" height="1180" fill="%s"/>' % bg)

    def text(x, y, s, size=16, fill=INK, weight="400", anchor="start", spacing=0, family="Selawik"):
        return ('<text x="%s" y="%s" font-family="%s" font-size="%s" font-weight="%s" fill="%s" text-anchor="%s" letter-spacing="%s">%s</text>'
                % (x, y, family, size, weight, fill, anchor, spacing, s))

    def at(x, y, size, body, box=96.0):
        return '<g transform="translate(%s %s) scale(%s)">%s</g>' % (x, y, size / box, body)

    def card(x, y, size, body):
        return ('<rect x="%s" y="%s" width="%s" height="%s" rx="%s" fill="url(#card)" stroke="#ffffff" stroke-opacity="0.2"/>'
                % (x, y, size, size, size * 0.14)) + at(x, y, size, body)

    def label(x, y, s):
        return text(x, y, s, size=13, fill=muted, anchor="middle")

    p.append(text(60, 70, "Zernel: The Integers", size=40, weight="300"))
    p.append(text(60, 102, "One construction for every mark: 8-unit strokes, one diagonal angle, one pane of glass.", size=17, fill=muted))

    # core
    p.append(text(60, 150, "CORE MARK", size=13, fill=accent, weight="700", spacing=1.5))
    p.append(card(60, 166, 200, mark_z(INK, PANE)))
    p.append('<rect x="280" y="166" width="96" height="96" rx="13" fill="#eef5fa"/>' + at(280, 166, 96, mark_z(NAVY, BLUE, 0.85)))
    p.append(card(280, 270, 96, mark_z(INK, INK, 0.4)))
    orb = orb_body(mark_z("#ffffff", "#ffffff", 0.4)).replace("url(#", "url(#o-")
    p.append(at(400, 166, 200, orb, box=64.0))
    x = 630
    for s in (64, 48, 32, 22, 16):
        p.append(at(x, 166 + (64 - s) / 2.0, s, orb, box=64.0))
        p.append(label(x + s / 2.0, 252, str(s)))
        x += s + 20
    p.append(label(160, 388, "Mark"))
    p.append(label(328, 388, "On light, one colour"))
    p.append(label(500, 388, "Launcher orb"))
    p.append(text(630, 290, "Product lines share the alphabet:", size=14, fill=muted))
    x = 630
    for body, name in ((mark_z(INK, PANE), "Zernel"), (mark_n(INK, PANE), "NXPU"), (mark_q(INK, PANE), "Quanta")):
        p.append(card(x, 304, 64, body))
        p.append(label(x + 32, 388, name))
        x += 84

    # wordmark and type
    p.append(text(960, 150, "WORDMARK AND TYPE", size=13, fill=accent, weight="700", spacing=1.5))
    p.append('<g transform="translate(960 %s) scale(1.0)">%s</g>' % (166 - 22, wordmark(INK, PANE)))
    p.append('<rect x="1270" y="166" width="240" height="52" rx="8" fill="#eef5fa"/>')
    p.append('<g transform="translate(1284 %s) scale(0.74)">%s</g>' % (192 - 48 * 0.74, wordmark(NAVY, BLUE, 0.85)))
    p.append(text(960, 244, "Custom lettering, drawn with the mark's own strokes and angle", size=13, fill=muted))
    p.append(text(960, 292, "Quantum Readiness Center", size=26, family="'Titillium Web'", weight="600"))
    p.append(text(1290, 292, "Headings: Titillium Web", size=13, fill=muted))
    p.append(text(960, 326, "Scan, plan and migrate to post-quantum cryptography.", size=16))
    p.append(text(1400, 326, "Interface: Selawik", size=13, fill=muted))
    p.append(text(960, 360, "ssh -Q kex | grep mlkem", size=15, family="'B612 Mono'"))
    p.append(text(1210, 360, "Code: B612 Mono", size=13, fill=muted))

    # apps
    p.append(text(60, 440, "APP ICONS", size=13, fill=accent, weight="700", spacing=1.5))
    x = 60
    for name, glyph, color, title in APPS:
        body = tile_body(glyph("#ffffff", "#ffffff", 0.42), color).replace("url(#tile)", "url(#tile-%s)" % name).replace("url(#gloss)", "url(#gloss-%s)" % name)
        p.append(at(x, 456, 128, body))
        p.append(label(x + 64, 604, title.replace("Quantum ", "").replace("Zernel ", "").replace("Dyber ", "")))
        sx = x + 6
        for s in (48, 32, 22):
            p.append(at(sx, 620 + (48 - s) / 2.0, s, body))
            sx += s + 6
        x += 166

    # hardware
    p.append(text(60, 716, "HARDWARE MARKS", size=13, fill=accent, weight="700", spacing=1.5))
    x = 60
    for name, glyph, title in HARDWARE:
        p.append(card(x, 732, 128, glyph(INK, PANE)))
        p.append(label(x + 64, 880, title))
        p.append(at(x + 140, 732, 32, glyph(INK, PANE)))
        p.append(at(x + 146, 772, 22, glyph(INK, PANE)))
        x += 190

    # editions
    p.append(text(60, 934, "EDITION BADGES", size=13, fill=accent, weight="700", spacing=1.5))
    x = 60
    for name, _, title in EDITIONS:
        body = edition(name, INK, "url(#pane-%s)" % name, ground="#0a2743")
        p.append(card(x, 950, 128, body))
        p.append('<g transform="translate(%s %s) scale(0.36)">%s</g>' % (x + 144, 1000 - 48 * 0.36, wordmark(INK, "url(#pane-%s)" % name)))
        p.append(text(x + 144, 1038, title, size=17, family="'Titillium Web'", weight="600"))
        x += 300
    p.append("</svg>")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(p))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sheet", metavar="FILE", help="also write a review sheet (SVG) to FILE")
    args = ap.parse_args()
    build()
    if args.sheet:
        sheet(args.sheet)
