#!/usr/bin/env python3
"""Zernel Glass: the look of Qt widgets, as a Kvantum theme.

Copyright (C) 2026 Dyber, Inc.

Buttons, inputs, tabs, menus, lists, scrollbars and the rest of what a Qt
application draws inside its window. Kvantum is a Qt widget style that
takes its artwork from an SVG file and its sizes and colors from a config
file. This script writes both:

    python3 zernel-desktop/themes/build_kvantum.py [output-dir]

writes (by default)
    themes/kvantum/ZernelGlass/ZernelGlass.svg
    themes/kvantum/ZernelGlass/ZernelGlass.kvconfig

Edit this script, not the generated files.

The look follows the mockups and design/tokens.json: glossy buttons with a
light edge on top (buttonSecondary), a cyan glow on hover and keyboard
focus, blue for what is selected or in progress (buttonPrimary), 5 px
corners, white content on the pale blue of the Lattice Glass color scheme.
Window content stays opaque. Glass is for the window frame and the panels,
which build_glass.py draws.

How Kvantum reads the SVG
-------------------------
It looks objects up by id. A widget with a frame is nine objects: the
interior "NAME-STATE" and eight frame parts "NAME-STATE-top", "-topleft"
and so on, each as large as that side of the frame in the config file.
STATE is normal, focused (the pointer is over it), pressed or toggled.
Kvantum fades the normal state for disabled widgets. Indicators (arrows,
check marks) are single objects.

An object this file does not have is taken from Kvantum's built-in theme,
which is dark. So this file has every object that theme has: see
INVENTORY at the end, which the script checks before it writes anything.
"""
import os
import sys

from build_glass import BLACK, WHITE, Doc, corner_path, grid, piece, rect, shape

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "ZernelGlass"


def C(text):
    text = text.lstrip("#")
    return (int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16))


def hexa(color):
    return "#%02x%02x%02x" % color


# ------------------------------------------------------------------ palette
# From design/tokens.json (themes.aeroLattice) and the Lattice Glass color
# scheme, themes/colorschemes/ZernelAeroLattice.colors. Keep the three in
# step: KDE applications take some colors from the color scheme directly.
WINDOW = C("#e4f2fb")        # content.navPane top, Colors:Window
BASE = C("#ffffff")          # content.background
ALT_BASE = C("#f2f7fb")
TEXT = C("#12212e")          # content.text
MUTED = C("#3f5566")         # content.textMuted
FAINT = C("#8496a4")         # disabled text and marks
LINE = C("#c8d8e4")          # content.border
EDGE = C("#9aa9b5")          # border of a secondary button
INPUT_EDGE = C("#8fb3c9")    # border of an input
ACCENT = C("#33c9ff")        # accent
FOCUS = C("#1e9be0")         # the accent, dark enough to see on white
HOVER_EDGE = C("#3d9fd9")
SELECT = C("#2a8fd6")        # buttonPrimary middle, Colors:Selection
SELECT_EDGE = C("#0b5b96")   # border of a primary button
DANGER = C("#d24a33")        # closeButton middle
TOOLTIP = C("#081626")

# buttonSecondary and buttonPrimary
SECONDARY = [(0, (C("#ffffff"), 1)), (0.5, (C("#eef2f5"), 1)), (1, (C("#dde4ea"), 1))]
SECONDARY_HOVER = [(0, (C("#ffffff"), 1)), (0.5, (C("#e3f3fd"), 1)), (1, (C("#c9e6f9"), 1))]
SECONDARY_PRESSED = [(0, (C("#c3deef"), 1)), (0.5, (C("#d2e8f5"), 1)), (1, (C("#dff0fa"), 1))]
SECONDARY_TOGGLED = [(0, (C("#b9dcf3"), 1)), (0.5, (C("#c6e3f6"), 1)), (1, (C("#d6ebf9"), 1))]
PRIMARY = [(0, (C("#6cc4f5"), 1)), (0.5, (C("#2a8fd6"), 1)), (1, (C("#1a74b8"), 1))]
PRIMARY_HOVER = [(0, (C("#8ad3fa"), 1)), (0.5, (C("#3d9fe2"), 1)), (1, (C("#2283c9"), 1))]
SELECTED = [(0, (C("#4aa9ea"), 1)), (1, (C("#2a8fd6"), 1))]
BAR = [(0, (C("#f4fafe"), 1)), (1, (C("#dcecf7"), 1))]      # tool bars: content.navPane, lighter


# ----------------------------------------------------------------- the sheet
class Sheet(Doc):
    """An SVG document that hands out free space, left to right in rows."""
    WIDTH = 1180

    def __init__(self):
        super().__init__()
        self.x, self.y, self.row = 10, 10, 0
        self.names = set()

    def alloc(self, w, h):
        if self.x + w > self.WIDTH:
            self.x, self.y, self.row = 10, self.y + self.row + 10, 0
        x, y = self.x, self.y
        self.x += w + 10
        self.row = max(self.row, h)
        return x, y

    def height(self):
        return self.y + self.row + 10


def put(doc, name, x, y, w, h, kids):
    """One named object. Its size is w x h whatever is drawn in it."""
    if name in doc.names:
        raise SystemExit("object drawn twice: " + name)
    doc.names.add(name)
    piece(doc, name, x, y, w, h, kids)


def single(doc, name, w, h, draw):
    """A single object of w x h. draw(x, y) returns what is in it."""
    x, y = doc.alloc(w, h)
    put(doc, name, x, y, w, h, draw(x, y))


def rrect(x, y, w, h, r, p):
    if isinstance(p, str):
        fill = 'fill="%s"' % p
    else:
        fill = 'fill="%s" fill-opacity="%s"' % (hexa(p[0]), p[1])
    return '<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" rx="%s" ry="%s" %s/>' % (x, y, w, h, r, r, fill)


def circle(cx, cy, r, p):
    if isinstance(p, str):
        fill = 'fill="%s"' % p
    else:
        fill = 'fill="%s" fill-opacity="%s"' % (hexa(p[0]), p[1])
    return '<circle cx="%.2f" cy="%.2f" r="%s" %s/>' % (cx, cy, r, fill)


def line(d, color, width=1.5):
    return ('<path d="%s" fill="none" stroke="%s" stroke-width="%s" stroke-linecap="round" stroke-linejoin="round"/>'
            % (d, hexa(color), width))


def band(x, y, r, which, inset, width, p):
    """Part of a ring, as a filled shape: the arc of a rounded corner.

    Like corner_arc() with a stroke, but nothing reaches outside the r x r
    box at (x, y). A stroke counts as wider than it is when Qt measures an
    object, and an object that measures larger than its frame part is drawn
    scaled down, with soft seams.
    """
    sx, sy = (-1 if which.endswith("left") else 1), (-1 if which.startswith("top") else 1)
    cx, cy = (x + r if sx < 0 else x), (y + r if sy < 0 else y)
    ro, ri = r - inset, max(r - inset - width, 0)
    sweep = 1 if sx * sy > 0 else 0
    d = "M%.2f %.2f A%s %s 0 0 %d %.2f %.2f L%.2f %.2f A%s %s 0 0 %d %.2f %.2f Z" % (
        cx + sx * ro, cy, ro, ro, sweep, cx, cy + sy * ro, cx, cy + sy * ri, ri, ri, 1 - sweep, cx + sx * ri, cy)
    return shape(d, p)


# ------------------------------------------------------------ frames of nine
def nine(doc, name, f, stops, border=None, shine=None, ring=None, glow=None, square=(), open_sides=(),
         interior=True, cw=24, ch=16):
    """A box as Kvantum's nine objects: `name` and `name-top`, `name-topleft`, ...

    f           thickness of the frame on every side, and the corner radius
    stops       the vertical gradient that fills it. The top row takes the
                first stop, the bottom row the last, the middle row all of it
    border      1 px line around it
    shine       1 px line under the top border (light on a button, dark in an
                input)
    ring        1 px line inside the border on every side (hover and focus)
    glow        2 px line along the top edge (the active tab)
    square      corners that are not rounded
    open_sides  sides without a border
    """
    top_fill, bottom_fill = stops[0][1], stops[-1][1]
    ox, oy = doc.alloc(2 * f + cw + 12, 2 * f + ch + 12)
    g = grid(ox, oy, f, f, f, f, cw, ch)
    inner = f >= 2      # room for a line inside the border
    for which in ("topleft", "topright", "bottomleft", "bottomright"):
        x, y, w, h = g[which]
        top, left = which.startswith("top"), which.endswith("left")
        vside, hside = ("top" if top else "bottom"), ("left" if left else "right")
        fill = top_fill if top else bottom_fill
        if f >= 3 and which not in square:
            kids = [shape(corner_path(x, y, f, which), fill)]
            if ring:
                kids.append(band(x, y, f, which, 1, 1, ring))
            elif shine and top:
                kids.append(band(x, y, f, which, 1, 1, (shine[0], round(shine[1] * 0.6, 3))))
            if border:
                kids.append(band(x, y, f, which, 0, 1, border))
            if glow and top:
                kids.append(band(x, y, f, which, 0, 2, glow))
        else:
            kids = [rect(x, y, w, h, fill)]
            if ring and inner:
                if vside not in open_sides:
                    kids.append(rect(x + (1 if left else 0), y + 1 if top else y + h - 2, w - 1, 1, ring))
                if hside not in open_sides:
                    kids.append(rect(x + 1 if left else x + w - 2, y + (2 if top else 0), 1, h - 2, ring))
            elif shine and top and inner:
                kids.append(rect(x + (1 if left else 0), y + 1, w - 1, 1, shine))
            if border:
                if vside not in open_sides:
                    kids.append(rect(x, y if top else y + h - 1, w, 1, border))
                if hside not in open_sides:
                    kids.append(rect(x if left else x + w - 1, y + (1 if top and vside not in open_sides else 0), 1,
                                     h - (1 if vside not in open_sides else 0), border))
            if glow and top:
                kids.append(rect(x, y, w, 2, glow))
        put(doc, "%s-%s" % (name, which), x, y, w, h, kids)

    x, y, w, h = g["top"]
    kids = [rect(x, y, w, h, top_fill)]
    if inner:
        if ring and "top" not in open_sides:
            kids.append(rect(x, y + 1, w, 1, ring))
        elif shine:
            kids.append(rect(x, y + 1, w, 1, shine))
    if border and "top" not in open_sides:
        kids.append(rect(x, y, w, 1, border))
    if glow:
        kids.append(rect(x, y, w, 2, glow))
    put(doc, name + "-top", x, y, w, h, kids)

    x, y, w, h = g["bottom"]
    kids = [rect(x, y, w, h, bottom_fill)]
    if ring and inner and "bottom" not in open_sides:
        kids.append(rect(x, y + h - 2, w, 1, ring))
    if border and "bottom" not in open_sides:
        kids.append(rect(x, y + h - 1, w, 1, border))
    put(doc, name + "-bottom", x, y, w, h, kids)

    for which in ("left", "right"):
        x, y, w, h = g[which]
        kids = [rect(x, y, w, h, doc.vgrad(stops))]
        if ring and inner and which not in open_sides:
            kids.append(rect(x + 1 if which == "left" else x + w - 2, y, 1, h, ring))
        if border and which not in open_sides:
            kids.append(rect(x if which == "left" else x + w - 1, y, 1, h, border))
        put(doc, "%s-%s" % (name, which), x, y, w, h, kids)

    if interior:
        x, y, w, h = g["center"]
        put(doc, name, x, y, w, h, [rect(x, y, w, h, doc.vgrad(stops))])


def ring_only(doc, name, f, outer, inner):
    """A frame without an interior: the focus ring of a button, 2 px."""
    clear = [(0, (WHITE, 0)), (1, (WHITE, 0))]
    nine(doc, name, f, clear, border=outer, ring=inner, interior=False)


def thin(doc, name, parts, cw=24, ch=16, interior=None):
    """A 1 px frame, each side given its own paint (or None)."""
    ox, oy = doc.alloc(2 + cw + 12, 2 + ch + 12)
    g = grid(ox, oy, 1, 1, 1, 1, cw, ch)
    corner_of = {"topleft": ("top", "left"), "topright": ("top", "right"),
                 "bottomleft": ("bottom", "left"), "bottomright": ("bottom", "right")}
    for which in ("top", "bottom", "left", "right", "topleft", "topright", "bottomleft", "bottomright"):
        x, y, w, h = g[which]
        if which in corner_of:
            a, b = corner_of[which]
            p = parts.get(which, parts.get(a) or parts.get(b))
        else:
            p = parts.get(which)
        put(doc, "%s-%s" % (name, which), x, y, w, h, [rect(x, y, w, h, p)] if p else [])
    if interior is not None:
        x, y, w, h = g["center"]
        put(doc, name, x, y, w, h, [rect(x, y, w, h, interior)])


def fade(alpha):
    return [(0, (BLACK, alpha)), (0.5, (BLACK, round(alpha * 0.3, 3))), (1, (BLACK, 0))]


def popup(doc, name, f, depth, stops, border, strength):
    """A menu or tooltip: its frame, and the same frame with a soft shadow.

    Kvantum draws name-shadow-* when the desktop composites, which is how a
    popup gets round corners and a shadow, and name-normal-* when it does
    not. A shadow part holds the shadow (depth) and the frame (f) side by
    side. The four hints say how much of each part is shadow.
    """
    nine(doc, name + "-normal", f, stops, border=border)
    top_fill, bottom_fill = stops[0][1], stops[-1][1]
    s = depth + f
    ox, oy = doc.alloc(2 * s + 36, 2 * s + 28)
    g = grid(ox, oy, s, s, s, s, 24, 16)
    out = fade(strength)
    back = [(1 - o, p) for o, p in reversed(out)]

    x, y, w, h = g["top"]
    put(doc, name + "-shadow-top", x, y, w, h, [
        rect(x, y, w, depth, doc.vgrad(back)), rect(x, y + depth, w, f, top_fill), rect(x, y + depth, w, 1, border)])
    x, y, w, h = g["bottom"]
    put(doc, name + "-shadow-bottom", x, y, w, h, [
        rect(x, y + f, w, depth, doc.vgrad(out)), rect(x, y, w, f, bottom_fill), rect(x, y + f - 1, w, 1, border)])
    x, y, w, h = g["left"]
    put(doc, name + "-shadow-left", x, y, w, h, [
        rect(x, y, depth, h, doc.hgrad(back)), rect(x + depth, y, f, h, doc.vgrad(stops)), rect(x + depth, y, 1, h, border)])
    x, y, w, h = g["right"]
    put(doc, name + "-shadow-right", x, y, w, h, [
        rect(x + f, y, depth, h, doc.hgrad(out)), rect(x, y, f, h, doc.vgrad(stops)), rect(x + f - 1, y, 1, h, border)])

    # Corners: the shadow fades along the radius, from the frame's arc outwards.
    spots = {"topleft": (1, 1), "topright": (0, 1), "bottomleft": (1, 0), "bottomright": (0, 0)}
    start = round(f / s, 4)
    radial = [(0, (BLACK, strength)), (start, (BLACK, strength)),
              (round((start + 1) / 2, 4), (BLACK, round(strength * 0.3, 3))), (1, (BLACK, 0))]
    for which, (fx, fy) in spots.items():
        x, y, w, h = g[which]
        bx, by = x + fx * depth, y + fy * depth          # the f x f box of the frame's own corner
        fill = top_fill if which.startswith("top") else bottom_fill
        put(doc, "%s-shadow-%s" % (name, which), x, y, w, h, [
            rect(x, y, w, h, doc.rgrad(x + fx * s, y + fy * s, s, radial)),
            shape(corner_path(bx, by, f, which), fill),
            band(bx, by, f, which, 0, 1, border)])

    for side in ("top", "bottom", "left", "right"):
        w, h = (4, depth) if side in ("top", "bottom") else (depth, 4)
        single(doc, "%s-shadow-hint-%s" % (name, side), w, h, lambda x, y: [])


# ----------------------------------------------------------------- the marks
def arrow(doc, name, direction, color, s=9):
    """A small solid triangle."""
    pts = {"down": ((1.5, 3), (7.5, 3), (4.5, 6.5)), "up": ((1.5, 6), (7.5, 6), (4.5, 2.5)),
           "right": ((3, 1.5), (3, 7.5), (6.5, 4.5)), "left": ((6, 1.5), (6, 7.5), (2.5, 4.5))}[direction]

    def draw(x, y):
        k = s / 9.0
        d = "M%.2f %.2f L%.2f %.2f L%.2f %.2f Z" % tuple(v for px, py in pts for v in (x + px * k, y + py * k))
        return ['<path d="%s" fill="%s" stroke="%s" stroke-width="1" stroke-linejoin="round"/>' % (d, hexa(color), hexa(color))]
    single(doc, name, s, s, draw)


def arrows(doc, prefix, colors, extra=()):
    """prefix-DIRECTION-STATE for every direction and state."""
    for direction in ("up", "down", "left", "right") + tuple(extra):
        for state, color in colors.items():
            shape_of = {"plus": "right", "minus": "down"}.get(direction, direction)   # tree branches: closed, open
            arrow(doc, "%s-%s-%s" % (prefix, direction, state), shape_of, color)


def check_box(doc, name, mark, hot):
    """16 x 16. mark: None, "check" or "dash". hot: the pointer is over it."""
    def draw(x, y):
        on = mark is not None
        kids = [rrect(x, y, 16, 16, 3.5, ((SELECT_EDGE if on else (FOCUS if hot else C("#7f96a8"))), 1))]
        if on:
            fill = doc.vgrad(PRIMARY_HOVER if hot else PRIMARY, y + 1, y + 15)
        else:
            fill = doc.vgrad([(0, (C("#ffffff"), 1)), (1, (C("#e6edf2"), 1))], y + 1, y + 15)
        if hot:
            kids.append(rrect(x + 1, y + 1, 14, 14, 2.5, (ACCENT, 0.75)))
            kids.append(rrect(x + 2, y + 2, 12, 12, 1.5, fill))
        else:
            kids.append(rrect(x + 1, y + 1, 14, 14, 2.5, fill))
            if on:
                kids.append(rect(x + 3, y + 1, 10, 1, (WHITE, 0.45)))
        if mark == "check":
            kids.append(line("M%.2f %.2f L%.2f %.2f L%.2f %.2f" % (x + 4.2, y + 8.3, x + 7, y + 11, x + 11.9, y + 5.2), WHITE, 2))
        elif mark == "dash":
            kids.append(line("M%.2f %.2f L%.2f %.2f" % (x + 4.5, y + 8, x + 11.5, y + 8), WHITE, 2))
        return kids
    single(doc, name, 16, 16, draw)


def radio(doc, name, on, hot):
    def draw(x, y):
        cx, cy = x + 8, y + 8
        kids = [circle(cx, cy, 8, ((SELECT_EDGE if on else (FOCUS if hot else C("#7f96a8"))), 1))]
        if on:
            fill = doc.vgrad(PRIMARY_HOVER if hot else PRIMARY, y + 1, y + 15)
        else:
            fill = doc.vgrad([(0, (C("#ffffff"), 1)), (1, (C("#e6edf2"), 1))], y + 1, y + 15)
        if hot:
            kids.append(circle(cx, cy, 7, (ACCENT, 0.75)))
            kids.append(circle(cx, cy, 6, fill))
        else:
            kids.append(circle(cx, cy, 7, fill))
        if on:
            kids.append(circle(cx, cy, 3, (WHITE, 1)))
        return kids
    single(doc, name, 16, 16, draw)


def knob(doc, name, edge, stops, ring=None):
    """The round handle of a slider, 16 x 16."""
    def draw(x, y):
        kids = [circle(x + 8, y + 8, 8, (edge, 1))]
        if ring:
            kids.append(circle(x + 8, y + 8, 7, ring))
            kids.append(circle(x + 8, y + 8, 6, doc.vgrad(stops, y + 2, y + 14)))
        else:
            kids.append(circle(x + 8, y + 8, 7, doc.vgrad(stops, y + 1, y + 15)))
        return kids
    single(doc, name, 16, 16, draw)


def glyph(doc, name, kind, color, back=None, s=12):
    """Small line drawings: window buttons inside a window, the close mark of a tab."""
    def draw(x, y):
        kids = []
        if back:
            kids.append(rrect(x, y, s, s, 3, (back, 1)))
        a, b = 3.2, s - 3.2
        if kind == "close":
            kids.append(line("M%.2f %.2f L%.2f %.2f M%.2f %.2f L%.2f %.2f" % (x + a, y + a, x + b, y + b, x + b, y + a, x + a, y + b), color))
        elif kind == "maximize":
            kids.append(line("M%.2f %.2f H%.2f V%.2f H%.2f Z" % (x + a, y + a, x + b, y + b, x + a), color, 1.3))
        elif kind == "restore":
            kids.append(line("M%.2f %.2f H%.2f V%.2f H%.2f Z" % (x + a, y + a + 1.6, x + b - 1.6, y + b, x + a), color, 1.3))
            kids.append(line("M%.2f %.2f V%.2f H%.2f V%.2f" % (x + a + 1.8, y + a + 1.2, y + a, x + b, y + b - 1.8), color, 1.3))
        elif kind == "minimize":
            kids.append(line("M%.2f %.2f H%.2f" % (x + a, y + b, x + b), color))
        elif kind == "shade":
            kids.append(line("M%.2f %.2f L%.2f %.2f L%.2f %.2f" % (x + a, y + 7.4, x + s / 2.0, y + 4.4, x + b, y + 7.4), color))
        elif kind == "menu":
            kids.append(line("M%.2f %.2f L%.2f %.2f L%.2f %.2f" % (x + a, y + 4.6, x + s / 2.0, y + 7.6, x + b, y + 4.6), color))
        return kids
    single(doc, name, s, s, draw)


def dots(doc, name, w, h, spots, color):
    single(doc, name, w, h, lambda x, y: [rect(x + px, y + py, 2, 2, (color, 1)) for px, py in spots])


def nothing(doc, name, w=4, h=4):
    """An object that draws nothing, where the built-in theme would draw something."""
    single(doc, name, w, h, lambda x, y: [])


# ----------------------------------------------------------------- the theme
def build():
    doc = Sheet()

    # Push and tool buttons, combo boxes (PanelButtonCommand, PanelButtonTool, ComboBox)
    nine(doc, "button-normal", 5, SECONDARY, border=(EDGE, 1), shine=(WHITE, 0.9))
    nine(doc, "button-focused", 5, SECONDARY_HOVER, border=(HOVER_EDGE, 1), ring=(ACCENT, 0.45))
    nine(doc, "button-pressed", 5, SECONDARY_PRESSED, border=(C("#2f86c0"), 1), shine=(BLACK, 0.10))
    nine(doc, "button-toggled", 5, SECONDARY_TOGGLED, border=(HOVER_EDGE, 1), shine=(BLACK, 0.08))
    # The default button of a dialog: a blue wash over whatever state is under it. Kvantum has no
    # text color for it, so it cannot be the mockups' solid blue with white text: the label stays dark.
    nine(doc, "button-default", 5, [(0, (C("#6cc4f5"), 0.50)), (0.5, (C("#3d9fe2"), 0.46)), (1, (SELECT, 0.50))],
         border=(C("#1a74b8"), 1), ring=(WHITE, 0.45))
    nothing(doc, "button-default-indicator")
    # Keyboard focus: the accent, as a ring.
    ring_only(doc, "button-focus", 5, (FOCUS, 1), (ACCENT, 0.7))
    for name in ("spin-normal", "spin-focused", "spin-pressed"):
        look = {"spin-normal": (SECONDARY, (EDGE, 1), (WHITE, 0.9), None),
                "spin-focused": (SECONDARY_HOVER, (HOVER_EDGE, 1), None, (ACCENT, 0.45)),
                "spin-pressed": (SECONDARY_PRESSED, (C("#2f86c0"), 1), (BLACK, 0.10), None)}[name]
        nine(doc, name, 5, look[0], border=look[1], shine=look[2], ring=look[3])

    # Inputs (LineEdit, and editable combo and spin boxes)
    white = [(0, (BASE, 1)), (1, (BASE, 1))]
    nine(doc, "lineedit-normal", 5, white, border=(INPUT_EDGE, 1), shine=(BLACK, 0.06))
    nine(doc, "lineedit-focused", 5, white, border=(FOCUS, 1), ring=(ACCENT, 0.6))

    # Check boxes and radio buttons
    for mark, part in ((None, ""), ("check", "-checked"), ("dash", "-tristate")):
        check_box(doc, "checkbox%s-normal" % part, mark, False)
        check_box(doc, "checkbox%s-focused" % part, mark, True)
    for on, part in ((False, ""), (True, "-checked")):
        radio(doc, "radio%s-normal" % part, on, False)
        radio(doc, "radio%s-focused" % part, on, True)

    # Arrows: combo boxes, spin boxes, scroll buttons, sort order, tree branches
    arrows(doc, "arrow", {"normal": MUTED, "focused": C("#1a74b8"), "pressed": SELECT_EDGE, "disabled": C("#a9b8c4")},
           extra=("plus", "minus"))
    # The arrow of a submenu. Kvantum draws the item under the pointer as "focused": white on the selection.
    for direction in ("left", "right"):
        for state, color in {"normal": MUTED, "focused": WHITE, "pressed": WHITE, "disabled": C("#a9b8c4")}.items():
            arrow(doc, "menuitem-%s-%s" % (direction, state), direction, color)

    # Frames around views and text areas (GenericFrame), and the keyboard focus rectangle (Focus)
    frame_line = (C("#b5c7d5"), 1)
    thin(doc, "common-normal", {"top": frame_line, "bottom": frame_line, "left": frame_line, "right": frame_line},
         interior=(WHITE, 0))
    soft = (FOCUS, 0.55)
    thin(doc, "focus", {"top": (FOCUS, 1), "bottom": (FOCUS, 1), "left": (FOCUS, 1), "right": (FOCUS, 1),
                        "topleft": soft, "topright": soft, "bottomleft": soft, "bottomright": soft})

    # Group boxes: a frosted card
    nine(doc, "group-normal", 5, [(0, (WHITE, 0.62)), (1, (WHITE, 0.46))], border=(C("#bccfdc"), 1), shine=(WHITE, 0.8))

    # Tabs. The active tab is the pane's own white, with the accent along its top.
    tab_edge = (C("#b5c7d5"), 1)
    bottom_square = ("bottomleft", "bottomright")
    nine(doc, "tab-normal", 5, [(0, (C("#edf5fa"), 1)), (1, (C("#d9e8f2"), 1))], border=tab_edge, shine=(WHITE, 0.7),
         square=bottom_square, open_sides=("bottom",))
    nine(doc, "tab-focused", 5, [(0, (C("#f8fcff"), 1)), (1, (C("#d5eaf9"), 1))], border=(HOVER_EDGE, 1), ring=(ACCENT, 0.35),
         square=bottom_square, open_sides=("bottom",))
    pane = [(0, (WHITE, 0.95)), (1, (WHITE, 0.62))]
    nine(doc, "tab-toggled", 5, [(0, (C("#ffffff"), 1)), (1, (C("#f4f9fd"), 1))], border=tab_edge, glow=(ACCENT, 1),
         square=bottom_square, open_sides=("bottom",))
    thin(doc, "tabframe-normal", {"top": tab_edge, "bottom": tab_edge, "left": tab_edge, "right": tab_edge},
         interior=doc.vgrad(pane))
    single(doc, "tab-tear", 2, 20, lambda x, y: [rect(x, y, 1, 20, tab_edge)])
    glyph(doc, "tab-close-normal", "close", C("#5c7183"))
    glyph(doc, "tab-close-focused", "close", WHITE, back=DANGER)
    glyph(doc, "tab-close-pressed", "close", WHITE, back=C("#b02b17"))
    glyph(doc, "tab-close-disabled", "close", C("#a9b8c4"))

    # Tool bars and the menu bar: one pale gradient with a line under it
    for bar in ("toolbar-normal", "menubar-normal"):
        thin(doc, bar, {"top": (WHITE, 0.9), "bottom": (C("#bccfdc"), 1), "left": doc.vgrad(BAR), "right": doc.vgrad(BAR),
                        "topleft": (WHITE, 0.9), "topright": (WHITE, 0.9)}, interior=doc.vgrad(BAR))
    dots(doc, "toolbar-handle", 10, 10, ((2, 1), (6, 1), (2, 4), (6, 4), (2, 7), (6, 7)), C("#9fb3c2"))
    single(doc, "toolbar-separator", 10, 20, lambda x, y: [rect(x + 4, y + 3, 1, 14, (C("#b5c7d5"), 1)), rect(x + 5, y + 3, 1, 14, (WHITE, 0.9))])
    glass_item = [(0, (C("#ffffff"), 1)), (1, (C("#dff0fb"), 1))]
    nine(doc, "menubaritem-toggled", 4, glass_item, border=(C("#8cc5e6"), 1))
    nine(doc, "menubaritem-pressed", 4, [(0, (C("#dff0fb"), 1)), (1, (C("#c9e6f9"), 1))], border=(HOVER_EDGE, 1))

    # Menus and tooltips
    popup(doc, "menu", 5, 8, [(0, (C("#ffffff"), 1)), (1, (C("#f4f9fd"), 1))], (C("#9db3c4"), 1), 0.22)
    nine(doc, "menuitem-toggled", 3, SELECTED, border=(C("#1a74b8"), 1), shine=(WHITE, 0.25))
    nine(doc, "menuitem-pressed", 3, [(0, (SELECT, 1)), (1, (C("#1f7fc6"), 1))], border=(SELECT_EDGE, 1))
    single(doc, "menuitem-separator", 24, 7, lambda x, y: [rect(x, y + 3, 24, 1, (C("#d5e2ec"), 1))])
    for state, color in (("normal", C("#9fb3c2")), ("focused", FOCUS)):
        single(doc, "menuitem-tearoff-" + state, 20, 8,
               lambda x, y, color=color: [rect(x + 4, y + 3, 12, 1, (color, 1))])
    popup(doc, "tooltip", 4, 6, [(0, (C("#0c2236"), 0.97)), (1, (C("#061422"), 0.97))], (C("#5c7a94"), 1), 0.26)

    # Lists, trees and tables (ItemView), and their headers
    nine(doc, "itemview-focused", 3, [(0, (SELECT, 0.14)), (1, (SELECT, 0.14))], border=(SELECT, 0.35))
    nine(doc, "itemview-toggled", 3, SELECTED, border=(C("#1a74b8"), 1), shine=(WHITE, 0.22))
    nine(doc, "itemview-pressed", 3, [(0, (SELECT, 1)), (1, (C("#1f7fc6"), 1))], border=(SELECT_EDGE, 1))
    head_line = (LINE, 1)
    heads = {"header-normal": [(0, (C("#f8fbfe"), 1)), (1, (C("#e8f1f8"), 1))],
             "header-focused": [(0, (C("#ffffff"), 1)), (1, (C("#dcedf9"), 1))],
             "header-pressed": [(0, (C("#d7e8f4"), 1)), (1, (C("#e4f0f8"), 1))],
             "header-toggled": [(0, (C("#eaf5fd"), 1)), (1, (C("#d3e8f7"), 1))]}
    for name, stops in heads.items():
        thin(doc, name, {"top": stops[0][1], "bottom": head_line, "left": doc.vgrad(stops), "right": doc.vgrad(stops),
                         "topleft": stops[0][1], "topright": stops[0][1]}, interior=doc.vgrad(stops))
    single(doc, "header-separator", 1, 20, lambda x, y: [rect(x, y + 3, 1, 14, head_line)])

    # Scrollbars: a rounded bar with clear space around it. Drawn for a
    # vertical scrollbar; flat colors, because Kvantum turns it for a
    # horizontal one.
    for state, color in (("normal", (C("#9db1c1"), 0.85)), ("focused", (C("#5aaee0"), 1)), ("pressed", (SELECT, 1))):
        name = "scrollbarslider-" + state
        ox, oy = doc.alloc(12 + 24, 12 + 30)
        g = grid(ox, oy, 6, 6, 6, 6, 4, 10)
        for which in ("topleft", "topright", "bottomleft", "bottomright"):
            x, y, w, h = g[which]
            bx = x + 2 if which.endswith("left") else x
            by = y + 2 if which.startswith("top") else y
            put(doc, "%s-%s" % (name, which), x, y, w, h, [shape(corner_path(bx, by, 4, which), color)])
        for which in ("left", "right"):
            x, y, w, h = g[which]
            put(doc, "%s-%s" % (name, which), x, y, w, h, [rect(x + 2 if which == "left" else x, y, 4, h, color)])
        for which in ("top", "bottom"):
            x, y, w, h = g[which]
            put(doc, "%s-%s" % (name, which), x, y, w, h, [rect(x, y + 2 if which == "top" else y, w, 4, color)])
        x, y, w, h = g["center"]
        put(doc, name, x, y, w, h, [rect(x, y, w, h, color)])
    single(doc, "scrollbargroove-normal", 12, 24, lambda x, y: [rect(x, y, 12, 24, (TEXT, 0.045))])
    for name in ("grip-normal", "grip-focused", "grip-pressed"):
        nothing(doc, name, 13, 13)

    # Sliders: a groove, blue up to the handle, and a round handle
    groove = [(0, (C("#c3d3df"), 1)), (1, (C("#c3d3df"), 1))]
    filled = [(0, (C("#3d9fe2"), 1)), (1, (C("#3d9fe2"), 1))]
    nine(doc, "slider-normal", 3, groove, border=(C("#a3b7c6"), 1))
    nine(doc, "slider-toggled", 3, filled, border=(C("#1a74b8"), 1))
    single(doc, "slider-tick-normal", 5, 1, lambda x, y: [rect(x, y, 5, 1, (C("#8fa3b3"), 1))])
    handle = [(0, (C("#ffffff"), 1)), (1, (C("#d8e1e8"), 1))]
    knob(doc, "slidercursor-normal", C("#7f96a8"), handle)
    knob(doc, "slidercursor-focused", FOCUS, [(0, (C("#ffffff"), 1)), (1, (C("#cfe8f9"), 1))], ring=(ACCENT, 0.75))
    knob(doc, "slidercursor-pressed", SELECT_EDGE, [(0, (C("#bfe0f6"), 1)), (1, (C("#e2f1fb"), 1))])
    knob(doc, "slidercursor-disabled", C("#b3c1cc"), [(0, (C("#f4f7f9"), 1)), (1, (C("#e3e9ee"), 1))])

    # Progress bars: mockup track and a glossy blue bar
    nine(doc, "progress-normal", 4, [(0, (C("#d3dee7"), 1)), (1, (C("#e2eaf0"), 1))], border=(C("#b0c2cf"), 1), shine=(BLACK, 0.05))
    nine(doc, "progress-pattern-normal", 4, [(0, (C("#7fd0f8"), 1)), (0.5, (C("#3d9fe2"), 1)), (1, (SELECT, 1))],
         border=(C("#1a74b8"), 1), shine=(WHITE, 0.5))
    nine(doc, "progress-pattern-disabled", 4, [(0, (C("#c9d5de"), 1)), (1, (C("#b7c5d0"), 1))], border=(C("#a3b3bf"), 1))

    # Dials
    def dial(x, y):
        return [circle(x + 20, y + 20, 17, (C("#7f96a8"), 1)),
                circle(x + 20, y + 20, 16, doc.vgrad([(0, (C("#ffffff"), 1)), (1, (C("#d5dfe7"), 1))], y + 4, y + 36))]
    single(doc, "dial", 40, 40, dial)
    single(doc, "dial-handle", 8, 8, lambda x, y: [circle(x + 4, y + 4, 3, (SELECT, 1)), circle(x + 4, y + 4, 1.2, (WHITE, 0.9))])

    def notches(x, y):
        import math
        kids = []
        for i in range(12):
            t = math.radians(30 * i)
            kids.append(line("M%.2f %.2f L%.2f %.2f" % (x + 20 + 17.8 * math.cos(t), y + 20 + 17.8 * math.sin(t),
                                                       x + 20 + 19.0 * math.cos(t), y + 20 + 19.0 * math.sin(t)), C("#8fa3b3"), 1))
        return kids
    single(doc, "dial-notches", 40, 40, notches)

    # Window parts an application draws itself: docked panels, windows inside a window
    single(doc, "dock-normal", 40, 20, lambda x, y: [rect(x, y, 40, 20, doc.vgrad([(0, (C("#e9f4fb"), 1)), (1, (C("#d3e6f3"), 1))]))])
    single(doc, "titlebar-normal", 40, 20, lambda x, y: [rect(x, y, 40, 20, doc.vgrad([(0, (C("#dfe9f0"), 1)), (1, (C("#c9d8e4"), 1))]))])
    single(doc, "titlebar-focused", 40, 20, lambda x, y: [rect(x, y, 40, 20, doc.vgrad([(0, (C("#c8e8fa"), 1)), (1, (C("#9ccbea"), 1))]))])
    for kind in ("close", "maximize", "minimize", "restore", "shade"):
        hot = DANGER if kind == "close" else C("#1a74b8")
        glyph(doc, "mdi-%s-normal" % kind, kind, MUTED)
        glyph(doc, "mdi-%s-focused" % kind, kind, hot)
        glyph(doc, "mdi-%s-pressed" % kind, kind, C("#8f2a12") if kind == "close" else SELECT_EDGE)
        glyph(doc, "mdi-%s-disabled" % kind, kind, C("#a9b8c4"))
    glyph(doc, "mdi-menu-normal", "menu", MUTED)

    # Handles
    dots(doc, "sizegrip-normal", 13, 13, ((9, 9), (9, 5), (5, 9), (9, 1), (5, 5), (1, 9)), C("#8fa3b3"))
    for state, color in (("normal", C("#9fb3c2")), ("focused", FOCUS), ("pressed", SELECT_EDGE)):
        dots(doc, "splitter-grip-" + state, 7, 16, ((2.5, 3), (2.5, 7), (2.5, 11)), color)

    check(doc)
    return doc


# What Kvantum's built-in (dark) theme draws, by object name without the
# -top, -topleft, ... endings. Every one of them must be in this theme, or
# be replaced by another object in the config file below.
INVENTORY = """
arrow-down-disabled arrow-down-focused arrow-down-normal arrow-down-pressed arrow-left-disabled arrow-left-focused
arrow-left-normal arrow-left-pressed arrow-minus-disabled arrow-minus-focused arrow-minus-normal arrow-minus-pressed
arrow-plus-disabled arrow-plus-focused arrow-plus-normal arrow-plus-pressed arrow-right-disabled arrow-right-focused
arrow-right-normal arrow-right-pressed arrow-up-disabled arrow-up-focused arrow-up-normal arrow-up-pressed
button-default-indicator button-focused button-normal button-pressed button-toggled checkbox-checked-focused
checkbox-checked-normal checkbox-focused checkbox-normal checkbox-tristate-focused checkbox-tristate-normal
common-normal dial dial-handle dial-notches dock-normal focus grip-focused grip-normal grip-pressed group-normal
header-separator itemview-focused itemview-pressed itemview-toggled lineedit-focused lineedit-normal
mdi-close-disabled mdi-close-focused mdi-close-normal mdi-close-pressed mdi-maximize-disabled mdi-maximize-focused
mdi-maximize-normal mdi-maximize-pressed mdi-menu-normal mdi-minimize-disabled mdi-minimize-focused
mdi-minimize-normal mdi-minimize-pressed mdi-restore-disabled mdi-restore-focused mdi-restore-normal
mdi-restore-pressed mdi-shade-disabled mdi-shade-focused mdi-shade-normal mdi-shade-pressed menu-normal menu-shadow
menu-shadow-hint menubaritem-pressed menubaritem-toggled menuitem-pressed menuitem-tearoff-focused
menuitem-tearoff-normal menuitem-toggled progress-normal progress-pattern-disabled progress-pattern-normal
radio-checked-focused radio-checked-normal radio-focused radio-normal scrollbarslider-focused scrollbarslider-normal
scrollbarslider-pressed sizegrip-normal slider-normal slider-tick-normal slider-toggled slidercursor-disabled
slidercursor-focused slidercursor-normal slidercursor-pressed spin-focused spin-normal spin-pressed
splitter-grip-focused splitter-grip-normal splitter-grip-pressed tab-close-disabled tab-close-focused
tab-close-normal tab-close-pressed tab-focused tab-normal tab-tear tab-toggled tabframe-normal titlebar-focused
titlebar-normal toolbar-handle toolbar-normal tooltip-normal tooltip-shadow tooltip-shadow-hint
""".split()

# In the built-in theme the scrollbar groove is drawn with the slider's
# objects and gets two glow marks. This theme gives the groove its own
# object (ScrollbarGroove in the config), so those are not looked for.
REPLACED = ("slider-bottomglow-normal", "slider-topglow-normal")


def check(doc):
    ends = ("-topleft", "-topright", "-bottomleft", "-bottomright", "-top", "-bottom", "-left", "-right")
    bases = set()
    for name in doc.names:
        for end in ends:
            if name.endswith(end):
                name = name[:-len(end)]
                break
        bases.add(name)
    missing = [name for name in INVENTORY if name not in bases and name not in REPLACED]
    if missing:
        raise SystemExit("missing objects, Kvantum would draw its dark ones: " + " ".join(missing))


# ---------------------------------------------------------------- the config
def config():
    text = hexa(TEXT)
    sides = "frame.top=%d\nframe.bottom=%d\nframe.left=%d\nframe.right=%d"
    margins = "text.margin.top=%d\ntext.margin.bottom=%d\ntext.margin.left=%d\ntext.margin.right=%d"
    values = {
        "text": text, "muted": hexa(MUTED), "faint": hexa(FAINT), "window": hexa(WINDOW), "base": hexa(BASE),
        "alt": hexa(ALT_BASE), "line": hexa(LINE), "edge": hexa(EDGE), "select": hexa(SELECT), "tooltip": hexa(TOOLTIP),
        "f5": sides % (5, 5, 5, 5), "f4": sides % (4, 4, 4, 4), "f3": sides % (3, 3, 3, 3), "f2": sides % (2, 2, 2, 2),
        "f1": sides % (1, 1, 1, 1), "f6": sides % (6, 6, 6, 6),
        "m_button": margins % (2, 2, 7, 7), "m_tool": margins % (2, 2, 3, 3), "m_small": margins % (2, 2, 3, 3),
        "m_tab": margins % (3, 3, 9, 9), "m_item": margins % (2, 2, 5, 5), "m_menu": margins % (3, 3, 6, 6),
        "m_head": margins % (4, 4, 6, 6),
    }
    return CONFIG % values


CONFIG = """# Zernel Glass: the look of Qt widgets, for Kvantum.
# Copyright (C) 2026 Dyber, Inc.
# Generated by zernel-desktop/themes/build_kvantum.py. Edit the script, not
# this file. Colors follow the Lattice Glass color scheme.

[%%General]
author=Dyber, Inc.
comment=Zernel Lattice Glass
respect_DE=true
x11drag=menubar_and_primary_toolbar
alt_mnemonic=true
animate_states=false
composite=true
translucent_windows=false
blurring=false
popup_blurring=false
menu_shadow_depth=8
tooltip_shadow_depth=6
menu_separator_height=7
spread_menuitems=false
submenu_overlap=0
left_tabs=true
attach_active_tab=true
joined_inactive_tabs=false
bold_active_tab=false
group_toolbar_buttons=false
toolbar_item_spacing=1
toolbar_interior_spacing=2
toolbar_separator_thickness=10
center_toolbar_handle=true
merge_menubar_with_toolbar=true
menubar_mouse_tracking=true
combo_as_lineedit=true
combo_menu=false
combo_focus_rect=false
inline_spin_indicators=false
vertical_spin_indicators=true
groupbox_top_label=true
button_contents_shift=false
check_size=16
scroll_width=12
scroll_min_extent=36
scroll_arrows=false
scrollbar_in_view=false
transient_scrollbar=false
slider_width=6
slider_handle_width=16
slider_handle_length=16
splitter_width=7
progressbar_thickness=12
spread_progressbar=true
tree_branch_line=false
layout_spacing=6
layout_margin=8
small_icon_size=16
large_icon_size=32
button_icon_size=16
toolbar_icon_size=22
fill_rubberband=false
dark_titlebar=false

[GeneralColors]
window.color=%(window)s
base.color=%(base)s
alt.base.color=%(alt)s
button.color=#eef2f5
light.color=#ffffff
mid.light.color=#f4f8fb
dark.color=%(edge)s
mid.color=%(line)s
highlight.color=%(select)s
inactive.highlight.color=#7fb4dc
tooltip.base.color=%(tooltip)s
text.color=%(text)s
window.text.color=%(text)s
button.text.color=%(text)s
disabled.text.color=%(faint)s
tooltip.text.color=#ffffff
highlight.text.color=#ffffff
link.color=#0b63a8
link.visited.color=#5b4bd6
progress.indicator.text.color=%(text)s

[Hacks]
respect_darkness=false
transparent_ktitle_label=true
transparent_menutitle=true
transparent_dolphin_view=false
kcapacitybar_as_progressbar=true
normal_default_pushbutton=false
iconless_pushbutton=false
iconless_menu=false
no_selection_tint=true
tint_on_mouseover=0

[PanelButtonCommand]
frame=true
frame.element=button
%(f5)s
interior=true
interior.element=button
focusFrame=true
indicator.element=arrow
indicator.size=9
text.normal.color=%(text)s
text.focus.color=#0b2b45
text.press.color=#0b2b45
text.toggle.color=#0b2b45
text.shadow=false
text.margin=true
%(m_button)s
text.iconspacing=5
min_width=72

[PanelButtonTool]
inherits=PanelButtonCommand
%(f4)s
%(m_tool)s
min_width=0

[ComboBox]
inherits=PanelButtonCommand
%(m_small)s
min_width=0

[LineEdit]
inherits=PanelButtonCommand
frame.element=lineedit
interior.element=lineedit
focusFrame=false
%(m_small)s
min_width=0

[IndicatorSpinBox]
inherits=LineEdit
frame.element=spin
interior.element=spin
indicator.element=arrow
indicator.size=9

[DropDownButton]
inherits=PanelButtonCommand
indicator.element=arrow-down

[IndicatorArrow]
indicator.element=arrow
indicator.size=9

[RadioButton]
inherits=PanelButtonCommand
frame=false
interior.element=radio
focusFrame=false
%(m_small)s
min_width=0
min_height=0

[CheckBox]
inherits=PanelButtonCommand
frame=false
interior.element=checkbox
focusFrame=false
%(m_small)s
min_width=0
min_height=0

[Focus]
inherits=PanelButtonCommand
frame=true
frame.element=focus
frame.patternsize=0
%(f1)s
interior=false
focusFrame=false

[GenericFrame]
inherits=PanelButtonCommand
frame=true
frame.element=common
%(f1)s
interior=false
interior.element=common
focusFrame=false

[GroupBox]
inherits=GenericFrame
frame=true
frame.element=group
%(f5)s
interior=true
interior.element=group
text.normal.color=%(text)s
text.bold=true
text.margin=false

[Tab]
inherits=PanelButtonCommand
frame.element=tab
interior.element=tab
indicator.element=tab
indicator.size=12
focusFrame=false
text.normal.color=%(muted)s
text.focus.color=#0b2b45
text.press.color=%(text)s
text.toggle.color=%(text)s
%(m_tab)s
min_width=0

[TabFrame]
inherits=GenericFrame
frame=true
frame.element=tabframe
%(f1)s
interior=true
interior.element=tabframe

[TabBarFrame]
inherits=GenericFrame
frame=false
interior=false

[ToolboxTab]
inherits=PanelButtonCommand
text.normal.color=%(text)s
text.focus.color=#0b2b45
text.press.color=%(text)s

[TreeExpander]
inherits=PanelButtonCommand
frame=false
interior=false
indicator.element=arrow
indicator.size=9

[HeaderSection]
inherits=PanelButtonCommand
frame=true
frame.element=header
%(f1)s
interior=true
interior.element=header
indicator.element=arrow
indicator.size=9
focusFrame=false
text.normal.color=%(muted)s
text.focus.color=%(text)s
text.press.color=%(text)s
text.toggle.color=%(text)s
%(m_head)s
min_width=0

[SizeGrip]
indicator.element=sizegrip

[Toolbar]
inherits=PanelButtonCommand
frame=true
frame.element=toolbar
%(f1)s
interior=true
interior.element=toolbar
indicator.element=toolbar
indicator.size=10
focusFrame=false
text.normal.color=%(text)s
text.focus.color=#0b2b45
text.press.color=#0b2b45
text.toggle.color=#0b2b45
%(m_small)s
min_width=0

[MenuBar]
inherits=PanelButtonCommand
frame=true
frame.element=menubar
%(f1)s
interior=true
interior.element=menubar
focusFrame=false
text.normal.color=%(text)s
%(m_small)s
min_width=0

[MenuBarItem]
inherits=PanelButtonCommand
frame=true
frame.element=menubaritem
%(f4)s
interior=true
interior.element=menubaritem
focusFrame=false
text.normal.color=%(text)s
text.focus.color=#0b2b45
text.press.color=#0b2b45
text.toggle.color=#0b2b45
text.margin.top=1
text.margin.bottom=1
text.margin.left=4
text.margin.right=4
min_width=0

[Menu]
inherits=PanelButtonCommand
frame=true
frame.element=menu
%(f5)s
interior=true
interior.element=menu
focusFrame=false
text.normal.color=%(text)s
min_width=0

[MenuItem]
inherits=PanelButtonCommand
frame=true
frame.element=menuitem
%(f3)s
interior=true
interior.element=menuitem
indicator.element=menuitem
indicator.size=9
focusFrame=false
text.normal.color=%(text)s
text.focus.color=%(text)s
text.press.color=#ffffff
text.toggle.color=#ffffff
%(m_menu)s
min_width=0
min_height=0

[ToolTip]
inherits=GenericFrame
frame=true
frame.element=tooltip
%(f4)s
interior=true
interior.element=tooltip
text.normal.color=#ffffff
text.margin=true
text.margin.top=2
text.margin.bottom=2
text.margin.left=4
text.margin.right=4

[ItemView]
inherits=PanelButtonCommand
frame=true
frame.element=itemview
%(f3)s
interior=true
interior.element=itemview
focusFrame=false
text.normal.color=%(text)s
text.focus.color=%(text)s
text.press.color=#ffffff
text.toggle.color=#ffffff
text.toggle.inactive.color=#ffffff
%(m_item)s
min_width=0
min_height=0

[Scrollbar]
inherits=PanelButtonCommand
indicator.element=arrow
indicator.size=8

[ScrollbarSlider]
inherits=PanelButtonCommand
frame=true
frame.element=scrollbarslider
%(f6)s
interior=true
interior.element=scrollbarslider
indicator.element=grip
indicator.size=13
focusFrame=false

[ScrollbarGroove]
inherits=PanelButtonCommand
frame=false
interior=true
interior.element=scrollbargroove
focusFrame=false

[Slider]
inherits=PanelButtonCommand
frame=true
frame.element=slider
%(f3)s
interior=true
interior.element=slider
focusFrame=false

[SliderCursor]
inherits=PanelButtonCommand
frame=false
interior=true
interior.element=slidercursor

[Progressbar]
inherits=PanelButtonCommand
frame=true
frame.element=progress
%(f4)s
interior=true
interior.element=progress
focusFrame=false
text.normal.color=%(text)s
text.focus.color=%(text)s
text.press.color=%(text)s
text.toggle.color=%(text)s
text.bold=false
text.margin=false
min_width=0

[ProgressbarContents]
inherits=PanelButtonCommand
frame=true
frame.element=progress-pattern
%(f4)s
interior=true
interior.element=progress-pattern
focusFrame=false

[Splitter]
inherits=PanelButtonCommand
frame=false
interior=false
indicator.element=splitter-grip
indicator.size=16
focusFrame=false

[Dock]
inherits=PanelButtonCommand
frame=false
interior=false
focusFrame=false

[DockTitle]
inherits=PanelButtonCommand
frame=false
interior=true
interior.element=dock
focusFrame=false
text.normal.color=%(text)s
text.focus.color=%(text)s
text.bold=true
%(m_small)s
min_width=0

[TitleBar]
inherits=PanelButtonCommand
frame=false
interior=true
interior.element=titlebar
indicator.element=mdi
indicator.size=12
focusFrame=false
text.normal.color=%(muted)s
text.focus.color=%(text)s
text.bold=true
%(m_small)s
min_width=0

[Window]
interior=false
"""


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "kvantum", NAME)
    doc = build()
    doc.write(os.path.join(out, NAME + ".svg"), "Zernel Glass: artwork of the Qt widget style (a Kvantum theme).",
              size=(Sheet.WIDTH, doc.height()), generator="build_kvantum.py")
    with open(os.path.join(out, NAME + ".kvconfig"), "w", encoding="utf-8", newline="\n") as f:
        f.write(config())
    print("%s: %d objects, %d x %d" % (NAME, len(doc.names), Sheet.WIDTH, doc.height()))


if __name__ == "__main__":
    main()
