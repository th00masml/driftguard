"""Generate the pixel-art README assets in this directory.

Run from the repo root:  python assets/readme/build.py

Everything is drawn on a small integer grid and written as per-colour <path>
runs with shape-rendering="crispEdges"; motion is CSS @keyframes with steps()
timing so sprites move in whole pixels. Each scene is written twice, once per
GitHub theme (-dark / -light); icons use mid tones that read on both.
"""

from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parent

PALETTES = {
    "dark": {
        "ink": "#e6edf3", "shade": "#30363d", "steel": "#8b949e", "iron": "#484f58",
        "wood": "#8a5a2b", "blue": "#58a6ff", "deep": "#1f6feb", "green": "#3fb950",
        "moss": "#238636", "red": "#f85149", "amber": "#e3b341",
    },
    "light": {
        "ink": "#1f2328", "shade": "#d0d7de", "steel": "#6e7781", "iron": "#424a53",
        "wood": "#a0612b", "blue": "#0969da", "deep": "#0550ae", "green": "#1a7f37",
        "moss": "#116329", "red": "#cf222e", "amber": "#bf8700",
    },
}

BAYER = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]

FONT5 = {
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01111"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
}

FONT3 = {
    "A": "010101111101101", "B": "110101110101110", "C": "011100100100011",
    "D": "110101101101110", "E": "111100110100111", "F": "111100110100100",
    "G": "011100101101011", "H": "101101111101101", "I": "111010010010111",
    "J": "001001001101010", "K": "101101110101101", "L": "100100100100111",
    "M": "111111101101101", "N": "101111111101101", "O": "010101101101010",
    "P": "110101110100100", "Q": "010101101110011", "R": "110101110101101",
    "S": "011100010001110", "T": "111010010010010", "U": "101101101101111",
    "V": "101101101101010", "W": "101101111111101", "X": "101101010101101",
    "Y": "101101010010010", "Z": "111001010100111", "0": "111101101101111",
    "1": "010110010010111", "2": "110001010100111", "3": "110001010001110",
    "4": "101101111001001", "5": "111100110001110", "6": "011100111101111",
    "7": "111001010010010", "8": "111101111101111", "9": "111101111001110",
    ".": "000000000000010", "/": "001001010100100", "_": "000000000000111",
    "=": "000111000111000", "-": "000000111000000", ">": "100010001010100",
    ":": "000010000010000", "*": "000101010101000", "+": "000010111010000",
    "%": "101001010100101", "?": "111001010000010", "!": "010010010000010",
    " ": "000000000000000",
}


# --------------------------------------------------------------------------- pixels


class Layer:
    """A set of coloured pixels, emitted as one merged <path> per colour."""

    def __init__(self) -> None:
        self.px: dict[tuple[int, int], str] = {}

    def rect(self, x: int, y: int, w: int, h: int, c: str) -> Layer:
        for i in range(w):
            for j in range(h):
                self.px[(x + i, y + j)] = c
        return self

    def dot(self, x: int, y: int, c: str) -> Layer:
        self.px[(x, y)] = c
        return self

    def text3(self, x: int, y: int, s: str, c: str) -> Layer:
        for k, ch in enumerate(s.upper()):
            bits = FONT3[ch]
            for j in range(5):
                for i in range(3):
                    if bits[j * 3 + i] == "1":
                        self.dot(x + 4 * k + i, y + j, c)
        return self

    def text5(self, x: int, y: int, s: str, c: str, scale: int = 1, pitch: int = 6) -> Layer:
        for k, ch in enumerate(s):
            for j, row in enumerate(FONT5[ch]):
                for i, bit in enumerate(row):
                    if bit == "1":
                        self.rect(x + (k * pitch + i) * scale, y + j * scale, scale, scale, c)
        return self

    def ascii(self, x: int, y: int, rows: list[str], cmap: dict[str, str]) -> Layer:
        for j, row in enumerate(rows):
            for i, ch in enumerate(row):
                if ch in cmap:
                    self.dot(x + i, y + j, cmap[ch])
        return self

    def svg(self, pal: dict[str, str]) -> str:
        by_colour: dict[str, set[tuple[int, int]]] = {}
        for p, c in self.px.items():
            by_colour.setdefault(c, set()).add(p)
        out = []
        for c in sorted(by_colour):
            fill = pal.get(c, c)
            out.append(f'<path fill="{fill}" d="{path_d(merge(by_colour[c]))}"/>')
        return "".join(out)


def text3_width(s: str) -> int:
    return 4 * len(s) - 1


def merge(cells: set[tuple[int, int]]) -> list[tuple[int, int, int, int]]:
    rows: dict[int, list[int]] = {}
    for x, y in cells:
        rows.setdefault(y, []).append(x)
    out: list[tuple[int, int, int, int]] = []
    active: dict[tuple[int, int], tuple[int, int]] = {}
    for y in sorted(rows):
        xs = sorted(rows[y])
        runs = []
        start = prev = xs[0]
        for x in xs[1:]:
            if x != prev + 1:
                runs.append((start, prev - start + 1))
                start = x
            prev = x
        runs.append((start, prev - start + 1))
        new: dict[tuple[int, int], tuple[int, int]] = {}
        for r in runs:
            if r in active and sum(active[r]) == y:
                y0, h = active.pop(r)
                new[r] = (y0, h + 1)
            else:
                new[r] = (y, 1)
        out.extend((r[0], y0, r[1], h) for r, (y0, h) in active.items())
        active = new
    out.extend((r[0], y0, r[1], h) for r, (y0, h) in active.items())
    return out


def path_d(rects: list[tuple[int, int, int, int]]) -> str:
    parts = []
    px = py = None
    for x, y, w, h in sorted(rects, key=lambda r: (r[1], r[0])):
        parts.append(f"M{x} {y}" if px is None else f"m{x - px} {y - py}")
        parts.append(f"h{w}v{h}h{-w}z")
        px, py = x, y
    return "".join(parts)


# --------------------------------------------------------------------------- animation


class Anim:
    """Collects @keyframes for one loop of length T seconds."""

    def __init__(self, period: float) -> None:
        self.T = period
        self.css: list[str] = []
        self.n = 0

    def _pct(self, t: float) -> str:
        return f"{max(0.0, min(100.0, 100 * t / self.T)):.3f}".rstrip("0").rstrip(".") + "%"

    def keyframes(self, frames: list[tuple[float, str, int]]) -> str:
        """frames: (time, css, steps to next frame or 0 for linear). Returns a class name."""
        self.n += 1
        name = f"a{self.n}"
        frames = sorted(frames, key=lambda f: f[0])
        if frames[0][0] > 0:
            frames.insert(0, (0.0, frames[0][1], 0))
        if frames[-1][0] < self.T:
            frames.append((self.T, frames[-1][1], 0))
        body = []
        for t, css, n in frames:
            extra = f";animation-timing-function:steps({n},end)" if n else ""
            body.append(f"{self._pct(t)}{{{css}{extra}}}")
        self.css.append(f"@keyframes {name}{{{''.join(body)}}}")
        self.css.append(f".{name}{{animation:{name} {self.T:g}s linear infinite}}")
        return name

    def motion(self, pts: list[tuple[float, int, int, float]]) -> str:
        """Piecewise moves in whole pixels: (time, x, y, opacity)."""
        frames = []
        for i, (t, x, y, op) in enumerate(pts):
            n = 0
            if i + 1 < len(pts):
                _, x2, y2, _ = pts[i + 1]
                n = abs(x2 - x) + abs(y2 - y)
            frames.append((t, f"transform:translate({x}px,{y}px);opacity:{op:g}", n))
        return self.keyframes(frames)

    def fill(self, changes: list[tuple[float, str]]) -> str:
        """Instant colour switches: (time, colour token)."""
        frames = []
        prev = changes[0][1]
        for t, c in changes:
            if frames:
                frames.append((max(0.0, t - 0.005), f"fill:${prev}", 0))
            frames.append((t, f"fill:${c}", 0))
            prev = c
        return self.keyframes(frames)

    def blink(self, on: list[tuple[float, float]]) -> str:
        """Opacity 1 inside each (start, end) window, 0 elsewhere."""
        frames = [(0.0, "opacity:0", 0)]
        for a, b in on:
            frames += [(a - 0.005, "opacity:0", 0), (a, "opacity:1", 0),
                       (b, "opacity:1", 0), (b + 0.005, "opacity:0", 0)]
        return self.keyframes(frames)

    def style(self, pal: dict[str, str], extra: str = "") -> str:
        css = "".join(self.css) + extra
        for k in sorted(pal, key=len, reverse=True):
            css = css.replace("$" + k, pal[k])
        return f"<style>{css}</style>"


def rect_el(x: int, y: int, w: int, h: int, cls: str = "", fill: str = "") -> str:
    c = f' class="{cls}"' if cls else ""
    f = f' fill="{fill}"' if fill else ""
    return f'<rect{c}{f} x="{x}" y="{y}" width="{w}" height="{h}"/>'


def vignette_defs(w: int, h: int, band: int = 5, levels: tuple = (2, 6, 10, 14)) -> str:
    """A mask that dithers the left and right edges out with 4x4 Bayer patterns."""
    defs = []
    for lv in levels:
        cells = {(x, y) for y in range(4) for x in range(4) if BAYER[y][x] < lv}
        defs.append(f'<pattern id="d{lv}" width="4" height="4" patternUnits="userSpaceOnUse">'
                    f'<path fill="#fff" d="{path_d(merge(cells))}"/></pattern>')
    rects = []
    for i, lv in enumerate(levels):
        rects.append(f'<rect x="{i * band}" y="0" width="{band}" height="{h}" fill="url(#d{lv})"/>')
        rects.append(f'<rect x="{w - (i + 1) * band}" y="0" width="{band}" height="{h}" '
                     f'fill="url(#d{lv})"/>')
    inner = w - 2 * band * len(levels)
    rects.append(f'<rect x="{band * len(levels)}" y="0" width="{inner}" height="{h}" fill="#fff"/>')
    defs.append(f'<mask id="vg" maskUnits="userSpaceOnUse" x="0" y="0" width="{w}" '
                f'height="{h}">{"".join(rects)}</mask>')
    return "".join(defs)


def svg_doc(w: int, h: int, body: str, label: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
            f'shape-rendering="crispEdges" role="img" aria-label="{label}">{body}</svg>\n')


def dither_edge(layer: Layer, cells: list[tuple[int, int, str]], x0: int, x1: int) -> None:
    """Draw cells, thinning them out with Bayer order where x falls in [x0, x1)."""
    for x, y, c in cells:
        if x0 <= x < x1:
            keep = 16 * (x1 - x) / (x1 - x0)
            if BAYER[y % 4][x % 4] >= keep:
                continue
        layer.dot(x, y, c)


# --------------------------------------------------------------------------- sprites


def locomotive(lay: Layer) -> None:
    """Facing right, origin top-left, wheels end at y=10."""
    lay.rect(-1, 0, 8, 1, "deep").rect(0, 1, 6, 8, "blue").rect(2, 3, 2, 2, "ink")
    lay.rect(6, 4, 10, 5, "blue").rect(10, 4, 1, 5, "deep").rect(8, 3, 2, 1, "blue")
    lay.rect(13, 1, 2, 3, "iron").rect(16, 5, 1, 1, "amber").rect(16, 8, 2, 1, "iron")
    lay.rect(0, 8, 17, 1, "iron")
    for wx in (1, 7, 12):
        lay.rect(wx, 9, 3, 2, "iron").dot(wx + 1, 9, "steel")


def wagon(lay: Layer) -> None:
    lay.rect(-2, 8, 2, 1, "iron").rect(-15, 7, 13, 2, "wood")
    for wx in (-14, -6):
        lay.rect(wx, 9, 3, 2, "iron").dot(wx + 1, 9, "steel")


def crate(cls_outline: str, cls_inner: str) -> str:
    """Wagon cargo: 9x5 box centred on x=-8.5 (local), y 2..6."""
    return (rect_el(-13, 2, 9, 5, cls_outline) + rect_el(-12, 3, 7, 3, cls_inner)
            + rect_el(-10, 4, 1, 1, cls_outline) + rect_el(-7, 4, 1, 1, cls_outline))


def puffs(pal: dict[str, str]) -> tuple[str, str]:
    css = ("@keyframes pf{0%{transform:translate(0,0);opacity:.9}"
           "100%{transform:translate(-3px,-7px);opacity:0}}"
           ".pf{animation:pf 1.5s steps(7,end) infinite}")
    els = "".join(
        f'<rect class="pf" style="animation-delay:-{d}s" fill="{pal["steel"]}" '
        f'x="13" y="-1" width="2" height="2"/>' for d in (0, 0.5, 1.0))
    return css, els


# --------------------------------------------------------------------------- hero


def hero(pal: dict[str, str]) -> str:
    W, H, T, V = 240, 86, 10.0, 50
    a = Anim(T)
    static = Layer()

    title = "DRIFTGUARD"
    tw = (len(title) * 6 - 1) * 2
    tx = (W - tw) // 2
    static.text5(tx + 1, 5, title, "shade", scale=2)
    static.text5(tx, 4, title, "ink", scale=2)
    sub = "ERROR PROPAGATION BENCHMARK FOR LLM AGENTS"
    static.text3((W - text3_width(sub)) // 2, 23, sub, "steel")

    rail, ty = 72, 61
    for x in range(W):
        static.dot(x, rail, "steel")
        if x % 6 in (1, 2, 3, 4):
            static.dot(x, rail + 1, "wood")
        for y in (rail + 2, rail + 3):
            if BAYER[y % 4][x % 4] < 3:
                static.dot(x, y, "iron")

    posts = {1: 36, 2: 66, 4: 134, 5: 164, 6: 194}
    gx, flag = 100, 214
    for k, x in posts.items():
        static.rect(x, ty - 2, 1, rail - ty + 2, "steel").rect(x - 1, ty - 6, 3, 4, "iron")
        static.text3(x - 1, rail + 6, str(k), "steel")
    static.text3(gx - 1, rail + 6, "3", "amber")
    static.text3(flag - 7, rail + 6, "GOAL", "steel")

    # verifier gantry around station 3
    static.rect(gx - 10, 50, 1, rail - 50, "steel").rect(gx + 10, 50, 1, rail - 50, "steel")
    static.rect(gx - 10, 49, 21, 2, "steel").rect(gx - 9, 51, 19, 1, "iron")
    static.rect(gx - 3, 46, 7, 3, "iron")
    static.text3(gx + 13, 49, "VERIFY", "green")
    # fault injector cloud
    cloud = ["..####......", ".######.##..", "############", ".##########."]
    static.ascii(gx - 6, 33, cloud, {"#": "steel"})
    static.ascii(gx - 5, 32, ["..##.."], {"#": "ink"})
    static.text3(gx + 9, 33, "T=3", "red")
    static.text3(gx + 9, 39, "+15%", "red")
    static.rect(flag, 52, 1, rail - 52, "steel")

    def t_front(x: int) -> float:  # when the locomotive's nose passes x
        X = x - 18
        return (X + 22) / V if X <= 108 else 6.0 + (X - 108) / V

    end = 9.6
    lamps = []
    for x in posts.values():
        cls = a.fill([(0, "shade"), (t_front(x), "green"), (end, "shade")])
        lamps.append(rect_el(x - 1, ty - 5, 3, 2, cls))
    g_lamp = a.fill([(0, "shade"), (3.6, "red"), (5.5, "green"), (end, "shade")])
    lamps.append(rect_el(gx - 2, 47, 5, 1, g_lamp))
    f_cls = a.fill([(0, "shade"), (t_front(flag), "green"), (end, "shade")])
    lamps.append(rect_el(flag + 1, 52, 7, 4, f_cls) + rect_el(flag + 1, 56, 4, 1, f_cls))

    bolt = Layer()
    for x, y, w, h in [(101, 38, 1, 4), (100, 42, 2, 1), (99, 43, 1, 4), (99, 47, 3, 1),
                       (101, 48, 1, 4), (100, 52, 1, 1), (99, 53, 1, 5)]:
        bolt.rect(x, y, w, h, "amber")
    for x, y in [(97, 58), (103, 58), (100, 57), (96, 60), (104, 60)]:
        bolt.dot(x, y, "ink")
    bolt_cls = a.blink([(2.9, 3.0), (3.05, 3.2)])

    scan_r = a.motion([(0, 94, 0, 0), (3.4, 94, 0, 0), (3.401, 94, 0, 1), (4.0, 106, 0, 1),
                       (4.001, 106, 0, 0)])
    scan_g = a.motion([(0, 94, 0, 0), (5.0, 94, 0, 0), (5.001, 94, 0, 1), (5.5, 106, 0, 1),
                       (5.501, 106, 0, 0)])

    train = Layer()
    locomotive(train)
    wagon(train)
    move = a.motion([(0, -22, ty, 1), (2.6, 108, ty, 1), (6.0, 108, ty, 1),
                     (9.08, 262, ty, 1), (T, 262, ty, 1)])
    good = a.motion([(0, 0, 0, 1), (3.0, 0, 0, 1), (3.001, 0, -10, 0), (4.5, 0, -10, 0),
                     (4.501, 0, -10, 1), (4.9, 0, 0, 1)])
    bad = a.blink([(3.0, 4.1), (4.2, 4.3)])
    p_css, p_els = puffs(pal)

    body = (
        f"<defs>{vignette_defs(W, H)}</defs>"
        f'<g mask="url(#vg)">{static.svg(pal)}{"".join(lamps)}'
        f'<g class="{bolt_cls}">{bolt.svg(pal)}</g>'
        f'<g class="{move}">{train.svg(pal)}{p_els}'
        f'<g class="{good}">{crate("cg", "ci")}</g>'
        f'<g class="{bad}">{crate("cr", "cx")}</g></g>'
        f'<g class="{scan_r}">{rect_el(0, 52, 1, ty + 7 - 52, fill=pal["red"])}</g>'
        f'<g class="{scan_g}">{rect_el(0, 52, 1, ty + 7 - 52, fill=pal["green"])}</g>'
        f"</g>"
    )
    extra = (p_css + ".cg{fill:$moss}.ci{fill:$green}.cr{fill:$red}.cx{fill:$amber}")
    label = ("driftguard: a pixel-art locomotive carries a data crate past numbered tool-call "
             "stations; lightning corrupts the crate at step 3, the verifier gantry rejects it, "
             "a clean crate is reloaded and the train reaches the goal.")
    return svg_doc(W, H, a.style(pal, extra) + body, label)


# --------------------------------------------------------------------------- modes


class Trip:
    """A train itinerary on one lane: whole-pixel moves at speed v plus waits."""

    def __init__(self, x: int, y: int, v: float) -> None:
        self.t, self.x, self.y, self.v = 0.0, x, y, v
        self.pts: list[tuple[float, int, int, float]] = [(0.0, x, y, 1.0)]

    def go(self, x: int) -> None:
        self.t += abs(x - self.x) / self.v
        self.x = x
        self.pts.append((self.t, x, self.y, 1.0))

    def wait(self, dt: float) -> None:
        self.t += dt
        self.pts.append((self.t, self.x, self.y, 1.0))


def modes(pal: dict[str, str]) -> str:
    W, H, T, V, DWELL = 240, 96, 12.0, 40, 0.35
    a = Anim(T)
    static = Layer()
    posts = [88, 114, 140, 166, 192]
    flag = 230
    lanes = [
        ("BASELINE_REACT", "NO CHECKS"),
        ("GOAL_ANCHORING", "CHECK K=2"),
        ("VERIFIED_STATE", "EVERY CALL"),
    ]
    els: list[str] = []
    p_css, p_els = puffs(pal)

    for li, (name, note) in enumerate(lanes):
        y0 = 4 + li * 31
        rail, ty = y0 + 22, y0 + 11
        static.text3(2, y0 + 10, name, "ink").text3(2, y0 + 17, note, "steel")
        static.rect(60, y0 + 7, 8, 16, "iron")
        for sx, sy in [(61, y0 + 9), (64, y0 + 9), (62, y0 + 13), (65, y0 + 13), (61, y0 + 17),
                       (64, y0 + 17)]:
            static.rect(sx, sy, 2, 1, "steel")
        cells = []
        for x in range(68, 238):
            cells.append((x, rail, "steel"))
            if x % 6 in (1, 2, 3, 4):
                cells.append((x, rail + 1, "wood"))
        dither_edge(static, cells, 222, 238)
        for k, p in enumerate(posts, 1):
            static.rect(p, y0 + 12, 1, 10, "steel").rect(p - 1, y0 + 8, 3, 4, "iron")
            static.text3(p - 1, rail + 3, str(k), "red" if k == 3 else "steel")
        static.rect(flag, y0 + 6, 1, 16, "steel")
        if li == 1:
            for p in (posts[1], posts[3]):
                static.text3(p - 1, y0 + 2, "?", "iron")

        trip = Trip(50, ty, V)
        ev: dict[str, float] = {}

        lamp_events: list[list[tuple[float, str]]] = [[(0, "shade")] for _ in posts]
        flag_ev = [(0.0, "shade")]
        scans: list[tuple[float, str, int]] = []
        for k, p in enumerate(posts, 1):
            trip.go(p + 8)
            here = lamp_events[k - 1]
            if k == 3:
                ev["bolt"] = trip.t + 0.1
                ev["red"] = trip.t + 0.2
                trip.wait(0.4)
                if li == 0:
                    here.append((trip.t - 0.2, "red"))
                    trip.wait(DWELL)
                elif li == 1:
                    here.append((trip.t - 0.2, "red"))
                    trip.wait(DWELL)
                else:
                    here.append((trip.t, "red"))
                    scans.append((trip.t, "red", p))
                    trip.wait(0.6)
                    ev["dump"] = trip.t
                    trip.wait(0.3)
                    ev["drop"] = trip.t
                    trip.wait(0.5)
                    scans.append((trip.t, "green", p))
                    trip.wait(0.5)
                    here.append((trip.t, "green"))
                    ev["fixed"] = trip.t
                    trip.wait(0.2)
                continue
            if li == 2:
                scans.append((trip.t, "green", p))
            if li == 0 and k > 3:
                here.append((trip.t, "red"))
                trip.wait(DWELL)
                continue
            if li == 1 and k == 4:
                here.append((trip.t, "red"))
                trip.wait(0.2)
                ev["check4"] = trip.t
                trip.wait(0.6)
                trip.go(posts[2] + 8)  # back to step 3 and re-fetch
                ev["dump"] = trip.t
                trip.wait(0.3)
                ev["drop"] = trip.t
                trip.wait(0.5)
                lamp_events[2].append((trip.t, "green"))
                ev["fixed"] = trip.t
                trip.wait(0.2)
                trip.go(p + 8)
                here.append((trip.t, "green"))
                trip.wait(DWELL)
                continue
            if li == 1 and k == 2:
                ev["check2"] = trip.t
            here.append((trip.t, "green"))
            trip.wait(DWELL + (0.15 if li == 2 else 0))
        trip.go(208)
        flag_ev.append((trip.t, "red" if li == 0 else "green"))
        ev["done"] = trip.t
        assert trip.t < T - 1.0, (name, trip.t)

        fade = T - 0.5
        X = trip.x
        trip.pts += [(fade, X, ty, 1.0), (fade + 0.3, X, ty, 0.0), (T - 0.01, X, ty, 0.0),
                (T, 50, ty, 0.0)]
        move = a.motion(trip.pts)
        lamps = []
        for k, p in enumerate(posts):
            cls = a.fill(lamp_events[k] + [(fade, "shade")])
            lamps.append(rect_el(p - 1, y0 + 9, 3, 2, cls))
        f_cls = a.fill(flag_ev + [(fade, "shade")])
        lamps.append(rect_el(flag + 1, y0 + 6, 6, 4, f_cls)
                     + rect_el(flag + 1, y0 + 10, 3, 1, f_cls))
        mark = Layer()
        if li == 0:
            mark.ascii(flag - 2, y0 - 1, ["#...#", ".#.#.", "..#..", ".#.#.", "#...#"],
                       {"#": "red"})
        else:
            mark.ascii(flag - 2, y0 - 1, ["....#", "...#.", "#.#..", ".#...", "....."],
                       {"#": "green"})
        mark_cls = a.blink([(ev["done"], fade)])

        bolt = Layer()
        bx = posts[2]
        for x, y, w, h in [(bx + 1, y0 - 2, 1, 4), (bx, y0 + 2, 2, 1), (bx - 1, y0 + 3, 1, 4),
                           (bx - 1, y0 + 7, 3, 1), (bx + 1, y0 + 8, 1, 4)]:
            bolt.rect(x, y, w, h, "amber")
        b0 = ev["bolt"]
        bolt_cls = a.blink([(b0, b0 + 0.12), (b0 + 0.17, b0 + 0.3)])

        if li == 0:
            good = a.blink([(0, ev["red"]), (fade + 0.4, T)])
            bad = a.blink([(ev["red"], fade + 0.4)])
        else:
            good = a.motion([(0, 0, 0, 1), (ev["red"], 0, 0, 1), (ev["red"] + 0.005, 0, -8, 0),
                             (ev["drop"], 0, -8, 0), (ev["drop"] + 0.005, 0, -8, 1),
                             (ev["drop"] + 0.3, 0, 0, 1)])
            bad = a.blink([(ev["red"], ev["dump"]), (ev["dump"] + 0.1, ev["dump"] + 0.2)])

        checks = []
        if li == 1:
            for key, p, col in (("check2", posts[1], "amber"), ("check4", posts[3], "red")):
                q = Layer().text3(p - 1, y0 + 2, "?" if col == "amber" else "!", col)
                cls = a.blink([(ev[key], ev[key] + 0.6)])
                checks.append(f'<g class="{cls}">{q.svg(pal)}</g>')
        for ts, col, p in scans:
            cls = a.motion([(0, p - 5, 0, 0), (ts, p - 5, 0, 0), (ts + 0.005, p - 5, 0, 1),
                            (ts + 0.3, p + 4, 0, 1), (ts + 0.305, p + 4, 0, 0)])
            checks.append(f'<g class="{cls}">{rect_el(0, ty + 1, 1, 7, fill=pal[col])}</g>')

        train = Layer()
        locomotive(train)
        wagon(train)
        els.append(
            f'<clipPath id="c{li}"><rect x="68" y="{y0}" width="{W - 68}" height="28"/></clipPath>'
            f'{"".join(lamps)}<g class="{mark_cls}">{mark.svg(pal)}</g>'
            f'<g clip-path="url(#c{li})"><g class="{move}">{train.svg(pal)}{p_els}'
            f'<g class="{good}">{crate("cg", "ci")}</g><g class="{bad}">{crate("cr", "cx")}</g>'
            f"</g></g>{''.join(checks)}<g class=\"{bolt_cls}\">{bolt.svg(pal)}</g>"
        )

    extra = p_css + ".cg{fill:$moss}.ci{fill:$green}.cr{fill:$red}.cx{fill:$amber}"
    label = ("Three railway lanes, one per mode. Lightning corrupts the crate at station 3 in all "
             "of them. baseline_react carries the red crate to a wrong answer; goal_anchoring "
             "notices at the step-4 check, backs up to station 3 and reloads; verified_state "
             "rejects the crate on the spot and reloads it before moving on.")
    return svg_doc(W, H, a.style(pal, extra) + static.svg(pal) + "".join(els), label)


# --------------------------------------------------------------------------- flow


def flow(pal: dict[str, str]) -> str:
    W, H, T = 240, 108, 8.0
    a = Anim(T)
    static = Layer()
    bw, bh = 44, 18
    nodes = {
        "tasks": (8, 8, "TASKS", "30 JSONL", "blue"),
        "runner": (98, 8, "RUNNER", "REACT LOOP", "ink"),
        "agent": (188, 8, "AGENT", "OPENAI API", "blue"),
        "verify": (8, 46, "VERIFY", "PY + Z3", "green"),
        "inject": (66, 46, "INJECT", "STEP T", "red"),
        "tools": (188, 46, "TOOLS", "SIM WORLD", "steel"),
        "results": (8, 84, "RESULTS", "*.JSONL", "amber"),
        "metrics": (98, 84, "METRICS", "SURVIVAL", "amber"),
        "report": (188, 84, "REPORT", "PNG + MD", "amber"),
    }
    signs: dict[str, str] = {}
    for key, (x, y, name, note, col) in nodes.items():
        static.rect(x + 1, y, bw - 2, 1, "iron").rect(x + 1, y + bh - 1, bw - 2, 1, "iron")
        static.rect(x, y + 1, 1, bh - 2, "iron").rect(x + bw - 1, y + 1, 1, bh - 2, "iron")
        static.text3(x + (bw - text3_width(name)) // 2, y + 5, name, "ink")
        static.text3(x + (bw - text3_width(note)) // 2, y + 11, note, "steel")
        signs[key] = col

    def track(pts: list[tuple[int, int]]) -> None:
        n = 0
        for (x1, y1), (x2, y2) in zip(pts, pts[1:], strict=False):
            dx = (x2 > x1) - (x2 < x1)
            dy = (y2 > y1) - (y2 < y1)
            x, y = x1, y1
            while (x, y) != (x2, y2):
                if n % 3 != 2:
                    static.dot(x, y, "steel")
                n += 1
                x, y = x + dx, y + dy
        static.dot(*pts[-1], "steel")

    routes = {
        "load": [(52, 17), (97, 17)],
        "prompt": [(142, 13), (187, 13)],
        "action": [(187, 21), (142, 21)],
        "call": [(124, 26), (124, 34), (210, 34), (210, 45)],
        "obs": [(187, 55), (53, 55)],
        "back": [(30, 45), (30, 39), (106, 39), (106, 26)],
        "write": [(140, 26), (140, 76), (30, 76), (30, 83)],
        "agg": [(53, 93), (97, 93)],
        "plot": [(143, 93), (187, 93)],
    }
    for r in routes.values():
        track(r)
    static.text3(152, 6, "PROMPT", "steel").text3(152, 23, "ACTION", "steel")
    static.text3(150, 36, "TOOL CALL", "steel").text3(36, 33, "OBSERVATION", "steel")
    static.text3(143, 57, "OBSERVATION", "steel")

    def ride(route: str, t0: float, t1: float, cls_fill: str = "") -> str:
        pts = routes[route]
        dist = [abs(b[0] - a_[0]) + abs(b[1] - a_[1]) for a_, b in zip(pts, pts[1:], strict=False)]
        total = sum(dist)
        frames = [(0.0, pts[0][0] - 1, pts[0][1] - 1, 0.0), (t0 - 0.005, pts[0][0] - 1,
                                                             pts[0][1] - 1, 0.0)]
        t = t0
        frames.append((t, pts[0][0] - 1, pts[0][1] - 1, 1.0))
        for (x, y), d in zip(pts[1:], dist, strict=False):
            t += (t1 - t0) * d / total
            frames.append((t, x - 1, y - 1, 1.0))
        frames.append((t + 0.005, pts[-1][0] - 1, pts[-1][1] - 1, 0.0))
        cls = a.motion(frames)
        f = f' class="{cls_fill}"' if cls_fill else f' fill="{pal["blue"]}"'
        return f'<g class="{cls}"><rect{f} x="0" y="0" width="3" height="3"/></g>'

    obs1_fill = a.fill([(0, "green"), (3.95, "red")])
    packets = [
        ride("load", 0.0, 0.7, "pw"),
        ride("prompt", 0.8, 1.3),
        ride("action", 1.5, 2.0),
        ride("call", 2.1, 2.9),
        ride("obs", 3.0, 4.5, obs1_fill),
        ride("obs", 4.8, 6.0, "pg"),
        ride("back", 6.0, 6.6, "pg"),
        ride("write", 6.7, 7.3, "pa"),
        ride("agg", 7.3, 7.6, "pa"),
        ride("plot", 7.6, 7.9, "pa"),
    ]
    sign_fx = {
        "inject": [(0, "red"), (3.9, "amber"), (4.3, "red")],
        "verify": [(0, "green"), (4.5, "red"), (5.0, "green"), (6.0, "amber"), (6.3, "green")],
        "tools": [(0, "steel"), (2.9, "amber"), (3.2, "steel"), (4.6, "amber"), (4.9, "steel")],
        "agent": [(0, "blue"), (1.3, "amber"), (1.5, "blue")],
        "report": [(0, "amber"), (7.9, "green")],
    }
    sign_els = []
    for key, (x, y, *_rest) in nodes.items():
        fx = sign_fx.get(key)
        cls = a.fill(fx) if fx else ""
        fill = "" if fx else pal[signs[key]]
        sign_els.append(rect_el(x + 2, y + 2, bw - 4, 1, cls, fill))
    extra = ".pw{fill:$ink}.pg{fill:$green}.pa{fill:$amber}"
    label = ("Architecture as a rail map: tasks load into the runner, which trades prompts and "
             "actions with the agent, calls the simulated tools, passes each observation through "
             "the injector and the verifiers (a corrupted one is rejected and re-fetched), then "
             "writes results that metrics and report turn into the table and figure.")
    return svg_doc(W, H, a.style(pal, extra) + static.svg(pal) + "".join(sign_els)
                   + "".join(packets), label)


# --------------------------------------------------------------------------- dividers


def divider_signal(pal: dict[str, str]) -> str:
    W, H, T = 320, 8, 5.0
    a = Anim(T)
    static = Layer()
    for x in range(W):
        static.dot(x, 4, "iron")
        if x % 8 == 0:
            static.dot(x, 5, "iron")
    static.dot(160, 2, "amber").dot(159, 1, "amber").dot(161, 3, "amber")
    static.dot(200, 2, "green")
    move = a.motion([(0, -12, 0, 1), (T, W + 4, 0, 1)])
    colour = a.fill([(0, "green"), (2.5, "red"), (3.13, "green")])
    pulse = (f'<g class="{move}"><rect class="{colour}" x="0" y="3" width="6" height="3"/>'
             f'<rect class="{colour}" x="-6" y="4" width="6" height="1" opacity=".5"/></g>')
    body = (f'<defs>{vignette_defs(W, H, band=10)}</defs>'
            f'<g mask="url(#vg)">{static.svg(pal)}{pulse}</g>')
    return svg_doc(W, H, a.style(pal) + body, "")


def divider_track(pal: dict[str, str]) -> str:
    W, H, T, PITCH = 320, 8, 3.0, 40
    a = Anim(T)
    static = Layer()
    for x in range(W):
        static.dot(x, 6, "steel")
    belt = Layer()
    for x in range(0, W + PITCH, 4):
        belt.rect(x, 7, 2, 1, "wood")
    for x in range(0, W + PITCH, PITCH):
        belt.rect(x + 4, 2, 7, 4, "moss").rect(x + 5, 3, 5, 2, "green")
    belt.rect(4 + PITCH * 4, 2, 7, 4, "red").rect(5 + PITCH * 4, 3, 5, 2, "amber")
    move = a.motion([(0, -PITCH, 0, 1), (T, 0, 0, 1)])
    body = (f'<defs>{vignette_defs(W, H, band=10)}</defs><g mask="url(#vg)">{static.svg(pal)}'
            f'<g class="{move}">{belt.svg(pal)}</g></g>')
    return svg_doc(W, H, a.style(pal) + body, "")


# --------------------------------------------------------------------------- icons

ICON_COLOURS = {
    "k": "#8c959f", "b": "#4493f8", "g": "#2da44e", "r": "#e5534b", "a": "#d4a72c",
    "o": "#a5714b", "w": "#cde6ff", "d": "#24292f",
}

ICONS = {
    "train": [
        "................", "................", "..........kk....", "..bbbbb...kk....",
        "..bwwwb...kk....", "..bwwwbbbbbbbb..", "..bbbbbbbbbbbba.", "..bbbbbbbbbbbbb.",
        ".kkkkkkkkkkkkkkk", "..kk...kk...kk..", "..kk...kk...kk..", "kkkkkkkkkkkkkkkk",
        ".oo..oo..oo..oo.", "................", "................", "................",
    ],
    "crate": [
        "................", "................", ".oooooooooooooo.", ".oaaaaaaaaaaaao.",
        ".oaaaaaaaaaaaao.", ".oooooooooooooo.", ".oaaaaaaaaaaaao.", ".oaaaaaaaaaaaao.",
        ".oooooooooooooo.", ".oaaaaaaaaaaaao.", ".oaaaaaaaaaaaao.", ".oooooooooooooo.",
        ".o............o.", "................", "................", "................",
    ],
    "bolt": [
        ".........aaaa...", "........aaaa....", ".......aaaa.....", "......aaaa......",
        ".....aaaa.......", "....aaaaaaaaa...", "....aaaaaaaa....", "........aaa.....",
        ".......aaa......", "......aaa.......", ".....aa.........", "....aa..........",
        "...a............", "..r.r...........", "...r............", "..r.r...........",
    ],
    "signal": [
        "......kkkk......", ".....kkkkkk.....", ".....kkrrkk.....", ".....kkrrkk.....",
        ".....kkkkkk.....", ".....kkaakk.....", ".....kkaakk.....", ".....kkkkkk.....",
        ".....kkggkk.....", ".....kkggkk.....", ".....kkkkkk.....", "......kkkk......",
        ".......kk.......", ".......kk.......", "......kkkk......", "....kkkkkkkk....",
    ],
    "route": [
        "................", ".bbb........ggg.", ".bbbkkkkkkkkggg.", ".bbb........ggg.",
        "..k..........k..", "..k..........k..", "..k...rrr....k..", "..kkkkrrrkkkkk..",
        "......rrr.......", ".......k........", ".......k........", "......aaa.......",
        "......aaa.......", "......aaa.......", "................", "................",
    ],
    "log": [
        "................", "..kkkkkkkkkk....", "..k........kk...", "..k.bbbb....k...",
        "..k.........k...", "..k.gggggg..k...", "..k.........k...", "..k.bbb.aaa.k...",
        "..k.........k...", "..k.gggg....k...", "..k.........k...", "..k.rrrrr...k...",
        "..k.........k...", "..kkkkkkkkkkk...", "................", "................",
    ],
    "chart": [
        "................", "................", "..k.........gg..", "..k.........gg..",
        "..k.....aa..gg..", "..k.....aa..gg..", "..k.....aa..gg..", "..k.rr..aa..gg..",
        "..k.rr..aa..gg..", "..k.rr..aa..gg..", "..k.rr..aa..gg..", "..k.rr..aa..gg..",
        "..kkkkkkkkkkkkkk", "................", "................", "................",
    ],
    "flag": [
        "................", "...kgggkkkgggk..", "...kgggkkkgggk..", "...kkkkgggkkkk..",
        "...kkkkgggkkkk..", "...kgggkkkgggk..", "...kgggkkkgggk..", "...k............",
        "...k............", "...k............", "...k............", "...k............",
        "...k............", "..kkk...........", ".kkkkk..........", "................",
    ],
    "warn": [
        ".......aa.......", "......aaaa......", "......aaaa......", ".....aaddaa.....",
        ".....aaddaa.....", "....aaaddaaa....", "....aaaddaaa....", "...aaaaddaaaa...",
        "...aaaaddaaaa...", "..aaaaaaaaaaaa..", "..aaaaaddaaaaa..", ".aaaaaaddaaaaaa.",
        ".aaaaaaaaaaaaaa.", "................", "................", "................",
    ],
}


def icon(rows: list[str]) -> str:
    assert len(rows) == 16 and all(len(r) == 16 for r in rows), rows
    lay = Layer().ascii(0, 0, rows, {k: k for k in ICON_COLOURS})
    return svg_doc(16, 16, lay.svg(ICON_COLOURS), "")


# --------------------------------------------------------------------------- main


def main() -> None:
    scenes = {"hero": hero, "modes": modes, "flow": flow,
              "divider-signal": divider_signal, "divider-track": divider_track}
    # render everything first, so a failing scene leaves the previous set untouched
    files = {f"{name}-{theme}.svg": fn(pal)
             for name, fn in scenes.items() for theme, pal in PALETTES.items()}
    files.update({f"icon-{name}.svg": icon(rows) for name, rows in ICONS.items()})
    for fname, text in files.items():
        (OUT / fname).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
