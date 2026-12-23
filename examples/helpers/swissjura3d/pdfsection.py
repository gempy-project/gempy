# Copyright (c) 2026 Florian Wellmann
# SPDX-License-Identifier: EUPL-1.2
# Copied without changes from Florian Wellmann's swissjura3d-gempy (commit 7f0b2f3).
"""Extract georeferenced geometry from swissJURA3D profile PDFs (vector, Adobe Illustrator).

Sheet layout (identical template for all sections, 1:50 000, no vertical exaggeration):
  * main panel bounded by two vertical axis lines (left = NW trace end, right = SE end),
    major elevation ticks every 500 m with numeric labels;
  * stratigraphic legend (colour swatches, column at x ~ 340 pt, ordered young -> old);
  * fault-abbreviation tables (blue = thrusts / back-thrusts, red = strike-slip faults).

Coordinates:
  page (x, y) [pt, y down]  ->  section (s, z) [m along trace from NW end, m a.s.l.]
  ->  LV95 (X, Y, Z) via the straight profile trace.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pymupdf as fitz
import numpy as np
from shapely import affinity
from shapely import STRtree, make_valid
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.ops import linemerge, unary_union

AXIS_WIDTH = 0.567          # stroke width of the panel axis lines [pt]
COLOR_TOL = 0.02            # max per-channel difference for colour matching
THRUST_RGB = (0.0, 0.378, 0.685)
STRIKESLIP_RGB = (0.944, 0.346, 0.278)
FAULT_MIN_WIDTH = 1.0       # fault strokes are 1.13 pt wide


def _rgb(c):
    return tuple(round(float(v), 3) for v in c) if c is not None else None


def _close(c1, c2, tol=COLOR_TOL):
    return c1 is not None and c2 is not None and max(abs(a - b) for a, b in zip(c1, c2)) <= tol


def _num(s: str):
    s = s.replace("–", "-").replace("−", "-")
    return float(s) if re.fullmatch(r"-?\d+", s) else None


# ----------------------------------------------------------------------------- paths
def _subpaths(items):
    """Split a pymupdf drawing's items into lists of vertices (one per subpath)."""
    paths, cur, last = [], [], None
    for it in items:
        kind = it[0]
        if kind == "l":
            pts = [it[1], it[2]]
        elif kind == "c":
            pts = [it[1], it[4]]  # Bezier: chord approximation (all panel paths are 'l')
        elif kind == "re":
            r = it[1]
            pts = [r.tl, r.tr, r.br, r.bl, r.tl]
        elif kind == "qu":
            q = it[1]
            pts = [q.ul, q.ur, q.lr, q.ll, q.ul]
        else:
            continue
        if last is None or abs(pts[0].x - last.x) + abs(pts[0].y - last.y) > 1e-3:
            if len(cur) > 1:
                paths.append(cur)
            cur = [(pts[0].x, pts[0].y)]
        cur.extend((p.x, p.y) for p in pts[1:])
        last = pts[-1]
    if len(cur) > 1:
        paths.append(cur)
    return paths


def _path_polygon(d):
    rings = [Polygon(r).buffer(0) for r in _subpaths(d["items"]) if len(r) >= 3]
    rings = [r for r in rings if not r.is_empty]
    if not rings:
        return None
    if len(rings) == 1:
        return rings[0]
    if d.get("even_odd"):
        g = rings[0]
        for r in rings[1:]:
            g = g.symmetric_difference(r)
        return g.buffer(0)
    return unary_union(rings)


# ----------------------------------------------------------------------------- data
@dataclass
class Georef:
    x_left: float
    x_right: float
    z0: float          # z = z0 + dz_dy * y
    dz_dy: float
    y_top: float
    y_bottom: float
    trace: tuple       # ((X0, Y0), (X1, Y1)) LV95, NW -> SE

    @property
    def length(self):
        (x0, y0), (x1, y1) = self.trace
        return float(np.hypot(x1 - x0, y1 - y0))

    @property
    def m_per_pt_x(self):
        return self.length / (self.x_right - self.x_left)

    def to_sz(self, geom):
        """Affine page-pt geometry -> (s, z) metres."""
        a = self.m_per_pt_x
        return affinity.affine_transform(geom, [a, 0, 0, self.dz_dy, -a * self.x_left, self.z0])

    def sz_to_xyz(self, s, z):
        (x0, y0), (x1, y1) = self.trace
        t = np.array([x1 - x0, y1 - y0]) / self.length
        s = np.asarray(s, float)
        return x0 + s * t[0], y0 + s * t[1], np.asarray(z, float)

    @property
    def direction(self):
        (x0, y0), (x1, y1) = self.trace
        return np.array([x1 - x0, y1 - y0]) / self.length


@dataclass
class Section:
    name: str
    georef: Georef
    legend: list                      # [(unit, rgb)] young -> old
    units: dict                       # unit -> (Multi)Polygon in (s, z), incl. eroded parts
    faults: list = field(default_factory=list)   # [dict(abbr, kind, geom (s,z))]
    fault_names: dict = field(default_factory=dict)
    eroded_mask: object = None         # (s, z) region of eroded strata drawn above topography
    scale_check: float = float("nan")  # m/pt from the 5 km bar
    vertical_check: float = float("nan")


# ----------------------------------------------------------------------------- parsing
def _legend(page):
    """Stratigraphic legend: swatches in the left column, ordered top (young) -> bottom (old)."""
    lines = {}
    for w in page.get_text("words"):
        lines.setdefault((w[5], w[6]), []).append(w)
    L = [(min(w[0] for w in ws), min(w[1] for w in ws), max(w[3] for w in ws),
          " ".join(w[4] for w in ws)) for ws in lines.values()]
    out = []
    for d in page.get_drawings():
        r = d["rect"]
        if d.get("fill") is None or r.y0 < 450 or r.x0 > 600:
            continue
        if not (20 < r.width < 35 and 8 < r.height < 16):
            continue
        cy = (r.y0 + r.y1) / 2
        cand = [l for l in L if 0 < l[0] - r.x1 < 25 and l[1] - 3 < cy < l[2] + 3]
        if cand:
            out.append((r.y0, cand[0][3], _rgb(d["fill"])))
    out.sort()
    return [(name, rgb) for _, name, rgb in out]


FAULT_TABLE_HEADERS = {"Chevauchements": "thrust", "Rétrochevauchements": "back-thrust",
                       "Décrochements": "strike-slip"}


def _fault_names_by_row(page):
    """Fault tables -> {abbr: (name, kind)}, kind from the table column header
    (thrust / back-thrust / strike-slip)."""
    abbrs, labels, headers = [], [], []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                x0, y0, x1, y1 = s["bbox"]
                t = s["text"].strip()
                if y0 < 450 or not t:
                    continue
                if t in FAULT_TABLE_HEADERS:
                    headers.append((x0, y0, FAULT_TABLE_HEADERS[t]))
                elif s["color"] in (0x60AF, 0xF15847) and len(t) <= 5:
                    abbrs.append((x0, x1, (y0 + y1) / 2, t))
                elif s["color"] == 0x231F20:
                    labels.append((x0, (y0 + y1) / 2, t))
    out = {}
    for x0, x1, cy, a in abbrs:
        cand = [l for l in labels if 0 < l[0] - x1 < 40 and abs(l[1] - cy) < 2.5]
        # bold column headers are indented ~34 pt right of their abbreviation column
        cols = [h for h in headers if h[0] - 50 <= x0 and h[1] < cy]
        if cand and cols:
            kind = max(cols, key=lambda h: (h[0], h[1]))[2]
            out[a] = (" ".join(min(cand)[2].split()), kind)
    return out


def _georef(page, trace):
    vlines = []
    hticks = []
    for d in page.get_drawings():
        if d.get("fill") is not None or d.get("color") is None:
            continue
        for it in d["items"]:
            if it[0] != "l":
                continue
            a, b = it[1], it[2]
            if abs(a.x - b.x) < 0.5 and abs(a.y - b.y) > 150 and max(a.y, b.y) < 460 \
                    and abs((d["width"] or 0) - AXIS_WIDTH) < 0.05:
                vlines.append((a.x, min(a.y, b.y), max(a.y, b.y)))
            elif abs(a.y - b.y) < 0.1 and 4 < abs(a.x - b.x) < 8:
                hticks.append((min(a.x, b.x), max(a.x, b.x), a.y))
    vlines.sort()
    xl, xr = vlines[0], vlines[-1]
    # major ticks touching the axes, matched to numeric labels
    words = [(w, _num(w[4])) for w in page.get_text("words")]
    labels = [((w[1] + w[3]) / 2, (w[0] + w[2]) / 2, v) for w, v in words
              if v is not None and v % 500 == 0 and w[3] < 460]
    ys, zs = [], []
    for x0, x1, y in hticks:
        for ax in (xl[0], xr[0]):
            if min(abs(x0 - ax), abs(x1 - ax)) < 0.6:
                side = -1 if abs(x1 - ax) < 0.6 else 1   # tick drawn outward from axis
                cand = [l for l in labels if abs(l[0] - y) < 4 and 0 < side * (l[1] - ax) < 40]
                if cand:
                    ys.append(y)
                    zs.append(min(cand, key=lambda l: abs(l[0] - y))[2])
    ys, zs = np.array(ys), np.array(zs)
    A = np.c_[np.ones_like(ys), ys]
    (z0, dz), res, *_ = np.linalg.lstsq(A, zs, rcond=None)
    resid = zs - A @ np.array([z0, dz])
    if np.abs(resid).max() > 15:
        raise ValueError(f"elevation tick fit residual {np.abs(resid).max():.1f} m")
    return Georef(x_left=xl[0], x_right=xr[0], z0=z0, dz_dy=dz,
                  y_top=min(xl[1], xr[1]), y_bottom=max(xl[2], xr[2]), trace=trace)


def _scalebar(page):
    """Length of the 5 km scale bar [pt] -> m/pt."""
    best = None
    for d in page.get_drawings():
        r = d["rect"]
        if d.get("fill") is None and 270 < r.width < 300 and r.height < 4 and r.y0 > 300:
            best = r.width
    return 5000.0 / best if best else float("nan")


def _in_panel(r, g: Georef, pad=1.0):
    return (r.x0 >= g.x_left - pad and r.x1 <= g.x_right + pad
            and r.y0 >= g.y_top - 30 and r.y1 <= g.y_bottom + pad)


def parse_section(pdf_path, name, trace, simplify_m=2.0):
    page = fitz.open(pdf_path)[0]
    g = _georef(page, trace)
    legend = _legend(page)
    unit_rgbs = [(u, c) for u, c in legend]

    def unit_of(rgb):
        for u, c in unit_rgbs:
            if _close(rgb, c):
                return u
        return None

    # --- fills in painter's order, honouring clip paths and group opacity
    fills, veils = [], []
    stack = {}   # level -> ("clip", polygon) | ("group", opacity)
    for d in page.get_drawings(extended=True):
        lvl = d.get("level", 0)
        stack = {k: v for k, v in stack.items() if k < lvl}
        if d["type"] == "clip":
            stack[lvl] = ("clip", _path_polygon(d))
            continue
        if d["type"] == "group":
            stack[lvl] = ("group", d.get("opacity", 1.0))
            continue
        if d.get("fill") is None or not _in_panel(d["rect"], g):
            continue
        rgb = _rgb(d["fill"])
        opacity = float(np.prod([v for t, v in stack.values() if t == "group"] or [1.0]))
        opacity *= d.get("fill_opacity", 1.0) or 1.0
        is_veil = min(rgb) > 0.99 and opacity < 0.99
        u = unit_of(rgb)
        if u is None and not is_veil:
            continue  # opaque white masks (labels) do not hide bedrock
        poly = _path_polygon(d)
        if poly is None:
            continue
        for k in sorted(stack):
            t, cp = stack[k]
            if t == "clip" and cp is not None and not cp.contains(poly):
                poly = poly.intersection(cp)
        if poly.is_empty:
            continue
        if is_veil:
            veils.append(poly)   # semi-transparent white veil = eroded strata above topography
        else:
            fills.append((u, poly))

    # later fills paint over earlier ones (only differing units matter)
    tree = STRtree([p for _, p in fills])
    vis = {}
    for i, (u, poly) in enumerate(fills):
        later = [j for j in tree.query(poly) if j > i and fills[j][0] != u]
        v = poly.difference(unary_union([fills[j][1] for j in later])) if later else poly
        if not v.is_empty:
            vis.setdefault(u, []).append(v)

    def clean(geom):
        geom = make_valid(geom.simplify(simplify_m, preserve_topology=True))
        if geom.geom_type == "GeometryCollection":
            geom = unary_union([p for p in geom.geoms if p.geom_type in ("Polygon", "MultiPolygon")])
        return geom

    veil = g.to_sz(unary_union(veils).buffer(0)) if veils else Polygon()
    units = {}
    for u, parts in vis.items():
        geom = clean(g.to_sz(unary_union(parts).buffer(0)))
        if geom.area > 100:   # drop slivers < 100 m^2
            units[u] = geom

    # --- faults (coloured strokes) + labels
    segs = {"thrust": [], "strike-slip": []}
    for d in page.get_drawings():
        c = _rgb(d.get("color"))
        if d.get("fill") is not None or c is None or (d.get("width") or 0) < FAULT_MIN_WIDTH:
            continue
        if not _in_panel(d["rect"], g, pad=2):
            continue
        kind = "thrust" if _close(c, THRUST_RGB, 0.05) else "strike-slip" if _close(c, STRIKESLIP_RGB, 0.05) else None
        if kind is None:
            continue
        for sp in _subpaths(d["items"]):
            segs[kind].append(LineString(sp))
    labels = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                x0, y0, x1, y1 = s["bbox"]
                if s["color"] in (0x60AF, 0xF15847) and g.x_left < x0 < g.x_right and y1 < g.y_bottom + 5:
                    labels.append((Point((x0 + x1) / 2, (y0 + y1) / 2), s["text"].strip(),
                                   "thrust" if s["color"] == 0x60AF else "strike-slip"))
    faults = []
    for kind, ls in segs.items():
        if not ls:
            continue
        u = unary_union(ls)
        merged = linemerge(u) if u.geom_type == "MultiLineString" else u
        lines = list(merged.geoms) if isinstance(merged, MultiLineString) else [merged]
        lines = [ln for ln in lines if ln.length > 3]   # > ~50 m
        abbr = [None] * len(lines)
        for pt, text, lk in labels:
            if lk != kind or not text:
                continue
            i = int(np.argmin([ln.distance(pt) for ln in lines]))
            if lines[i].distance(pt) < 25 and abbr[i] is None:
                abbr[i] = text
        for ln, a in zip(lines, abbr):
            faults.append(dict(abbr=a, kind=kind, geom=g.to_sz(ln)))

    sec = Section(name=name, georef=g, legend=legend, units=units, faults=faults,
                  fault_names=_fault_names_by_row(page), eroded_mask=veil)
    sec.scale_check = _scalebar(page)
    sec.vertical_check = -g.dz_dy
    return sec


# ----------------------------------------------------------------------------- contacts
def contacts(sec: Section, fault_buffer_m=40.0, tol_m=3.0):
    """Shared boundaries between unit polygons, minus segments along faults.

    Returns [(unit_a, unit_b, LineString)] for each unit pair that touches.
    """
    order = [u for u, _ in sec.legend]
    fz = unary_union([f["geom"] for f in sec.faults]).buffer(fault_buffer_m) if sec.faults else None
    out = []
    us = [u for u in order if u in sec.units]
    for i, a in enumerate(us):
        for b in us[i + 1:]:
            A, B = sec.units[a], sec.units[b]
            if A.distance(B) > tol_m:
                continue
            line = A.boundary.intersection(B.buffer(tol_m))
            if fz is not None:
                line = line.difference(fz)
            parts = [p for p in getattr(line, "geoms", [line]) if isinstance(p, LineString) and p.length > 20]
            if not parts:
                continue
            u = unary_union(parts)
            m = linemerge(u) if u.geom_type == "MultiLineString" else u
            for p in getattr(m, "geoms", [m]):
                if p.length > 20:
                    out.append((a, b, p))
    return out


def sample_contact(sec: Section, younger: str, older: str, line: LineString, spacing=100.0, probe=15.0):
    """Points along a contact with in-plane normals pointing into the younger unit.

    Returns array rows: s, z, ns, nz (unit normal in the section plane).
    """
    n = max(int(line.length // spacing), 1)
    Y, O = sec.units[younger], sec.units[older]
    rows = []
    for k in range(n + 1):
        d = min(k * spacing + (line.length - n * spacing) / 2, line.length)
        p = line.interpolate(d)
        p0 = line.interpolate(max(d - 20, 0))
        p1 = line.interpolate(min(d + 20, line.length))
        t = np.array([p1.x - p0.x, p1.y - p0.y])
        if np.linalg.norm(t) < 1e-6:
            continue
        t /= np.linalg.norm(t)
        nrm = np.array([-t[1], t[0]])
        a = Point(p.x + probe * nrm[0], p.y + probe * nrm[1])
        b = Point(p.x - probe * nrm[0], p.y - probe * nrm[1])
        if Y.contains(a) and O.contains(b):
            pass
        elif Y.contains(b) and O.contains(a):
            nrm = -nrm
        else:
            nrm = np.array([np.nan, np.nan])  # polarity undetermined (thin slivers)
        rows.append((p.x, p.y, nrm[0], nrm[1]))
    return np.array(rows)
