# Copyright (c) 2026 Florian Wellmann
# SPDX-License-Identifier: EUPL-1.2
# Copied without changes from Florian Wellmann's swissjura3d-gempy (commit 7f0b2f3).
"""Group per-sheet fault polylines into named fault surfaces across profiles.

Input: data/processed/sections/<Section_XX>.geojson (fault lines in section coords s, z) and
data/processed/fault_names.csv (abbreviation -> name, kind: thrust / back-thrust / strike-slip).

Steps
  1. Labels: split combined labels ("CVr CV", "CVrCV") with the abbreviation table.
     Combined labels are dropped (ambiguous) and filled in by step 3.
  2. Chains per sheet: linemerge splits faults at every junction. Segment ends that meet
     (< NODE_TOL) are paired by collinearity (deviation < MAX_DEV), greedily from the
     straightest pair on. A chain never joins two different labels and never closes a loop.
  3. Across sheets:
     * thrusts / back-thrusts: an unlabelled chain takes the name of the closest named
       chain on a neighbouring profile (rank +-1, +-2), measured in a common along-dip
       frame (u, z), if the median distance is < MATCH_DIST and unambiguous; iterated so
       names travel across unlabelled sheets (e.g. Section_28).
     * strike-slip (subvertical, oblique to the traces): a line fitted through each named
       fault's map positions predicts where it crosses other profiles; unlabelled
       strike-slip chains within SS_TOL of the prediction take the name.
     * remaining thrust chains: mutual-best matches between neighbouring profiles form
       unnamed groups; the deepest, longest, flattest group spanning most profiles is the
       basal detachment.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, MultiLineString, shape

NODE_TOL = 15.0        # m, segment ends closer than this meet at a junction
MAX_DEV = 40.0         # deg, max deviation from straight continuation at a junction
MATCH_DIST = 200.0     # m, median distance in (u, z) between matched chains
AMBIGUITY = 1.5        # second-best candidate must be this much worse
SS_TOL = 300.0         # m, strike-slip: distance along the trace from the predicted crossing
SAMPLE = 50.0          # m, sampling step along chains
RAMP_DIP = 15.0        # deg, edges steeper than this count as ramp (polarity)
LEADER_DIP = 75.0      # deg, blue strokes steeper than this (over 80 % length) are label leaders
CONNECT_TOL = 20.0     # m, chains of one fault on one profile must touch within this
GAP_TOL = 100.0        # m, bridge collinear free ends (dashed/solid split at the topography line)
GAP_DEV = 30.0         # deg, max misalignment of a bridged gap


def polarity(line):
    """'SE' (dips SE, z falls with s: forethrust), 'NW' (back-thrust) or None (flat / mixed)."""
    c = np.asarray(line.coords)
    ds, dz = np.diff(c[:, 0]), np.diff(c[:, 1])
    L = np.hypot(ds, dz)
    steep = np.abs(dz) > np.tan(np.radians(RAMP_DIP)) * np.abs(ds)
    se = L[steep & (dz * ds < 0)].sum()
    nw = L[steep & (dz * ds > 0)].sum()
    tot = L.sum()
    if se > 2 * nw and se > 0.2 * tot:
        return "SE"
    if nw > 2 * se and nw > 0.2 * tot:
        return "NW"
    return None


def is_leader(line):
    c = np.asarray(line.coords)
    ds, dz = np.abs(np.diff(c[:, 0])), np.abs(np.diff(c[:, 1]))
    L = np.hypot(ds, dz)
    return L[dz > np.sin(np.radians(LEADER_DIP)) * np.maximum(L, 1e-9)].sum() > 0.8 * L.sum() and L.sum() < 800


KIND_POLARITY = {"thrust": "SE", "back-thrust": "NW"}


def compatible(pol, kind):
    """chain polarity vs table kind"""
    return pol is None or kind not in KIND_POLARITY or KIND_POLARITY[kind] == pol


@dataclass
class Seg:
    profile: str
    sid: str
    kind: str          # stroke colour: "thrust" (blue, incl. back-thrusts) | "strike-slip" (red)
    abbr: str | None
    line: LineString   # (s, z)
    pol: str | None = None


@dataclass
class Chain:
    profile: str
    cid: str
    kind: str
    segs: list
    abbr: str | None = None
    how: str = ""                 # label | propagated | trace | geometric | unassigned
    pol: str | None = None
    group: str | None = None
    s_z: np.ndarray = field(default=None, repr=False)   # sampled (s, z)
    xyz: np.ndarray = field(default=None, repr=False)
    u: np.ndarray = field(default=None, repr=False)     # along-dip map coordinate

    @property
    def length(self):
        return sum(sg.line.length for sg in self.segs)

    def uz_geom(self, prof):
        parts = []
        for sg in self.segs:
            c = np.asarray(sg.line.coords)
            parts.append(LineString(np.c_[prof.u_of_s(c[:, 0]), c[:, 1]]))
        return MultiLineString(parts)


@dataclass
class Profile:
    name: str
    trace: tuple
    rank: int = 0
    d_ref: np.ndarray = None
    o_ref: np.ndarray = None

    @property
    def t(self):
        (x0, y0), (x1, y1) = self.trace
        v = np.array([x1 - x0, y1 - y0])
        return v / np.linalg.norm(v)

    def xy_of_s(self, s):
        s = np.asarray(s, float)
        return np.asarray(self.trace[0])[None, :] + s[:, None] * self.t[None, :]

    def u_of_s(self, s):
        return (self.xy_of_s(s) - self.o_ref) @ self.d_ref

    def s_of_xy(self, xy):
        return (np.asarray(xy) - np.asarray(self.trace[0])) @ self.t


# --------------------------------------------------------------------------- labels
def split_label(text, known):
    """'CVr CV' / 'CVrCV' -> ['CVr', 'CV']; unknown -> []"""
    if not text:
        return []
    out = []
    for tok in text.split():
        while tok:
            m = max((k for k in known if tok.startswith(k)), key=len, default=None)
            if m is None:
                return []
            out.append(m)
            tok = tok[len(m):]
    return out


# --------------------------------------------------------------------------- chains
def _end_dirs(line):
    L = line.length
    d = min(150.0, L / 2)
    c = np.asarray(line.coords)
    out = []
    for end, p in ((0, c[0]), (1, c[-1])):
        q = line.interpolate(d if end == 0 else L - d)
        v = np.array([q.x - p[0], q.y - p[1]])
        n = np.linalg.norm(v)
        out.append((p, v / n if n > 0 else v))
    return out


def build_chains(profile, segs):
    parent = list(range(len(segs)))
    labels = [{sg.abbr} - {None} for sg in segs]
    pols = [{sg.pol} - {None} for sg in segs]

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ends = []
    for i, sg in enumerate(segs):
        for e, (p, v) in enumerate(_end_dirs(sg.line)):
            ends.append((i, e, p, v))
    cand = []
    for a in range(len(ends)):
        ia, _, pa, va = ends[a]
        for b in range(a + 1, len(ends)):
            ib, _, pb, vb = ends[b]
            if ia == ib or segs[ia].kind != segs[ib].kind:
                continue
            if np.hypot(*(pa - pb)) > NODE_TOL:
                continue
            dev = np.degrees(np.arccos(np.clip(-va @ vb, -1, 1)))
            if dev < MAX_DEV:
                cand.append((dev, a, b))
    used = set()
    for dev, a, b in sorted(cand):
        if a in used or b in used:
            continue
        ra, rb = find(ends[a][0]), find(ends[b][0])
        if ra == rb or len(labels[ra] | labels[rb]) > 1 or len(pols[ra] | pols[rb]) > 1:
            continue
        parent[rb] = ra
        labels[ra] |= labels[rb]
        pols[ra] |= pols[rb]
        used |= {a, b}
    # second pass: bridge small gaps between free ends that continue each other
    # (faults are drawn dashed above / solid below the topography, split by its white halo)
    def free(k):
        i, _, p, _ = ends[k]
        from shapely.geometry import Point
        return all(segs[j].line.distance(Point(p)) > NODE_TOL for j in range(len(segs)) if j != i)

    free_ends = [k for k in range(len(ends)) if k not in used and free(k)]
    cos_dev = np.cos(np.radians(GAP_DEV))
    gaps = []
    for x, a in enumerate(free_ends):
        ia, _, pa, va = ends[a]
        for b in free_ends[x + 1:]:
            ib, _, pb, vb = ends[b]
            if ia == ib or segs[ia].kind != segs[ib].kind:
                continue
            gv = pb - pa
            dist = np.hypot(*gv)
            if not (0 < dist < GAP_TOL):
                continue
            gv = gv / dist
            if va @ gv < -cos_dev and vb @ gv > cos_dev:
                gaps.append((dist, a, b))
    for dist, a, b in sorted(gaps):
        if a in used or b in used:
            continue
        ra, rb = find(ends[a][0]), find(ends[b][0])
        if ra == rb or len(labels[ra] | labels[rb]) > 1 or len(pols[ra] | pols[rb]) > 1:
            continue
        parent[rb] = ra
        labels[ra] |= labels[rb]
        pols[ra] |= pols[rb]
        used |= {a, b}

    comps = {}
    for i in range(len(segs)):
        comps.setdefault(find(i), []).append(segs[i])
    chains = []
    for k, (r, ss) in enumerate(sorted(comps.items(), key=lambda kv: -sum(s.line.length for s in kv[1]))):
        lab = next(iter(labels[r]), None)
        ch = Chain(profile.name, f"{profile.name}_c{k:02d}", ss[0].kind, ss, abbr=lab,
                   how="label" if lab else "unassigned", pol=next(iter(pols[r]), None))
        pts = []
        for sg in ss:
            n = max(int(sg.line.length // SAMPLE), 1)
            pts += [sg.line.interpolate(j / n, normalized=True).coords[0] for j in range(n + 1)]
        ch.s_z = np.asarray(pts)
        xy = profile.xy_of_s(ch.s_z[:, 0])
        ch.xyz = np.c_[xy, ch.s_z[:, 1]]
        ch.u = profile.u_of_s(ch.s_z[:, 0])
        chains.append(ch)
    return chains


# --------------------------------------------------------------------------- matching
def chain_distance(c, d, prof_c, prof_d, min_overlap=0.5):
    """Median (u, z) distance of c's samples to chain d, over c's samples inside d's u-range."""
    umin, umax = d.u.min() - 100, d.u.max() + 100
    m = (c.u >= umin) & (c.u <= umax)
    if m.sum() < max(min_overlap * len(c.u), 2):
        return np.inf
    g = d.uz_geom(prof_d)
    from shapely.geometry import Point
    dist = [g.distance(Point(u, z)) for u, z in zip(c.u[m], c.s_z[m, 1])]
    return float(np.median(dist))


def load(root: Path):
    names = {r["abbr"]: (r["name"], r["kind"]) for r in csv.DictReader(open(root / "fault_names.csv"))}
    profiles, segs = {}, {}
    for f in sorted((root / "sections").glob("Section_*.geojson")):
        fc = json.loads(f.read_text())
        p = Profile(f.stem, tuple(map(tuple, fc["trace_lv95"])))
        profiles[p.name] = p
        ss = []
        for ft in fc["features"]:
            pr = ft["properties"]
            if pr["kind"] != "fault":
                continue
            toks = split_label(pr.get("abbr"), names)
            abbr = toks[0] if len(toks) == 1 else None
            if abbr:
                table_kind = names[abbr][1]
                if (table_kind == "strike-slip") != (pr["fault_kind"] == "strike-slip"):
                    abbr = None   # label colour and stroke colour disagree
            ss.append(Seg(p.name, pr["id"], pr["fault_kind"], abbr, shape(ft["geometry"])))
        # label leaders: drop, hand their label to the nearest real thrust segment
        keep = []
        leaders = [sg for sg in ss if sg.kind == "thrust" and is_leader(sg.line)]
        for sg in ss:
            if sg not in leaders:
                if sg.kind == "thrust":
                    sg.pol = polarity(sg.line)
                keep.append(sg)
        from shapely.geometry import Point
        for ld in leaders:
            if not ld.abbr:
                continue
            c = np.asarray(ld.line.coords)
            low = Point(c[np.argmin(c[:, 1])])
            cand = [sg for sg in keep if sg.kind == "thrust" and not sg.abbr and sg.line.distance(low) < 300]
            if cand:
                min(cand, key=lambda sg: sg.line.distance(low)).abbr = ld.abbr
        for sg in keep:   # label on a segment of the wrong dip direction -> drop (filled by propagation)
            if sg.abbr and not compatible(sg.pol, names[sg.abbr][1]):
                sg.abbr = None
        segs[p.name] = keep
    # common frame: mean trace direction, ranks along strike
    D = np.mean([p.t for p in profiles.values()], axis=0)
    D /= np.linalg.norm(D)
    N = np.array([-D[1], D[0]])
    O = np.mean([np.asarray(p.trace[0]) for p in profiles.values()], axis=0)
    mids = {k: (np.mean(p.trace, axis=0) - O) @ N for k, p in profiles.items()}
    for r, k in enumerate(sorted(mids, key=mids.get)):
        profiles[k].rank = r
        profiles[k].d_ref, profiles[k].o_ref = D, O
    return names, profiles, segs


def group_faults(root: Path):
    names, profiles, segs = load(root)
    chains = {k: build_chains(profiles[k], segs[k]) for k in profiles}
    by_rank = {p.rank: k for k, p in profiles.items()}
    all_chains = [c for cs in chains.values() for c in cs]

    def neighbours(k, reach=2):
        r = profiles[k].rank
        return [(by_rank[r + dr], abs(dr)) for dr in range(-reach, reach + 1)
                if dr and (r + dr) in by_rank]

    # --- thrusts: propagate names across profiles
    banned = set()          # (cid, abbr) removed by the connectivity rule
    score = {}

    def touching(a, b):
        ga = MultiLineString([sg.line for sg in a.segs])
        gb = MultiLineString([sg.line for sg in b.segs])
        return ga.distance(gb) < CONNECT_TOL

    def prune(prof):
        """one connected trace per fault per profile"""
        removed = 0
        by_f = {}
        for c in chains[prof]:
            if c.kind == "thrust" and c.abbr:
                by_f.setdefault(c.abbr, []).append(c)
        for a, cs in by_f.items():
            # connected components among this fault's chains
            comp = {c.cid: i for i, c in enumerate(cs)}
            for i in range(len(cs)):
                for j in range(i + 1, len(cs)):
                    if touching(cs[i], cs[j]):
                        ci, cj = comp[cs[i].cid], comp[cs[j].cid]
                        for k in comp:
                            if comp[k] == cj:
                                comp[k] = ci
            groups = {}
            for c in cs:
                groups.setdefault(comp[c.cid], []).append(c)
            if len(groups) == 1:
                continue
            labelled = [g for g in groups.values() if any(c.how == "label" for c in g)]
            if labelled:
                keep = {id(g) for g in labelled}
            else:
                best = min(groups.values(), key=lambda g: min(score.get(c.cid, np.inf) for c in g))
                keep = {id(best)}
            for g in groups.values():
                if id(g) in keep:
                    continue
                for c in g:
                    banned.add((c.cid, a))
                    c.abbr, c.how = None, "unassigned"
                    removed += 1
        return removed

    for _ in range(20):
        changed = 0
        for c in all_chains:
            if c.abbr or c.kind != "thrust":
                continue
            best = {}
            for q, dr in neighbours(c.profile):
                for d in chains[q]:
                    if d.kind != "thrust" or not d.abbr or (c.cid, d.abbr) in banned:
                        continue
                    if not compatible(c.pol, names[d.abbr][1]):
                        continue
                    sc = chain_distance(c, d, profiles[c.profile], profiles[q]) * (1.0 if dr == 1 else 1.5)
                    best[d.abbr] = min(best.get(d.abbr, np.inf), sc)
            ranked = sorted(best.items(), key=lambda kv: kv[1])
            if ranked and ranked[0][1] < MATCH_DIST and (len(ranked) == 1 or ranked[1][1] > AMBIGUITY * ranked[0][1]):
                c.abbr, c.how = ranked[0][0], "propagated"
                score[c.cid] = ranked[0][1]
                changed += 1
        for prof in chains:
            changed += prune(prof)
        if not changed:
            break

    # --- strike-slip: predict crossings from fitted map traces
    for _ in range(3):
        named = {}
        for c in all_chains:
            if c.kind == "strike-slip" and c.abbr:
                named.setdefault(c.abbr, []).append(c)
        for a, cs in named.items():
            prof_ranks = sorted({profiles[c.profile].rank for c in cs})
            if len(prof_ranks) < 2:
                continue
            P = np.array([c.xyz[:, :2].mean(axis=0) for c in cs])
            ctr = P.mean(axis=0)
            _, _, vt = np.linalg.svd(P - ctr)
            dirv = vt[0]
            for r in range(prof_ranks[0] - 1, prof_ranks[-1] + 2):
                if r not in by_rank:
                    continue
                p = profiles[by_rank[r]]
                # intersection of fault line ctr + t*dirv with the trace
                A = np.c_[dirv, -p.t]
                try:
                    tt = np.linalg.solve(A, np.asarray(p.trace[0]) - ctr)
                except np.linalg.LinAlgError:
                    continue
                s_pred = tt[1]
                for c in chains[p.name]:
                    if c.kind == "strike-slip" and not c.abbr and abs(np.median(c.s_z[:, 0]) - s_pred) < SS_TOL:
                        c.abbr, c.how = a, "trace"

    # --- unnamed thrust groups by mutual best match
    un = [c for c in all_chains if c.kind == "thrust" and not c.abbr]
    idx = {c.cid: i for i, c in enumerate(un)}
    parent = list(range(len(un)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def best_match(c, q):
        sc = [(chain_distance(c, d, profiles[c.profile], profiles[q], 0.3), d) for d in chains[q]
              if d.kind == "thrust" and not d.abbr]
        sc = [x for x in sc if np.isfinite(x[0])]
        return min(sc, key=lambda x: x[0]) if sc else (np.inf, None)

    for c in un:
        for q, dr in neighbours(c.profile, reach=1):
            dc, d = best_match(c, q)
            if d is None or dc > MATCH_DIST:
                continue
            back, cb = best_match(d, c.profile)
            if cb is c:
                parent[find(idx[d.cid])] = find(idx[c.cid])
    groups = {}
    for c in un:
        groups.setdefault(find(idx[c.cid]), []).append(c)

    # basal detachment: group with largest summed length among flat, deep, widespread groups
    def stats(cs):
        z = np.concatenate([c.s_z[:, 1] for c in cs])
        dips = []
        for c in cs:
            if len(c.u) > 2:
                dips.append(np.degrees(np.arctan(abs(np.polyfit(c.u, c.s_z[:, 1], 1)[0]))))
        return dict(n_prof=len({c.profile for c in cs}), length=sum(c.length for c in cs),
                    zmed=float(np.median(z)), dip=float(np.median(dips)) if dips else 90.0)

    gl = sorted(groups.values(), key=lambda cs: -sum(c.length for c in cs))
    det = [cs for cs in gl if (st := stats(cs))["n_prof"] >= 0.5 * len(profiles) and st["dip"] < 10]
    det_ids = {id(cs) for cs in det[:1]}
    k = 0
    for cs in gl:
        if id(cs) in det_ids:
            g = "DET"
        elif len({c.profile for c in cs}) >= 2:
            k += 1
            g = f"T{k:02d}"
        else:
            g = None
        for c in cs:
            c.group = g
            c.how = "geometric" if g else "unassigned"

    for c in all_chains:
        if c.abbr:
            c.group = c.abbr
    return names, profiles, chains
