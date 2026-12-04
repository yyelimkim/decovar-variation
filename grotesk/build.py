"""Re-base Decovar's decorative axes on a grotesk variable font.

usage: python build.py base/SpaceGrotesk[wght].ttf "Decovar Space Grotesk" out.ttf

How it works
- The base font's weight masters are instanced at every 100 wght (outlines are kept exactly).
- For every glyph a skeleton (centerline graph) is traced on the default master and mapped onto
  every other weight master by ray casting, so all masters share one skeleton structure.
- Each Decovar axis is rebuilt as extra contours that sit collapsed (zero area) at the default and
  grow at the axis maximum. Cuts are reversed contours (nonzero winding), additions are filled ones.
  Every master has the same contours, so everything interpolates and all axes combine.
- Masters: weights x {no decoration}, plus every decoration axis at wght min / default / max.
"""
import sys, math, io, copy
import numpy as np
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer, build as varbuild
from fontTools import subset
from fontTools.designspaceLib import DesignSpaceDocument, AxisDescriptor, SourceDescriptor, InstanceDescriptor
from fontTools.pens.freetypePen import FreeTypePen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib.tables._g_l_y_f import GlyphCoordinates, flagOverlapSimple
from skimage.morphology import skeletonize
from scipy.ndimage import distance_transform_edt, map_coordinates

AXES = [('SKLA', 'Checkered')]  # Decovar's "Checkered" look: hollow strokes with solid blocks
TAGS = [t for t, _ in AXES]
WEIGHT_NAMES = {100: 'Thin', 200: 'ExtraLight', 300: 'Light', 400: 'Regular', 500: 'Medium', 600: 'SemiBold',
                700: 'Bold', 800: 'ExtraBold', 900: 'Black'}
CHARS = list(range(0x20, 0x7F))


# ---------------------------------------------------------------- raster helpers
class Raster:
    """Glyph rasterised in font units: px = (x - x0) * s, row = (y1 - y) * s."""
    def __init__(self, glyf, name, s, pad):
        g = glyf[name]
        g.recalcBounds(glyf)
        self.x0, self.y0 = g.xMin - pad, g.yMin - pad
        self.x1, self.y1 = g.xMax + pad, g.yMax + pad
        self.s = s
        w, h = int(math.ceil((self.x1 - self.x0) * s)), int(math.ceil((self.y1 - self.y0) * s))
        pen = FreeTypePen(None)
        glyf[name].draw(pen, glyf)
        self.img = pen.array(width=w, height=h, transform=(s, 0, 0, s, -self.x0 * s, -self.y0 * s))
        self.mask = self.img > 0.5

    def to_px(self, x, y):
        return (x - self.x0) * self.s, (self.y1 - y) * self.s  # (col, row)

    def to_units(self, col, row):
        return self.x0 + col / self.s, self.y1 - row / self.s

    def val(self, x, y):
        c, r = self.to_px(x, y)
        return map_coordinates(self.img, [[r], [c]], order=1, mode='constant', cval=0.0)[0]

    def inside(self, x, y):
        c, r = self.to_px(x, y)
        v = map_coordinates(self.img, [[r], [c]], order=1, mode='constant', cval=0.0)[0]
        return v > 0.5

    def cast(self, x, y, dx, dy, maxd):
        """distance from an inside point to the boundary along (dx, dy), sub-pixel."""
        step = 0.5 / self.s
        n = int(maxd / step) + 1
        ts = np.arange(1, n + 1) * step
        xs, ys = x + dx * ts, y + dy * ts
        cs, rs = (xs - self.x0) * self.s, (self.y1 - ys) * self.s
        v = map_coordinates(self.img, [rs, cs], order=1, mode='constant', cval=0.0)
        out = np.nonzero(v < 0.5)[0]
        if not len(out):
            return maxd
        i = out[0]
        if i == 0:
            return 0.0
        v0, v1 = v[i - 1], v[i]
        f = (v0 - 0.5) / max(1e-6, v0 - v1)
        return ts[i - 1] + f * step


# ---------------------------------------------------------------- skeleton graph
NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def trace_skeleton(r: Raster):
    sk = skeletonize(r.mask)
    dist = distance_transform_edt(r.mask)
    pts = set(zip(*np.nonzero(sk)))

    def nbrs(p):
        return [(p[0] + a, p[1] + b) for a, b in NB if (p[0] + a, p[1] + b) in pts]

    def build():
        deg = {p: len(nbrs(p)) for p in pts}
        nodes = {p for p in pts if deg[p] != 2}
        edges, seen = [], set()
        for n in nodes:
            for q in nbrs(n):
                if (n, q) in seen:
                    continue
                path = [n, q]
                prev, cur = n, q
                while cur not in nodes:
                    nx = [x for x in nbrs(cur) if x != prev and x not in path[-3:]]
                    if not nx:
                        break
                    prev, cur = cur, nx[0]
                    path.append(cur)
                seen.add((path[-1], path[-2]))
                seen.add((n, q))
                edges.append(path)
        # cycles with no nodes (O, 0)
        covered = {p for e in edges for p in e}
        rest = pts - covered
        while rest:
            start = next(iter(rest))
            path = [start]
            prev, cur = None, start
            while True:
                nx = [x for x in nbrs(cur) if x != prev and x not in path[1:]]
                if not nx or (prev is not None and start in nbrs(cur) and len(path) > 3):
                    break
                prev, cur = cur, nx[0]
                path.append(cur)
            path.append(start)
            edges.append(path)
            rest -= set(path)
        return deg, nodes, edges

    # prune short spurs (medial-axis branches into corners) a few times
    for _ in range(4):
        deg, nodes, edges = build()
        removed = False
        for e in edges:
            a, b = e[0], e[-1]
            if a == b:
                continue
            for end, other in ((a, b), (b, a)):
                if deg.get(end) == 1 and deg.get(other, 0) >= 3 and len(e) < 1.6 * dist[other] + 3:
                    for p in e:
                        if p != other:
                            pts.discard(p)
                    removed = True
                    break
        if not removed:
            break
    deg, nodes, edges = build()
    # drop tiny isolated bits
    edges = [e for e in edges if len(e) >= 3]
    return edges, deg, dist


def smooth_resample(poly, step, closed):
    p = np.array(poly, float)
    if len(p) >= 5:
        k = 2
        q = p.copy()
        for i in range(len(p)):
            if not closed and (i < k or i >= len(p) - k):
                continue
            idx = [(i + j) % len(p) for j in range(-k, k + 1)]
            q[i] = p[idx].mean(axis=0)
        p = q
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    L = seg.sum()
    if L < 1e-6:
        return p[:1]
    n = max(2, int(round(L / step)) + 1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, L, n)
    return np.stack([np.interp(t, cum, p[:, 0]), np.interp(t, cum, p[:, 1])], axis=1)


class Stroke:
    def __init__(self, P, closed, term0, term1, junc0, junc1):
        self.P = P  # (n,2) default-master positions
        self.closed = closed
        self.term = [term0, term1]  # end is a free terminal
        self.junc = [junc0, junc1]  # junction radius (units) at ends, 0 if terminal


def glyph_strokes(r: Raster, step):
    edges, deg, dist = trace_skeleton(r)
    strokes = []
    for e in edges:
        closed = e[0] == e[-1]
        units = [r.to_units(c, rr) for rr, c in e]
        P = smooth_resample(units, step, closed)
        if len(P) < 3:
            continue
        if closed:
            P = P[:-1]
        a, b = e[0], e[-1]
        t0 = (not closed) and deg.get(a) == 1
        t1 = (not closed) and deg.get(b) == 1
        j0 = 0 if (closed or t0) else dist[a] / r.s
        j1 = 0 if (closed or t1) else dist[b] / r.s
        st_ = Stroke(P, closed, t0, t1, j0, j1)
        st_.nodes = [None if (closed or t0) else a, None if (closed or t1) else b]
        st_.jkind = [None, None]
        strokes.append(st_)
    return strokes


def frames(P, closed):
    n = len(P)
    T = np.zeros_like(P)
    for i in range(n):
        if closed:
            a, b = P[(i - 1) % n], P[(i + 1) % n]
        else:
            a, b = P[max(0, i - 1)], P[min(n - 1, i + 1)]
        d = b - a
        T[i] = d / (np.linalg.norm(d) + 1e-9)
    N = np.stack([-T[:, 1], T[:, 0]], axis=1)
    return T, N


# ---------------------------------------------------------------- per-master geometry
class Geo:
    """Skeleton positions, half widths (A: +normal side, B: -normal side) and terminal ends for one master."""
    def __init__(self, P, H, ends, A=None, B=None):
        self.P, self.H, self.ends = P, H, ends  # ends: list of (E, T, h) or None
        self.A = H.copy() if A is None else A
        self.B = H.copy() if B is None else B


def default_geo(r: Raster, st: Stroke):
    T, N = frames(st.P, st.closed)
    A, B = [], []
    for (x, y), (nx, ny) in zip(st.P, N):
        A.append(r.cast(x, y, nx, ny, 600))
        B.append(r.cast(x, y, -nx, -ny, 600))
    A, B = np.array(A), np.array(B)
    med = float(np.median((A + B) / 2))
    A, B = np.minimum(A, med * 1.6), np.minimum(B, med * 1.6)
    H = (A + B) / 2
    ends = end_points(r, st, st.P, T, H)
    return Geo(st.P.copy(), H, ends, A, B)


def end_points(r, st, P, T, H):
    """terminal = (E, t, h): centre of the cut face, its outward normal, half its width."""
    ends = []
    hmed = float(np.median(H))
    px = 1.0 / r.s
    for k, idx, sgn in ((0, 0, -1), (1, len(P) - 1, 1)):
        if not st.term[k]:
            ends.append(None)
            continue
        t0 = T[idx] * sgn
        d = r.cast(P[idx][0], P[idx][1], t0[0], t0[1], 1200)
        E0 = P[idx] + t0 * (d - 0.5 * px)
        # choose the face direction: whichever candidate gives the flattest end face
        dd = 2.5 * px
        gx = r.val(E0[0] + dd, E0[1]) - r.val(E0[0] - dd, E0[1])
        gy = r.val(E0[0], E0[1] + dd) - r.val(E0[0], E0[1] - dd)
        gn = math.hypot(gx, gy)
        cands = [t0] + [np.array(v, float) for v in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        if gn > 1e-3:
            cands.append(np.array([-gx / gn, -gy / gn]))
        best, bscore = t0, 1e18
        src = P[max(0, idx - 2)] if sgn > 0 else P[min(len(P) - 1, idx + 2)]
        for cnd in cands:
            if float(np.dot(cnd, t0)) < 0.35:
                continue
            nn_ = np.array([-cnd[1], cnd[0]])
            hits = []
            for j in (-0.55, 0.0, 0.55):
                o = src + nn_ * hmed * j
                if not r.inside(*o):
                    continue
                hits.append(float(np.dot(o + cnd * r.cast(o[0], o[1], cnd[0], cnd[1], 1200), cnd)))
            if len(hits) < 2:
                continue
            score = float(np.ptp(hits)) + 0.15 * hmed * (1 - float(np.dot(cnd, t0)))
            if score < bscore:
                best, bscore = cnd, score
        t = best
        d = r.cast(src[0], src[1], t[0], t[1], 1200)
        E0 = src + t * (d - 0.5 * px)
        nn = np.array([-t[1], t[0]])
        base = E0 - t * 2.5 * px
        if not r.inside(*base):
            base = P[idx]
        a = r.cast(base[0], base[1], nn[0], nn[1], 3 * hmed + 10 * px)
        b = r.cast(base[0], base[1], -nn[0], -nn[1], 3 * hmed + 10 * px)
        c = base + nn * (a - b) / 2
        E = c + t * r.cast(c[0], c[1], t[0], t[1], 6 * hmed + 10 * px)
        h = float(np.clip((a + b) / 2, 0.6 * hmed, 1.6 * hmed))
        ends.append((E, t, max(h, 1.0)))
    return ends


def map_geo(r: Raster, st: Stroke, g0: Geo):
    T, N = frames(g0.P, st.closed)
    P = g0.P.copy()
    H = g0.H.copy()
    ratios = []
    for i, ((x, y), (nx, ny)) in enumerate(zip(g0.P, N)):
        h0 = g0.H[i]
        if not r.inside(x, y):
            found = False
            for d in np.linspace(0, 1.5 * h0, 12)[1:]:
                for sg in (1, -1):
                    if r.inside(x + nx * d * sg, y + ny * d * sg):
                        x, y = x + nx * d * sg, y + ny * d * sg
                        found = True
                        break
                if found:
                    break
            if not found:
                ratios.append(None)
                continue
        a = r.cast(x, y, nx, ny, 6 * h0 + 50)
        b = r.cast(x, y, -nx, -ny, 6 * h0 + 50)
        cx, cy = x + nx * (a - b) / 2, y + ny * (a - b) / 2
        P[i] = (cx, cy)
        H[i] = (a + b) / 2
        ratios.append(H[i] / max(h0, 1e-3))
    good = [q for q in ratios if q is not None]
    med = float(np.median(good)) if good else 1.0
    for i, q in enumerate(ratios):
        if q is None or q < med * 0.5 or q > med * 1.6:  # ran into another stroke / lost: fall back
            H[i] = g0.H[i] * med
            P[i] = g0.P[i]
    # smooth the mapped centreline and widths (ray casts are noisy near joins)
    for _ in range(2):
        Q, HQ = P.copy(), H.copy()
        for i in range(len(P)):
            if not st.closed and (i == 0 or i == len(P) - 1):
                continue
            a_, b_ = (i - 1) % len(P), (i + 1) % len(P)
            Q[i] = (P[a_] + 2 * P[i] + P[b_]) / 4
            HQ[i] = (H[a_] + 2 * H[i] + H[b_]) / 4
        P, H = Q, HQ
    T2, _ = frames(P, st.closed)
    ends = end_points(r, st, P, T2, H)
    for k in range(2):  # keep terminals defined where the default has them
        if g0.ends[k] is not None and ends[k] is None:
            ends[k] = g0.ends[k]
    return Geo(P, H, ends)


# ---------------------------------------------------------------- decorations
def circle(c, R, n=8):
    """off-curve-only quadratic circle (n off-curve points)."""
    k = R / math.cos(math.pi / n)
    return [((c[0] + k * math.cos(2 * math.pi * i / n + math.pi / n), c[1] + k * math.sin(2 * math.pi * i / n + math.pi / n)), 0)
            for i in range(n)]


def poly(pts):
    return [((float(x), float(y)), 1) for x, y in pts]


def stadium(a, b, R, n=6):
    """rounded bar from a to b with radius R, on-curve polygon."""
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    L = np.linalg.norm(d)
    t = d / (L + 1e-9)
    nrm = np.array([-t[1], t[0]])
    pts = []
    base = math.atan2(nrm[1], nrm[0])
    for i in range(n + 1):  # around b
        ang = base - math.pi * i / n
        pts.append(b + R * np.array([math.cos(ang), math.sin(ang)]))
    for i in range(n + 1):  # around a
        ang = base + math.pi - math.pi * i / n
        pts.append(a + R * np.array([math.cos(ang), math.sin(ang)]))
    return poly(pts)


def ribbon(P, half):
    T, N = frames(P, False)
    left = P + N * half[:, None]
    right = P - N * half[:, None]
    return poly(list(left) + list(right[::-1]))


def ring(P, half):
    T, N = frames(P, True)
    return [poly(P + N * half[:, None]), poly(P - N * half[:, None])]


def trim_indices(st, g, k_margin_term, k_margin_junc):
    """index range of a stroke kept for inline-type cuts."""
    n = len(g.P)
    seg = np.linalg.norm(np.diff(g.P, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    L = cum[-1]
    m0 = (g.H[0] * k_margin_term) if st.term[0] else st.junc[0] * k_margin_junc
    m1 = (g.H[-1] * k_margin_term) if st.term[1] else st.junc[1] * k_margin_junc
    i0 = int(np.searchsorted(cum, m0))
    i1 = int(np.searchsorted(cum, L - m1)) - 1
    return i0, i1, cum


def link_structure(strokes, geos0, step):
    """classify every junction end (decided on the default master):
    'block'   - the overlap of the meeting strokes becomes a solid block (stems, corners, X, Y, K)
    'through' - a diagonal stroke passing a side join keeps its hollow running through (A's legs)
    'attach'  - the stroke joining that diagonal: its hollow stops at the leg's inner hairline."""
    # skeleton junctions are often 2-3 neighbouring pixels: merge them into one node
    raw = []
    for si, st in enumerate(strokes):
        for k in range(2):
            if st.nodes[k] is not None:
                raw.append((st.nodes[k], si, k))
    groups = []
    for px, si, k in raw:
        for gr in groups:
            if any(abs(px[0] - q[0]) <= 4 and abs(px[1] - q[1]) <= 4 for q, _, _ in gr):
                gr.append((px, si, k))
                break
        else:
            groups.append([(px, si, k)])
    ends = {j: [(si, k) for _, si, k in gr] for j, gr in enumerate(groups)}
    for node, lst in ends.items():
        dirs = []
        for si, k in lst:
            P = geos0[si].P
            m = max(1, min(len(P) - 1, int(round(2 * float(np.median(geos0[si].H)) / step))))
            a, b = (P[0], P[m]) if k == 0 else (P[-1], P[-1 - m])
            d = b - a
            dirs.append(d / (np.linalg.norm(d) + 1e-9))
        kind = {(si, k): 'block' for si, k in lst}
        if len(lst) == 3:
            for x in range(3):
                for y in range(x + 1, 3):
                    if float(np.dot(dirs[x], dirs[y])) < -0.8:  # collinear pair = the through stroke
                        ang = math.degrees(math.atan2(dirs[x][1], dirs[x][0])) % 90
                        if 15 < ang < 75:  # a diagonal: no block, hollow links through
                            z = 3 - x - y
                            kind[lst[x]] = kind[lst[y]] = 'through'
                            kind[lst[z]] = 'attach'
        for (si, k), kd in kind.items():
            strokes[si].jkind[k] = kd
    return ends


def _rev_geo(g):
    r = Geo(g.P[::-1].copy(), g.H[::-1].copy(), [g.ends[1], g.ends[0]], g.B[::-1].copy(), g.A[::-1].copy())
    return r


def _rev_stroke(st):
    r = Stroke(st.P[::-1].copy(), st.closed, st.term[1], st.term[0], st.junc[1], st.junc[0])
    r.nodes = [st.nodes[1], st.nodes[0]]
    r.jkind = [st.jkind[1], st.jkind[0]]
    return r


def merge_through(strokes, per, ends):
    """join the two halves of a stroke that a diagonal join splits (A's leg at the crossbar),
    so its hollow is one continuous ribbon. Returns new (strokes, per)."""
    strokes = list(strokes)
    per = {w: list(gs) for w, gs in per.items()}
    pairs = []
    for node, lst in ends.items():
        th = [(si, k) for si, k in lst if strokes[si].jkind[k] == 'through']
        if len(th) == 2:
            pairs.append(th)
    alive = list(range(len(strokes)))
    remap = {i: i for i in range(len(strokes))}  # original index -> current index (after merges)
    for (a, ka), (b, kb) in pairs:
        a, b = remap[a], remap[b]
        if a == b:
            continue
        sa, sb = strokes[a], strokes[b]
        # orient: a ends at the join, b starts at it
        flip_a, flip_b = ka == 0, kb == 1
        sa2 = _rev_stroke(sa) if flip_a else sa
        sb2 = _rev_stroke(sb) if flip_b else sb
        m = Stroke(np.vstack([sa2.P, sb2.P]), False, sa2.term[0], sb2.term[1], sa2.junc[0], sb2.junc[1])
        m.nodes = [sa2.nodes[0], sb2.nodes[1]]
        m.jkind = [sa2.jkind[0], sb2.jkind[1]]
        for w, gs in per.items():
            ga = _rev_geo(gs[a]) if flip_a else gs[a]
            gb = _rev_geo(gs[b]) if flip_b else gs[b]
            gs[a] = Geo(np.vstack([ga.P, gb.P]), np.concatenate([ga.H, gb.H]), [ga.ends[0], gb.ends[1]],
                        np.concatenate([ga.A, gb.A]), np.concatenate([ga.B, gb.B]))
            gs[b] = None
        strokes[a], strokes[b] = m, None
        for k_, v_ in remap.items():
            if v_ == b:
                remap[k_] = a
    keep = [i for i, st in enumerate(strokes) if st is not None]
    return [strokes[i] for i in keep], {w: [gs[i] for i in keep] for w, gs in per.items()}


def link_margins(strokes, geos, wall):
    """per master: arc distance from each junction end at which the hollow starts, so hollows run
    exactly up to the edge of the strokes they meet; the solid block is just their overlap."""
    for g in geos:
        g.jm = [0.0, 0.0]
    meds = [float(np.median(g.H)) for g in geos]
    for si, (st, g) in enumerate(zip(strokes, geos)):
        for k in range(2):
            if st.nodes[k] is None or st.jkind[k] == 'through':
                continue
            J = g.P[0] if k == 0 else g.P[-1]
            others = [geos[j] for j in range(len(geos)) if j != si
                      and np.min(np.linalg.norm(geos[j].P - J, axis=1)) < 1.6 * meds[j]]
            if not others:
                continue
            T, N = frames(g.P, st.closed)
            h_own = meds[si] * 0.92
            cum = _arc(g.P, False)
            n = len(g.P)
            order = range(n) if k == 0 else range(n - 1, -1, -1)
            m = cum[n - 1] / 2
            for i in order:
                hit = False
                for q in (g.P[i] + N[i] * h_own, g.P[i] - N[i] * h_own, g.P[i]):
                    for o in others:
                        if np.min(np.linalg.norm(o.P - q, axis=1)) < float(np.median(o.H)) * 0.98:
                            hit = True
                            break
                    if hit:
                        break
                if not hit:
                    m = cum[i] if k == 0 else cum[n - 1] - cum[i]
                    break
            g.jm[k] = min(m + (wall if st.jkind[k] == 'attach' else 0.0), cum[n - 1] / 2)


def _arc(P, closed):
    seg = np.linalg.norm(np.diff(np.vstack([P, P[:1]]) if closed else P, axis=0), axis=1)
    return np.concatenate([[0], np.cumsum(seg)])  # closed: len n+1, last = full loop length


def _at(g, cum, x, closed):
    """position, +normal-side width, -normal-side width, normal at arc position x on master g."""
    P, A, B = g.P, g.A, g.B
    n = len(P)
    L = cum[-1]
    if closed:
        x = x % L
    else:
        x = min(max(x, 0.0), L)
    i = int(np.searchsorted(cum, x, side='right')) - 1
    i = max(0, min(i, len(cum) - 2))
    j = (i + 1) % n
    f = (x - cum[i]) / max(cum[i + 1] - cum[i], 1e-9)
    p = P[i] * (1 - f) + P[j] * f
    a = A[i] * (1 - f) + A[j] * f
    b = B[i] * (1 - f) + B[j] * f
    d = P[j] - P[i]
    t = d / (np.linalg.norm(d) + 1e-9)
    return p, a, b, np.array([-t[1], t[0]])


def _turning(P, closed, win):
    """signed tangent angle (degrees, unwrapped) and local bend radius over +-win samples."""
    n = len(P)
    ang = np.zeros(n)
    R = np.full(n, np.inf)
    for i in range(n):
        a, b = (i - 1) % n if closed else max(0, i - 1), (i + 1) % n if closed else min(n - 1, i + 1)
        d = P[b] - P[a]
        ang[i] = math.degrees(math.atan2(d[1], d[0]))
    ang = np.degrees(np.unwrap(np.radians(ang)))
    for i in range(n):
        if not closed and (i < win or i >= n - win):
            continue
        i0, i1 = (i - win) % n, (i + win) % n
        v1, v2 = P[i] - P[i0], P[i1] - P[i]
        l1, l2 = np.linalg.norm(v1), np.linalg.norm(v2)
        c_ = np.dot(v1, v2) / (l1 * l2 + 1e-9)
        th = math.acos(max(-1, min(1, c_)))
        R[i] = ((l1 + l2) / 2) / th if th > 1e-4 else np.inf
    return ang, R


def checker_plan(st, g0, unit):
    """Decovar's checkered rules, decided once on the default master:
    - full blocks at terminals, junctions, sharp corners and the middle of long straight runs
    - at the horizontal/vertical extremes of curves: a full block if the curve is large
      (a straight-sided block still fits), otherwise only a thin line across the stroke
    - nothing else on curves, so blocks never bend.
    Returns spans (left boundary, right boundary, n points, wraps); boundaries are resolved per master."""
    n = len(g0.P)
    cum = _arc(g0.P, st.closed)
    Lfull = cum[-1]
    hm = float(np.median(g0.H))
    win = max(2, int(round(1.2 * hm / unit['step'])))
    ang, R = _turning(g0.P, st.closed, win)
    caph = unit['caph']
    straight_R = 2.5 * caph
    # sharp corners (V point, D corners): big turn over a short distance
    kk = max(2, int(round(1.6 * hm / unit['step'])))
    nodes = []  # (index, kind) kind in 'bend' | 'full' | 'thin'
    if n > 2 * kk + 2:
        for i in range(n):
            if not st.closed and (i < kk or i >= n - kk):
                continue
            v1 = g0.P[i] - g0.P[(i - kk) % n]
            v2 = g0.P[(i + kk) % n] - g0.P[i]
            c_ = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
            a_ = math.degrees(math.acos(max(-1, min(1, c_))))
            if a_ > 75:
                # local maximum of the turn
                ok = True
                for j in (-1, 1):
                    q = (i + j) % n
                    w1 = g0.P[q] - g0.P[(q - kk) % n]
                    w2 = g0.P[(q + kk) % n] - g0.P[q]
                    cq = np.dot(w1, w2) / (np.linalg.norm(w1) * np.linalg.norm(w2) + 1e-9)
                    if math.degrees(math.acos(max(-1, min(1, cq)))) > a_:
                        ok = False
                if ok:
                    nodes.append((i, 'bend'))
    # extremes of curves: tangent crosses a multiple of 90 degrees where the stroke actually curves
    rng = range(n) if st.closed else range(1, n)
    for i in rng:
        a0, a1 = ang[(i - 1) % n], ang[i]
        if st.closed and i == 0:
            continue
        k0, k1 = math.floor(a0 / 90), math.floor(a1 / 90)
        if k0 != k1 and np.isfinite(R[i]) and R[i] < straight_R:
            if any(abs(cum[i] - cum[j]) < 2.5 * hm or (st.closed and abs(abs(cum[i] - cum[j]) - Lfull) < 2.5 * hm)
                   for j, _ in nodes):
                continue
            if not st.closed:
                # too close to an end: the end block covers it
                if (st.term[0] and cum[i] < 3 * hm) or (st.term[1] and cum[-1] - cum[i] < 3 * hm) \
                        or (not st.term[0] and cum[i] < st.junc[0] + 2 * hm) \
                        or (not st.term[1] and cum[-1] - cum[i] < st.junc[1] + 2 * hm):
                    continue
            # radius of the curve at the extreme, measured over a wider stretch
            wide = max(win, int(round(3 * hm / unit['step'])))
            i0, i1 = (i - wide) % n if st.closed else max(0, i - wide), (i + wide) % n if st.closed else min(n - 1, i + wide)
            v1, v2 = g0.P[i] - g0.P[i0], g0.P[i1] - g0.P[i]
            th = math.acos(max(-1, min(1, np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))))
            Rw = ((np.linalg.norm(v1) + np.linalg.norm(v2)) / 2) / th if th > 1e-4 else np.inf
            nodes.append((i, 'full' if Rw >= unit['big_R'] * caph else 'thin'))
    nodes.sort()
    if st.closed:
        anchors = [(k, i) for i, k in nodes]
        if not anchors:
            idx = sorted({int(np.argmax(g0.P[:, 0])), int(np.argmin(g0.P[:, 0])),
                          int(np.argmax(g0.P[:, 1])), int(np.argmin(g0.P[:, 1]))})
            anchors = [('full', i) for i in idx]
        pairs = [(('after', anchors[j]), ('before', anchors[(j + 1) % len(anchors)]), j == len(anchors) - 1)
                 for j in range(len(anchors))]
    else:
        first = ('term', 0) if st.term[0] else ('junc', 0)
        last = ('term', 1) if st.term[1] else ('junc', 1)
        anchors = [first] + [(k, i) for i, k in nodes] + [last]
        pairs = [(('after', anchors[j]), ('before', anchors[j + 1]), False) for j in range(len(anchors) - 1)]
    plan = []
    for lb, rb, wraps in pairs:
        s0 = resolve(lb, st, g0, cum, unit)
        s1 = resolve(rb, st, g0, cum, unit) + (Lfull if wraps else 0)
        # is this run straight? (mid blocks only on straight runs)
        e_ = min(1.5 * hm, (s1 - s0) / 4)  # judge straightness away from the run's ends
        i0 = int(np.searchsorted(cum, (s0 + e_) % Lfull if st.closed else s0 + e_))
        i1 = int(np.searchsorted(cum, (s1 - e_) % Lfull if st.closed else s1 - e_))
        ids = [(i0 + j) % n for j in range(((i1 - i0) % n) + 1)] if st.closed else list(range(max(0, i0), min(n, i1 + 1)))
        rr = [R[j] for j in ids if np.isfinite(R[j])]
        straight = (not rr) or min(rr) > 1.2 * caph
        if straight and s1 - s0 > 0.55 * caph:
            m = max(2, int((s1 - s0) / 2 / unit['step']))
            plan.append((lb, ('midL', lb, rb, wraps), m, wraps))
            plan.append((('midR', lb, rb, wraps), rb, m, wraps))
        elif s1 - s0 > 0.4 * hm:
            plan.append((lb, rb, max(2, int((s1 - s0) / unit['step'])), wraps))
    return plan


def term_margin(g, k, cum, blk2):
    """arc distance from the stroke end k at which the end block (2*blk2 deep along the face normal) stops."""
    e = g.ends[k]
    n = len(g.P)
    if e is None:
        return blk2
    E, t = np.array(e[0]), np.array(e[1])
    rng = range(n) if k == 0 else range(n - 1, -1, -1)
    for i in rng:
        if float(np.dot(E - g.P[i], t)) >= 2.0 * blk2:
            return cum[i] if k == 0 else cum[n - 1] - cum[i]
    return cum[n - 1]


def resolve(b, st, g, cum, unit, g0=None):
    """arc position of a boundary descriptor on master g."""
    hm = float(np.median(g.H))
    blk = 0.95 * hm
    bb = 2.0 * hm
    n = len(g.P)
    Lopen = cum[n - 1]
    side, a = b[0], b[1] if len(b) > 1 else None
    if side in ('midL', 'midR'):
        lb, rb, wraps = b[1], b[2], b[3]
        s0 = resolve(lb, st, g, cum, unit, g0)
        s1 = resolve(rb, st, g, cum, unit, g0) + (cum[-1] if wraps else 0)
        c = (s0 + s1) / 2
        return c - blk if side == 'midL' else c + blk
    kind, v = a
    if kind == 'term':
        m = term_margin(g, v, cum, blk)
        return m if v == 0 else Lopen - m
    if kind == 'junc':
        m = g.jm[v] if hasattr(g, 'jm') else st.junc[v] + blk
        return m if v == 0 else Lopen - m
    if kind == 'bend':
        # corner block = the overlap of the two arms: longer for sharper points
        kk = max(2, int(round(1.6 * hm / unit['step'])))
        i0 = (v - kk) % n if st.closed else max(0, v - kk)
        i1 = (v + kk) % n if st.closed else min(n - 1, v + kk)
        v1, v2 = g.P[v] - g.P[i0], g.P[i1] - g.P[v]
        c_ = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        turn = math.degrees(math.acos(max(-1, min(1, c_))))
        interior = max(20.0, 180.0 - turn)
        half = float(np.clip(hm / math.tan(math.radians(interior / 2)), 0.9 * hm, 3.5 * hm))
    elif kind == 'thin':
        half = unit['thin']  # a thin line across the stroke, same for every weight
    else:
        half = blk
    return cum[v] + (half if side == 'after' else -half)


def decorations(strokes, geos, amt, unit, geos0=None, default_layout=False):
    """Checkered: strokes hollowed to a hairline outline, with solid blocks at terminals, junctions,
    sharp bends, the middle of long runs and the 4 extremes of round loops. Hollow parts are reversed
    contours; blocks are where nothing is cut. Contour structure comes from the default master;
    every master places and sizes the blocks for its own weight."""
    geos0 = geos0 or geos
    out = []
    wall = unit['wall']
    k = amt['SKLA']
    for st, g, g0 in zip(strokes, geos, geos0):
        plan = checker_plan(st, g0, unit)
        cum = _arc(g.P, st.closed)
        cum0 = _arc(g0.P, st.closed)
        scale = cum[-1] / max(cum0[-1], 1e-6)
        for lb, rb, npts, wraps in plan:
            if default_layout:  # heavier weights: same block layout as the default, stretched along the stroke
                s0 = resolve(lb, st, g0, cum0, unit, g0) * scale
                s1 = (resolve(rb, st, g0, cum0, unit, g0) + (cum0[-1] if wraps else 0)) * scale
            else:
                s0 = resolve(lb, st, g, cum, unit, g0)
                s1 = resolve(rb, st, g, cum, unit, g0) + (cum[-1] if wraps else 0)
            if s1 < s0:
                s1 = s0
            xs = np.linspace(s0, s1, npts)
            pts = [_at(g, cum, x, st.closed) for x in xs]
            Pi = np.array([p[0] for p in pts])
            Ni = np.array([p[3] for p in pts])
            if default_layout:
                # heavy weights: hollow widths of the default, tapered off towards joins and corners
                p0 = [_at(g0, cum0, x / scale, st.closed) for x in xs]
                la = np.array([max(0.0, p[1] - wall) for p in p0])
                lb_ = np.array([max(0.0, p[2] - wall) for p in p0])
                hm0 = float(np.median(g0.H))
                tp = np.ones(npts)
                for desc, side in ((lb, 0), (rb, 1)):
                    if desc[0] in ('after', 'before') and desc[1][0] in ('junc', 'bend'):
                        d = (xs - s0) if side == 0 else (s1 - xs)
                        tp = np.minimum(tp, np.clip(d / (2.0 * hm0 * scale), 0, 1))
                la, lb_ = la * tp, lb_ * tp
            else:
                la = np.array([max(0.0, p[1] - wall) for p in pts])
                lb_ = np.array([max(0.0, p[2] - wall) for p in pts])
            # keep the hollow from folding on tight curves: cap the concave side by the bend radius
            hmg = float(np.median(g.H))
            span_len = max(s1 - s0, 1e-6)
            m = max(1, int(round(hmg / (span_len / max(npts - 1, 1)))))
            if npts >= 2 * m + 1:
                for i in range(m, npts - m):
                    v1, v2 = Pi[i] - Pi[i - m], Pi[i + m] - Pi[i]
                    l1, l2 = np.linalg.norm(v1), np.linalg.norm(v2)
                    if l1 < 1e-6 or l2 < 1e-6:
                        continue
                    cr = (v1[0] * v2[1] - v1[1] * v2[0]) / (l1 * l2)
                    dth = math.asin(max(-1, min(1, cr)))
                    if abs(dth) < 1e-4:
                        continue
                    R = ((l1 + l2) / 2) / abs(dth)
                    if dth > 0:
                        la[i] = min(la[i], 0.8 * R)
                    else:
                        lb_[i] = min(lb_[i], 0.8 * R)
            la, lb_ = la * k, lb_ * k
            out.append(('SKLA', 'cut', poly(list(Pi + Ni * la[:, None]) + list((Pi - Ni * lb_[:, None])[::-1]))))
    return out


def signed_area(pts):
    a = 0.0
    for i in range(len(pts)):
        (x0, y0), (x1, y1) = pts[i][0], pts[(i + 1) % len(pts)][0]
        a += x0 * y1 - x1 * y0
    return a / 2


# ---------------------------------------------------------------- font plumbing
def instance(vf, wght):
    f = instancer.instantiateVariableFont(copy.deepcopy(vf), {'wght': wght}, inplace=False, updateFontNames=False)
    return f


def decompose_all(font):
    glyf = font['glyf']
    for name in font.getGlyphOrder():
        g = glyf[name]
        if g.isComposite():
            pen = TTGlyphPen(glyf)
            g.draw(pen, glyf)
            ng = pen.glyph()
            glyf[name] = ng


def main(src, family, out):
    vf0 = TTFont(src)
    upm = vf0['head'].unitsPerEm
    ax = {a.axisTag: a for a in vf0['fvar'].axes}['wght']
    # subset to printable ASCII
    opts = subset.Options()
    opts.layout_features = ['kern']
    opts.name_IDs = ['*']
    opts.notdef_outline = True
    opts.glyph_names = True
    opts.drop_tables += ['DSIG', 'STAT']
    ss = subset.Subsetter(opts)
    ss.populate(unicodes=CHARS)
    ss.subset(vf0)
    vf = vf0

    wmin, wdef, wmax = int(ax.minValue), int(ax.defaultValue), int(ax.maxValue)
    weights = sorted(set([wmin, wdef, wmax] + list(range((wmin // 100 + 1) * 100, wmax, 100))))
    print('weights', weights)
    masters = {w: instance(vf, w) for w in weights}
    for f in masters.values():
        decompose_all(f)

    s = 500 / upm  # raster px per unit
    step = 12 * upm / 1000
    pad = 40 * upm / 1000
    default = masters[wdef]
    order = default.getGlyphOrder()
    cmap = default.getBestCmap()
    targets = [cmap[c] for c in CHARS if c in cmap and c != 0x20]
    targets = [t for t in dict.fromkeys(targets)]

    # skeletons on the default master, mapped to all weights
    geo = {}  # name -> (strokes, {w: [Geo]})
    stem = []
    for name in targets:
        g = default['glyf'][name]
        if g.numberOfContours <= 0:
            continue
        r0 = Raster(default['glyf'], name, s, pad)
        strokes = glyph_strokes(r0, step)
        if not strokes:
            continue
        g0 = [default_geo(r0, st) for st in strokes]
        per = {wdef: g0}
        for w in weights:
            if w == wdef:
                continue
            rw = Raster(masters[w]['glyf'], name, s, pad)
            per[w] = [map_geo(rw, st, gg) for st, gg in zip(strokes, g0)]
        geo[name] = (strokes, per)
        if name in 'HILTEFNMU':
            stem += [float(np.median(gg.H)) for gg in g0]
    half_stem = float(np.median(stem)) if stem else 40 * upm / 1000
    unit = {'period': max(half_stem * 2.6, 28 * upm / 1000), 'step': step, 'wall': half_stem * 0.11,
            'thin': half_stem * 0.14, 'caph': default['OS/2'].sCapHeight, 'big_R': 0.36}
    print('glyphs decorated', len(geo), 'half stem', round(half_stem, 1))
    for name in list(geo):
        strokes, per = geo[name]
        ends = link_structure(strokes, per[wdef], step)
        strokes, per = merge_through(strokes, per, ends)
        for w in per:
            link_margins(strokes, per[w], half_stem * 0.11)
        geo[name] = (strokes, per)

    # orientation of filled contours in this font
    probe = default['glyf'][cmap[ord('O')]]
    coords = probe.getCoordinates(default['glyf'])[0]
    end0 = probe.endPtsOfContours[0]
    fill_sign = 1 if signed_area([((x, y), 1) for x, y in coords[:end0 + 1]]) > 0 else -1
    # pick contour reversal from the fully grown default shape, then keep it for every master
    zero = {t: 0.0 for t in TAGS}
    reverse = {}
    for name, (strokes, per) in geo.items():
        full = decorations(strokes, per[wdef], {t: 1.0 for t in TAGS}, unit)
        rev = []
        for axis, kind, c in full:
            if kind in ('ringcut', 'ringadd'):
                a0, a1 = signed_area(c[0]), signed_area(c[1])
                outer = 0 if abs(a0) >= abs(a1) else 1
                w_out = -fill_sign if kind == 'ringcut' else fill_sign
                flags_ = []
                for k_, ar in enumerate((a0, a1)):
                    want = w_out if k_ == outer else -w_out
                    flags_.append((1 if ar > 0 else -1) != want)
                rev.append(tuple(flags_))
            else:
                want = fill_sign if kind == 'add' else -fill_sign
                rev.append((1 if signed_area(c) > 0 else -1) != want)
        reverse[name] = rev

    def add_decor(font, w, amt):
        glyf = font['glyf']
        for name, (strokes, per) in geo.items():
            decos = decorations(strokes, per[w], amt, unit, per[wdef], default_layout=w > wdef)
            g = glyf[name]
            coords = list(g.coordinates)
            flags = list(g.flags)
            ends = list(g.endPtsOfContours)
            for (axis, kind, c), rv in zip(decos, reverse[name]):
                cs = list(zip(c, rv)) if kind in ('ringcut', 'ringadd') else [(c, rv)]
                for cc, r_ in cs:
                    if r_:
                        cc = cc[::-1]
                    for (x, y), on in cc:
                        coords.append((float(x), float(y)))
                        flags.append(1 if on else 0)
                    ends.append(len(coords) - 1)
            g.coordinates = GlyphCoordinates(coords)
            g.flags = bytearray(flags)
            if g.flags:
                g.flags[0] |= flagOverlapSimple
            g.endPtsOfContours = ends
            g.numberOfContours = len(ends)
            g.recalcBounds(glyf)

    # assemble masters
    doc = DesignSpaceDocument()
    a = AxisDescriptor()
    a.tag, a.name, a.minimum, a.default, a.maximum = 'wght', 'Weight', wmin, wdef, wmax
    doc.addAxis(a)
    for tag, nm in AXES:
        d = AxisDescriptor()
        d.tag, d.name, d.minimum, d.default, d.maximum = tag, nm, 0, 0, 1000
        doc.addAxis(d)

    def loc(w, tag=None):
        L = {'Weight': w}
        for t, nm in AXES:
            L[nm] = 1000 if t == tag else 0
        return L

    def clone(f):
        b = io.BytesIO()
        f.save(b)
        b.seek(0)
        return TTFont(b)

    n_src = 0
    for w in weights:
        f = clone(masters[w])
        add_decor(f, w, zero)
        sd = SourceDescriptor()
        sd.font, sd.location, sd.name = f, loc(w), f'w{w}'
        doc.addSource(sd)
        n_src += 1
    for tag in TAGS:
        # checkered corner masters only at and below the default weight; heavier weights reuse the
        # default hollow sizes moved onto their own strokes (thicker walls, no fragile re-mapping)
        for w in sorted({wmin, wdef, wmax}):
            f = clone(masters[w])
            add_decor(f, w, {t: (1.0 if t == tag else 0.0) for t in TAGS})
            sd = SourceDescriptor()
            sd.font, sd.location, sd.name = f, loc(w, tag), f'{tag}{w}'
            doc.addSource(sd)
            n_src += 1
    print('masters', n_src)

    # named instances
    for w in weights:
        if w in WEIGHT_NAMES:
            i = InstanceDescriptor()
            i.styleName, i.location = WEIGHT_NAMES[w], loc(w)
            doc.addInstance(i)
    for w in weights:
        if w in WEIGHT_NAMES:
            i = InstanceDescriptor()
            i.styleName = ('Checkered' if w == 400 else WEIGHT_NAMES[w] + ' Checkered')
            i.location = loc(w, 'SKLA')
            doc.addInstance(i)
    for i in doc.instances:
        i.familyName = family

    vfont, _, _ = varbuild(doc, exclude=['STAT'])
    # names
    name = vfont['name']
    ps = family.replace(' ', '')
    for rec in list(name.names):
        if rec.nameID in (16, 17, 21, 22, 25):
            name.removeNames(nameID=rec.nameID)
    name.setName(family, 1, 3, 1, 0x409)
    name.setName('Regular', 2, 3, 1, 0x409)
    name.setName(f'{ps};VF', 3, 3, 1, 0x409)
    name.setName(f'{family} Regular', 4, 3, 1, 0x409)
    name.setName(f'{ps}-Regular', 6, 3, 1, 0x409)
    old = name.getDebugName(0) or ''
    name.setName(old + ' Decovar axes: Copyright 2016 The Decovar Project Authors.', 0, 3, 1, 0x409)
    name.setName('Licensed under the SIL Open Font License, Version 1.1', 13, 3, 1, 0x409)
    name.setName('https://openfontlicense.org', 14, 3, 1, 0x409)
    vfont.save(out)
    print('saved', out)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
