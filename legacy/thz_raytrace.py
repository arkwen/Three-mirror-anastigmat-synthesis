#!/usr/bin/env python3
"""
Трассировка лучей через 4 зеркала из STEP (ТГЦ-сканер).
Поверхности берутся ТОЧНО из B-spline STEP (без аппроксимации).
Порядок отражений (найден по геометрии): M1 -> M3 -> M2 -> F (плоское).

Запуск:  python thz_raytrace.py файл.stp [L_src_мм] [NA]
  L_src  - расстояние от точечного источника до M1 вдоль главного луча (по умолч. 900)
  NA     - полуугол конуса, рад (по умолч. 0.06)
Нужны: numpy, scipy>=1.12, matplotlib
"""
import re, sys
import numpy as np
from scipy.interpolate import NdBSpline
from scipy.spatial import ConvexHull
from matplotlib.path import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---------------- чтение STEP ----------------
def read_step(fn):
    txt = re.sub(r'\s+', '', open(fn, encoding='latin1').read())
    return {int(m.group(1)): m.group(2) for m in re.finditer(r'#(\d+)=([^;]*);', txt)}

def refs(ents, i): return [int(x) for x in re.findall(r'#(\d+)', ents[i])]

def point(ents, i):
    return np.array([float(x) for x in re.search(r"\('?',\(([^)]*)\)\)", ents[i]).group(1).split(',')])

def parse_bspline_surface(ents, k):
    body = ents[k][len('B_SPLINE_SURFACE_WITH_KNOTS('):-1]
    m = re.match(r"'[^']*',(\d+),(\d+),(\(\(.*?\)\)),\.\w+\.,\.\w\.,\.\w\.,\.\w\.,(.*)$", body)
    du, dv = int(m.group(1)), int(m.group(2))
    rows = re.findall(r'\(([^()]*)\)', m.group(3))
    P = np.array([[point(ents, int(t[1:])) for t in r.split(',')] for r in rows])
    rest = re.findall(r'\(([^()]*)\)', m.group(4))
    f = lambda s, cast: [cast(x) for x in s.split(',')]
    mu, mv, ku, kv = f(rest[0], int), f(rest[1], int), f(rest[2], float), f(rest[3], float)
    return du, dv, P, np.repeat(ku, mu), np.repeat(kv, mv)

def face_boundary_points(ents, face):
    pts = []
    for b in refs(ents, face)[:-1]:
        for lp in refs(ents, b):
            for oe in refs(ents, lp):
                ec = refs(ents, oe)[-1]; r = refs(ents, ec)
                for vtx in r[:2]: pts.append(point(ents, refs(ents, vtx)[0]))
                if ents[r[2]].startswith('B_SPLINE_CURVE'):
                    pts += [point(ents, p) for p in refs(ents, r[2]) if ents[p].startswith('CARTESIAN')]
    return np.array(pts)

# ---------------- поверхности ----------------
class SplineMirror:
    def __init__(self, ents, name, face, sid):
        self.name = name
        du, dv, P, Tu, Tv = parse_bspline_surface(ents, sid)
        self.S = NdBSpline((Tu, Tv), P, (du, dv))
        g = np.linspace(0, 1, 90)
        self.UVg = np.stack(np.meshgrid(g, g, indexing='ij'), -1).reshape(-1, 2)
        self.Pg = self.S(self.UVg)
        B = face_boundary_points(ents, face)       # апертура = выпуклая оболочка контура грани
        self.c = B.mean(0); self.e1, self.e2 = np.linalg.svd(B - self.c)[2][:2]
        pb = np.c_[(B - self.c) @ self.e1, (B - self.c) @ self.e2]
        self.poly = Path(pb[ConvexHull(pb).vertices])
    def inside(self, X):
        return self.poly.contains_points(np.c_[(X - self.c) @ self.e1, (X - self.c) @ self.e2])
    def center(self): return self.S(np.array([[.5, .5]]))[0]
    def normal(self, uv):
        n = np.cross(self.S(uv, nu=(1, 0)), self.S(uv, nu=(0, 1)))
        return n / np.linalg.norm(n, axis=-1, keepdims=True)
    def intersect(self, o, d):
        uv = np.zeros((len(o), 2)); t = np.zeros(len(o))
        for i in range(len(o)):                      # старт: ближайшая к лучу точка сетки
            w = self.Pg - o[i]; s = w @ d[i]
            dist = np.linalg.norm(w - np.outer(s, d[i]), axis=1); dist[s <= 0] = 1e18
            j = np.argmin(dist); uv[i], t[i] = self.UVg[j], s[j]
        for _ in range(30):                          # Ньютон по (u, v, t)
            F = self.S(uv) - (o + t[:, None] * d)
            J = np.stack([self.S(uv, nu=(1, 0)), self.S(uv, nu=(0, 1)), -d], axis=2)
            dx = np.linalg.solve(J, -F[..., None])[..., 0]
            uv = np.clip(uv + dx[:, :2], -0.09, 1.09); t = t + dx[:, 2]
            if np.abs(dx).max() < 1e-10: break
        X = o + t[:, None] * d
        ok = (np.linalg.norm(self.S(uv) - X, axis=1) < 1e-4) & (t > 0)
        return X, self.normal(uv), ok

class FlatMirror:
    def __init__(self, name, c, n, half=(330., 319.)):
        self.name, self.c = name, np.array(c, float)
        self.n = np.array(n, float) / np.linalg.norm(n)
        self.ex = np.array([1., 0, 0]); self.ey = np.cross(self.n, self.ex); self.half = half
    def inside(self, X):
        l = X - self.c; return (abs(l @ self.ex) <= self.half[0]) & (abs(l @ self.ey) <= self.half[1])
    def center(self): return self.c
    def intersect(self, o, d):
        t = ((self.c - o) @ self.n) / (d @ self.n)
        return o + t[:, None] * d, np.tile(self.n, (len(o), 1)), t > 0


class CylMirror:
    """Цилиндрическая отражающая поверхность (ось A+t*ad, радиус R). Апертура - прямоугольник на касательной плоскости."""
    def __init__(self, name, A, ad, R, center, half=(330., 283.)):
        self.name = name; self.A = np.array(A, float); self.ad = np.array(ad, float) / np.linalg.norm(ad)
        self.R = R; self.c = np.array(center, float); self.half = half
        v = self.c - self.A; v -= (v @ self.ad) * self.ad; self.n0 = v / np.linalg.norm(v)
        self.ex = self.ad; self.ey = np.cross(self.n0, self.ex)
    def center(self): return self.c
    def inside(self, X):
        l = X - self.c; return (np.abs(l @ self.ex) <= self.half[0]) & (np.abs(l @ self.ey) <= self.half[1])
    def intersect(self, o, d):
        w = o - self.A; wp = w - (w @ self.ad)[:, None] * self.ad; dp = d - (d @ self.ad)[:, None] * self.ad
        a = (dp * dp).sum(1); b = 2 * (wp * dp).sum(1); c = (wp * wp).sum(1) - self.R**2
        disc = b * b - 4 * a * c; sq = np.sqrt(np.maximum(disc, 0))
        t1, t2 = (-b - sq) / (2 * a), (-b + sq) / (2 * a)
        tp = ((self.c - o) @ self.n0) / (d @ self.n0)           # ожидаемое t (касательная плоскость)
        t = np.where(np.abs(t1 - tp) < np.abs(t2 - tp), t1, t2)
        X = o + t[:, None] * d; v = X - self.A; v -= (v @ self.ad)[:, None] * self.ad
        return X, v / np.linalg.norm(v, axis=1)[:, None], (t > 0) & (disc > 0)
    def rotated(self, deg, P0, axis=np.array([1., 0, 0])):
        """поворот вокруг оси (точка P0, направление axis, по умолчанию X) на deg градусов"""
        th = np.radians(deg); k = axis / np.linalg.norm(axis)
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); Rm = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
        r = CylMirror(self.name, P0 + Rm @ (self.A - P0), Rm @ self.ad, self.R, P0 + Rm @ (self.c - P0), self.half)
        return r

def find_scan_mirror(e):
    """Сканирующее зеркало: тело с цилиндрической гранью R>5 м (отражающая сторона, выпуклая) + задняя плоская грань."""
    from scipy.optimize import brentq
    for sh, v in e.items():
        if not v.startswith('CLOSED_SHELL'): continue
        cyl = None; planes = []
        for f in refs(e, sh):
            s = refs(e, f)[-1]
            if e[s].startswith('CYLINDRICAL_SURFACE'):
                R = float(re.search(r',([\d.E+-]+)\)$', e[s]).group(1))
                if R > 5000: ax = refs(e, refs(e, s)[0]); cyl = (point(e, ax[0]), point(e, ax[1]), R)
            elif e[s].startswith('PLANE'):
                ax = refs(e, refs(e, s)[0]); P = face_boundary_points(e, f)
                if len(P) >= 4: planes.append((np.ptp(P, 0).prod(), point(e, ax[1]), P.mean(0)))
        if cyl:
            A, ad, R = cyl; ad = ad / np.linalg.norm(ad)
            _, n_pl, c_pl = max(planes, key=lambda p: np.linalg.norm(np.ptp(np.array([p[2]]), 0)) + abs(p[1][1]))  # плоскость с нормалью в плоскости YZ
            n_pl = n_pl / np.linalg.norm(n_pl)
            dist = lambda p: np.linalg.norm((p - A) - ((p - A) @ ad) * ad)
            t = brentq(lambda t: dist(c_pl + t * n_pl) - R, -50, 50)
            return CylMirror('F', A, ad, R, c_pl + t * n_pl)
    return None

def reflect(d, n):
    n = n * np.sign(-(d * n).sum(1))[:, None]
    return d - 2 * (d * n).sum(1)[:, None] * n

def build(fn):
    e = read_step(fn)
    # грани с B-spline: ищем автоматически, сортировка по положению (как в исследовании)
    faces = {}
    for k, v in e.items():
        if v.startswith('ADVANCED_FACE'):
            sid = refs(e, k)[-1]
            if e[sid].startswith('B_SPLINE_SURFACE'): faces[sid] = k
    names = {}
    for sid, face in faces.items():
        names[sid] = SplineMirror(e, f'surf{sid}', face, sid)
    # M1: самая "верхняя" по Y; M3: средняя; M2: нижняя (по центру поверхности)
    ms = sorted(names.values(), key=lambda m: -m.center()[1])
    M1, M3, M2 = ms[0], ms[1], ms[2]
    M1.name, M3.name, M2.name = 'M1', 'M3', 'M2'
    # плоское зеркало: тело без B-spline, плоскость с нормалью, перпендикулярной длинной грани
    # (центр и нормаль взяты из анализа STEP)
    F = find_scan_mirror(e)          # реальная цилиндрическая (выпуклая) поверхность; плоское зеркало - только запасной вариант
    if F is None: F = FlatMirror('F', [0.28, -149.97, 517.89], [0, -.88, -.47])
    return [M1, M3, M2, F]

def trace(surfs, o, d):
    alive = np.ones(len(o), bool); path = [o.copy()]
    for s in surfs:
        X, n, ok = s.intersect(o, d)
        alive &= ok & s.inside(X)
        d = reflect(d, n); o = X; path.append(X.copy())
    return path, alive, o, d

# ---------------- демонстрация ----------------
def main():
    fn = sys.argv[1] if len(sys.argv) > 1 else 'ТГЦ_сканер__только_зеркала_.stp'
    L = float(sys.argv[2]) if len(sys.argv) > 2 else 900.
    NA = float(sys.argv[3]) if len(sys.argv) > 3 else 0.06
    S = build(fn); M1, M3, M2, F = S
    uv = np.array([[.5, .5]])
    c1, c3 = M1.center(), M3.center()
    d_out = (c3 - c1) / np.linalg.norm(c3 - c1)
    d0 = reflect(d_out[None], M1.normal(uv))[0]          # главный луч в M1
    ex = np.array([1., 0, 0]); ey = np.cross(d0, ex); ey /= np.linalg.norm(ey)
    src = c1 - L * d0
    g = np.linspace(-NA, NA, 17); a, b = np.meshgrid(g, g); m = a**2 + b**2 <= NA**2
    dirs = d0 + np.outer(a[m], ex) + np.outer(b[m], ey); dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    o = np.tile(src, (len(dirs), 1))
    path, alive, oo, dd = trace(S, o, dirs)
    print(f'Источник: {src.round(1)}  (L={L} мм от M1)  NA={NA}')
    print(f'Лучей: {len(o)}, прошло через все зеркала: {alive.sum()}')
    # лучшая плоскость фокуса, перпендикулярная главному выходному лучу
    oo_a, dd_a = oo[alive], dd[alive]
    chief, _, _, dch = trace(S, src[None], d0[None])[0:4] if False else (None, None, None, None)
    dc = dd_a.mean(0); dc /= np.linalg.norm(dc); oc = oo_a.mean(0)
    best = None
    for t in np.linspace(-800, 2500, 661):
        s = ((oc + t * dc - oo_a) @ dc) / (dd_a @ dc); X = oo_a + s[:, None] * dd_a
        r = np.sqrt(((X - X.mean(0))**2).sum(1).mean())
        if best is None or r < best[0]: best = (r, t, X)
    r, t, X = best
    print(f'Лучший фокус: {t:.0f} мм после плоского зеркала, RMS пятна = {r*1000:.0f} мкм')
    print('Размер пучка на зеркалах (макс. расстояние луч-центр, мм):',
          {s.name: round(float(np.linalg.norm(p[alive] - p[alive].mean(0), axis=1).max()), 1)
           for s, p in zip(S, path[1:])})
    # --- схема в плоскости YZ ---
    fig, ax = plt.subplots(figsize=(8, 9))
    for s in S[:3]:
        sel = np.abs(s.Pg[:, 0]) < 4
        P = s.Pg[sel]; P = P[s.inside(P)]
        ax.plot(P[:, 2], P[:, 1], '.', ms=2, label=s.name)
    ey_f, hl = F.ey, F.half[1]
    ax.plot(*zip(*[(F.c + k * ey_f * hl)[[2, 1]] for k in (-1, 1)]), 'k-', lw=3, label='F (плоское)')
    sel = alive & (np.abs(dirs[:, 0]) < 0.02 * 1)
    for i in np.where(alive & (np.abs(a[m]) < 1e-9 + NA / 8))[0]:
        pts = np.array([src] + [p[i] for p in path[1:]] + [path[-1][i] + (t + 100) * dd[i] / (dd[i] @ dc)])
        ax.plot(pts[:, 2], pts[:, 1], 'r-', lw=.5, alpha=.6)
    ax.plot(src[2], src[1], 'g*', ms=14, label='источник')
    ax.set_xlabel('Z, мм'); ax.set_ylabel('Y, мм'); ax.set_aspect('equal'); ax.legend(); ax.grid(alpha=.3)
    ax.set_title('Схема, сечение X≈0')
    fig.savefig('layout.png', dpi=130, bbox_inches='tight')
    # --- пятно ---
    xs = np.array([1., 0, 0]); tg = np.cross(dc, xs); tg /= np.linalg.norm(tg)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot((X - X.mean(0)) @ xs, (X - X.mean(0)) @ tg, 'b.')
    ax.set_aspect('equal'); ax.grid(alpha=.3)
    ax.set_title(f'Пятно в лучшем фокусе, RMS={r*1000:.0f} мкм'); ax.set_xlabel('x, мм'); ax.set_ylabel('y⊥, мм')
    fig.savefig('spot.png', dpi=130, bbox_inches='tight')

if __name__ == '__main__': main()
