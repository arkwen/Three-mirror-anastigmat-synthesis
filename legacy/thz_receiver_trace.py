#!/usr/bin/env python3
"""
Реверс-трассировка от линейки приёмников через M1 -> M3 -> M2 -> F.
Читает ОДИН STEP-файл (зеркала + приёмник), нужен рядом thz_raytrace.py.
Запуск: python thz_receiver_trace.py файл_с_приёмником.stp [NA=0.12] [глубина_плоскости_мм=0]
  глубина = 0 -> вход кармана, 10 -> дно кармана (где у вас реально сидит детектор - уточните)
Выход: receiver_pixels.csv, receiver_layout.png, receiver_field.png
"""
import re, sys, csv
import numpy as np
from scipy.spatial import ConvexHull
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from thz_raytrace import (build, read_step, refs, point, reflect, trace)

def extract_pixels(fn):
    """64 кармана: дно = грань с нормалью вдоль оси модуля и площадью ~68 мм2"""
    e = read_step(fn)
    shells = [k for k, v in e.items() if v.startswith('CLOSED_SHELL') and len(refs(e, k)) == 28]
    pts, a_list = [], []
    for sh in shells:
        for f in refs(e, sh):
            s = refs(e, f)[-1]
            if not e[s].startswith('PLANE'): continue
            n = point(e, refs(e, refs(e, s)[0])[1]); P = []
            for b in refs(e, f)[:-1]:
                for lp in refs(e, b):
                    for oe in refs(e, lp):
                        for v in refs(e, refs(e, oe)[-1])[:2]: P.append(point(e, refs(e, v)[0]))
            P = np.unique(np.round(np.array(P), 4), axis=0)
            if len(P) < 3: continue
            u = np.cross(n, [1, 0, 0]); u = u if np.linalg.norm(u) > 1e-6 else np.cross(n, [0, 1, 0]); u /= np.linalg.norm(u)
            w = np.cross(n, u); area = ConvexHull(np.c_[P @ u, P @ w]).volume
            if abs(area - 68.4) < 1 and n[2] > 0.9 and n[1] > 0.1: pts.append(P.mean(0)); a_list.append(n)
    a = np.mean(a_list, axis=0); a /= np.linalg.norm(a)
    return np.array(pts), a

def cone(p, aim, na, n=11):
    d0 = (aim - p) / np.linalg.norm(aim - p); ey = np.cross(d0, [1., 0, 0]); ey /= np.linalg.norm(ey); ex = np.cross(ey, d0)
    g = np.linspace(-na, na, n); A, B = np.meshgrid(g, g); m = A**2 + B**2 <= na**2
    d = d0 + np.outer(A[m], ex) + np.outer(B[m], ey); d /= np.linalg.norm(d, axis=1)[:, None]
    return np.tile(p, (len(d), 1)), d

def analyze(S, p, na):
    o, d = cone(p, S[0].center(), na)
    path, alive, oo, dd = trace(S, o, d)
    if alive.sum() < 10: return None
    oo, dd = oo[alive], dd[alive]; dc = dd.mean(0); dc /= np.linalg.norm(dc); oc = oo.mean(0)
    xs = np.array([1., 0, 0]); tg = np.cross(dc, xs); tg /= np.linalg.norm(tg); best = None
    for t in np.arange(200, 6000, 10.):
        s = ((oc + t * dc - oo) @ dc) / (dd @ dc); X = oo + s[:, None] * dd; L = X - X.mean(0)
        r = np.sqrt((L**2).sum(1).mean())
        if best is None or r < best[0]: best = (r, t, X.mean(0), np.sqrt(((L @ xs)**2).mean()), np.sqrt(((L @ tg)**2).mean()))
    return dict(rms=best[0], t=best[1], img=best[2], rx=best[3], ry=best[4], n=int(alive.sum()), N=len(o), chief=dc, hitF=oc, path=path, alive=alive)

def main():
    fn = sys.argv[1]; na = float(sys.argv[2]) if len(sys.argv) > 2 else 0.12
    depth = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    S = build(fn); bott, a = extract_pixels(fn)
    pix = bott - a * (10.0 - depth)               # 10 мм = глубина кармана: 0 -> вход, 10 -> дно
    print(f'Пикселей: {len(pix)}, ось карманов a={a.round(4)}, плоскость на {depth} мм от входа кармана')
    res = [analyze(S, p, na) for p in pix]
    rows = []
    for p, r in zip(pix, res):
        rows.append([*p.round(2)] + ([r['n'], r['N'], round(r['t']), *r['img'].round(1), round(r['rx'], 2), round(r['ry'], 2)] if r else [0, 0, '', '', '', '', '', '']))
    with open('receiver_pixels.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['px', 'py', 'pz', 'rays_ok', 'rays', 'focus_mm_from_F', 'img_x', 'img_y', 'img_z', 'rms_x_mm', 'rms_y_mm']); w.writerows(rows)
    ok = [(p, r) for p, r in zip(pix, res) if r and r['n'] == r['N']]
    X = np.array([p[0] for p, _ in ok]); T = np.array([r['t'] for _, r in ok]); IX = np.array([r['img'][0] for _, r in ok])
    mag = np.polyfit(X, IX, 1)[0]
    print(f'Без виньетирования: {len(ok)}/{len(pix)} пикселей; фокус {T.min():.0f}..{T.max():.0f} мм от F; увеличение по X ≈ {mag:.2f}')
    print(f'Медианный RMS пятна в плоскости изображения: x {np.median([r["rx"] for _,r in ok]):.2f} мм, y {np.median([r["ry"] for _,r in ok]):.2f} мм')
    # --- схема ---
    fig, ax = plt.subplots(figsize=(9, 9))
    for s in S[:3]:
        P = s.Pg[np.abs(s.Pg[:, 0]) < 4]; P = P[s.inside(P)]; ax.plot(P[:, 2], P[:, 1], '.', ms=2, label=s.name)
    F = S[3]; ax.plot(*zip(*[(F.c + k * F.ey * F.half[1])[[2, 1]] for k in (-1, 1)]), 'k-', lw=3, label='F')
    ax.plot(pix[:, 2], pix[:, 1], 'g.', ms=3, label='пиксели')
    for i in (int(np.argmin(pix[:, 0])), int(np.argmin(np.abs(pix[:, 0]))), int(np.argmax(pix[:, 0]))):
        r = res[i]
        if not r: continue
        for j in np.where(r['alive'])[0][::6]:
            pts = np.array([pix[i]] + [p[j] for p in r['path'][1:]] + [r['path'][-1][j] + 500 * r['chief']])
            ax.plot(pts[:, 2], pts[:, 1], '-', lw=.4, alpha=.5, color='tab:red')
    ax.set_aspect('equal'); ax.grid(alpha=.3); ax.legend(); ax.set_xlabel('Z, мм'); ax.set_ylabel('Y, мм'); ax.set_title('Реверс-трассировка: пиксель → M1 → M3 → M2 → F')
    fig.savefig('receiver_layout.png', dpi=120, bbox_inches='tight')
    # --- поле ---
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    xs_all = np.array([p[0] for p, r in zip(pix, res) if r]); R = [r for r in res if r]
    axs[0].scatter(xs_all, [r['t'] for r in R], c=[r['n'] / r['N'] for r in R]); axs[0].set_title('Расстояние лучшего фокуса от F, мм'); axs[0].set_xlabel('x пикселя, мм')
    axs[1].scatter(xs_all, [r['img'][0] for r in R], c='k', s=8); axs[1].set_title(f'x изображения (увеличение ≈ {mag:.2f})'); axs[1].set_xlabel('x пикселя, мм')
    axs[2].scatter(xs_all, [r['rx'] for r in R], label='RMS x', s=10); axs[2].scatter(xs_all, [r['ry'] for r in R], label='RMS y', s=10); axs[2].legend(); axs[2].set_title('RMS пятна в плоскости изображения, мм'); axs[2].set_xlabel('x пикселя, мм')
    for ax_ in axs: ax_.grid(alpha=.3)
    fig.savefig('receiver_field.png', dpi=120, bbox_inches='tight')

if __name__ == '__main__': main()
