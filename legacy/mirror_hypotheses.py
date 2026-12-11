#!/usr/bin/env python3
"""
Проверка гипотез о форме зеркал M1, M3, M2 (по ходу луча): независимые коники, коаксиальные коники
(классический TMA), сферы/параболоиды, чётность по X, XY-полиномы. Остаток считается как расстояние
до поверхности (геометрически), а не по z. Точки берутся из ТОЧНОЙ области грани в (u,v)
(mirrorlib/stepcore - файлы из ваших загрузок; положите их рядом или в ./src).
Запуск: python mirror_hypotheses.py файл.stp
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))
import numpy as np
from scipy.optimize import least_squares
import stepcore as sc
from mirrorlib import SplineMirror
np.set_printoptions(precision=4, suppress=True, linewidth=150)

def frame(a, b):
    z = np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)]); z /= np.linalg.norm(z)
    t = np.array([1., 0, 0]) if abs(z[0]) < .9 else np.array([0, 1., 0])
    x = np.cross(t, z); x /= np.linalg.norm(x); return x, np.cross(z, x), z

def conic_res(c, k, x, y, z):              # расстояние до коники c(x²+y²+(1+k)z²)=2z в первом порядке
    g = c * (x * x + y * y + (1 + k) * z * z) - 2 * z
    return g / np.sqrt((2 * c * x)**2 + (2 * c * y)**2 + (2 * c * (1 + k) * z - 2)**2)

def load(fn):
    ents = sc.read_step(fn); sol = [k for k, v in ents.items() if v.startswith('MANIFOLD_SOLID_BREP')]
    ms = []
    for s in sol:
        if any(sc.kind(ents, sc.face_surface(ents, f)[0]).startswith('B_SPLINE_SURFACE') for f in sc.solid_faces(ents, s)):
            ms.append(SplineMirror(ents, s, f'solid{s}'))
    # порядок по ходу луча: M1 (Y наибольшая), M3 (средняя), M2 (нижняя)
    ms.sort(key=lambda m: -m.X.mean(0)[1])
    for m, n in zip(ms, ('M1', 'M3', 'M2')): m.name = n
    return {m.name: m for m in ms}

def fit_indep(X, p0):
    f = lambda p: conic_res(p[5], p[6], *[(X - p[:3]) @ v for v in frame(p[3], p[4])])
    return least_squares(f, p0, x_scale='jac', loss='soft_l1', f_scale=0.1, max_nfev=600)

def analyze(fn):
    M = load(fn)
    data = {n: M[n].X[::4] for n in M}
    print('точек (точная область грани):', {n: len(M[n].X) for n in M})
    print('сторона кривизны относительно подложки (из mirrorlib):', {n: ('вогнутое' if M[n].concave_outside else 'ВЫПУКЛОЕ') for n in M})
    # --- H0 независимые коники
    print('\n== H0: независимая коника на зеркало')
    ind = {}
    for n in M:
        X = data[n]; no = M[n].mean_n_out; ctr = X.mean(0)
        R0 = M[n].sphere_R0; sgn = 1 if M[n].concave_outside else -1
        axis = no * sgn                                    # вогнутая: центр кривизны на стороне n_out; выпуклая: против неё
        axis = axis / np.linalg.norm(axis); a0, b0 = np.arcsin(axis[0]), np.arcsin(axis[1])
        axis_sign = 1 if axis[2] > 0 else -1
        # мультистарт: ось материнской поверхности внеосевого сегмента может быть наклонена на десятки градусов
        # от нормали в центре - перебираем наклон оси в плоскости схемы и k, затем уточняем лучших
        cands = []
        Xs = X[::3]
        for b_ in np.linspace(-0.5, 0.5, 11):
            for k_ in (-1.2, -0.4, 0.3):
                p0 = np.r_[ctr, 0.0, b_, np.sign(axis[2]) / R0, k_] if False else np.r_[ctr, 0.0, b_, 1 / R0, k_]
                try:
                    r = fit_indep(Xs, p0); r.p0 = p0; cands.append(r)
                except Exception: pass
        cands.sort(key=lambda r: r.cost); best = None
        for r in cands[:3]:
            r2 = fit_indep(X, r.x)
            if best is None or r2.cost < best.cost: best = r2
        ind[n] = best; p = best.x
        print(f'{n}: R={1/p[5]:8.1f}  k={p[6]:6.3f}  rms={best.fun.std()*1000:5.1f} мкм  p95={np.percentile(np.abs(best.fun),95)*1000:4.0f}  наклон оси вокруг Y (из плоскости симметрии)={np.degrees(p[3]):5.2f}°')
    # --- H1 общая ось
    print('\n== H1: общая ось (классический TMA: соосные материнские поверхности)')
    order = ('M1', 'M3', 'M2')
    ez0 = np.mean([frame(ind[n].x[3], ind[n].x[4])[2] for n in order], axis=0); ez0 /= np.linalg.norm(ez0)
    def res_co(q):
        ex, ey, ez = frame(q[2], q[3]); out = []
        for i, n in enumerate(order):
            s, c, k = q[4 + 3 * i:7 + 3 * i]; V = np.array([q[0], q[1], 0.]) + s * ez; d = data[n] - V
            out.append(conic_res(c, k, d @ ex, d @ ey, d @ ez))
        return np.concatenate(out)
    q0 = [0, 77, np.arcsin(ez0[0]), np.arcsin(ez0[1])]
    for n in order: q0 += [ind[n].x[:3] @ ez0, ind[n].x[5], ind[n].x[6]]
    best = None
    for dxy in [(0, 77), (30, 77), (-30, 77), (0, 0), (0, 150)]:
        q = np.array(q0, float); q[:2] = dxy
        r = least_squares(res_co, q, x_scale='jac', loss='soft_l1', f_scale=0.1, max_nfev=800)
        if best is None or r.cost < best.cost: best = r
    q = best.x; ex, ey, ez = frame(q[2], q[3])
    print('ось: направление', ez.round(4), ' наклон оси к плоскости YZ вокруг Y: %.3f°' % np.degrees(q[2]))
    for i, n in enumerate(order):
        s, c, k = q[4 + 3 * i:7 + 3 * i]; print(f'  {n}: R={1/c:8.1f}  k={k:6.3f}  вершина по оси s={s:7.1f} мм')
    print(f'  СКО: коаксиально {best.fun.std()*1000:.1f} мкм vs независимо {np.concatenate([ind[n].fun for n in order]).std()*1000:.1f} мкм')
    print('  расстояния между вершинами по оси: M1→M3 %.1f, M3→M2 %.1f мм' % (q[7] - q[4], q[10] - q[7]))
    # --- H1b: фиксированные k
    for kfix, name in ((0., 'сферы'), (-1., 'параболоиды')):
        def r2(p):
            qq = q.copy(); qq[:4] = p[:4]
            for i in range(3): qq[4 + 3 * i] = p[4 + 2 * i]; qq[5 + 3 * i] = p[5 + 2 * i]; qq[6 + 3 * i] = kfix
            return res_co(qq)
        p0 = np.r_[q[:4], q[4], q[5], q[7], q[8], q[10], q[11]]
        r = least_squares(r2, p0, x_scale='jac', loss='soft_l1', f_scale=0.1, max_nfev=500)
        print(f'  коаксиальные {name}: СКО {r.fun.std()*1000:.1f} мкм')
    # --- профиль k
    print('\n== жёсткость k: СКО при фиксированном k_i (остальное свободно)')
    for i, n in enumerate(order):
        ks = q[6 + 3 * i] + np.array([-.6, -.3, 0, .3, .6]); out = []
        for kk in ks:
            idx = [j for j in range(len(q)) if j != 6 + 3 * i]
            def f(p):
                qq = q.copy(); qq[idx] = p; qq[6 + 3 * i] = kk; return res_co(qq)
            out.append(least_squares(f, q[idx], x_scale='jac', loss='soft_l1', f_scale=0.1, max_nfev=150).fun.std() * 1000)
        print(f'  {n}: k={np.round(ks,2)} -> СКО мкм {np.round(out,1)}')
    # --- чётность по X и XY-полиномы (локальные: x_loc - в плоскости схемы, y_loc = глобальный X)
    print('\n== остаток над коаксиальной коникой: XY-полином, все члены / только чётные по X')
    for i, n in enumerate(order):
        s, c, k = q[4 + 3 * i:7 + 3 * i]; V = np.array([q[0], q[1], 0.]) + s * ez; d = data[n] - V
        x, y, z = d @ ex, d @ ey, d @ ez
        e = z - c * (x * x + y * y) / (1 + np.sqrt(np.maximum(1 - (1 + k) * c * c * (x * x + y * y), 1e-9)))
        xs = (x - x.mean()) / (np.ptp(x) / 2); ys = y / (np.ptp(y) / 2); line = f'{n}: после коники {e.std()*1000:5.1f} мкм |'
        for deg in (4, 6, 8, 10):
            full = [(a, b) for a in range(deg + 1) for b in range(deg + 1 - a)]; ev = [(a, b) for a, b in full if b % 2 == 0]
            out = []
            for T in (full, ev):
                A = np.stack([xs**a * ys**b for a, b in T], 1); cf = np.linalg.lstsq(A, e, rcond=None)[0]; out.append((e - A @ cf).std() * 1000)
            line += f' ст.{deg}: {out[0]:4.1f}/{out[1]:4.1f}'
        print(line, ' (все/чётные по X, мкм)')
    return M, data, ind, q, res_co, order

def main():
    analyze(sys.argv[1])

if __name__ == '__main__': main()
