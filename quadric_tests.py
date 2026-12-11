#!/usr/bin/env python3
"""
Алгоритм проверки: «является ли поверхность зеркала кониковой (квадрикой)?» и каким подклассом:
  сфера ⊂ коника вращения ⊂ общая квадрика ⊃ цилиндр с коникой в сечении;  всё ⊂ произвольная гладкая (квартика).
Тесты (все геометрические, остаток = расстояние до поверхности по Сэмпсону, мкм):
 T1 вложенные подгонки + кросс-валидация по экстраполяции (центр -> периферия)
 T2 инварианты общей квадрики: собственные значения A, ранги 4x4/3x3 матрицы, вырождение λ1≈λ2 (вращение)
 T3 «нормали пересекают ось» (Плюккер, линейная система): ось вращения без предположения о коникe
 T4 меридиан: после поиска оси - коника в (ρ,z), и проверка B≈0, D≈0 (её ось = ось вращения)
 T5 кривизны: измеренные по сплайну κ1,κ2 против предсказанных подогнанной квадрикой
 T6 сингулярный спектр мономов (идеал-тест) с калибровкой на синтетической идеальной конике
Запуск: python quadric_tests.py файл.stp
"""
import sys, os, itertools
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mirror_hypotheses as H
np.set_printoptions(precision=4, suppress=True, linewidth=160)
S0 = 250.0

def exps(d): return [e for e in itertools.product(range(d + 1), repeat=3) if sum(e) <= d]
def mono_grad(P, E):
    M = np.stack([P[:, 0]**e[0] * P[:, 1]**e[1] * P[:, 2]**e[2] for e in E], 1); dM = np.zeros((len(P), 3, len(E)))
    for j, e in enumerate(E):
        for a in range(3):
            if e[a] > 0:
                ee = list(e); ee[a] -= 1; dM[:, a, j] = e[a] * P[:, 0]**ee[0] * P[:, 1]**ee[1] * P[:, 2]**ee[2]
    return M, dM
def sampson(theta, P, E):
    M, dM = mono_grad(P, E); g = M @ theta; gr = np.einsum('nkm,m->nk', dM, theta); return g / np.sqrt((gr**2).sum(1) + 1e-300)
def fit_implicit(P, E, th0=None):
    M, _ = mono_grad(P, E)
    if th0 is None:
        sc = np.linalg.norm(M, axis=0); th0 = np.linalg.svd(M / sc, full_matrices=False)[2][-1] / sc
    th0 = th0 / np.linalg.norm(th0)
    r = least_squares(sampson, th0, args=(P, E), x_scale='jac', max_nfev=300); return r.x / np.linalg.norm(r.x), r
def um(r): return float(np.sqrt(np.mean(r**2)) * S0 * 1000)

def curvature_measured(m, uv):
    Su, Sv = m.S(uv, nu=(1, 0)), m.S(uv, nu=(0, 1)); Suu, Suv, Svv = m.S(uv, nu=(2, 0)), m.S(uv, nu=(1, 1)), m.S(uv, nu=(0, 2))
    n = np.cross(Su, Sv); n /= np.linalg.norm(n, axis=1)[:, None]
    E_, F_, G_ = (Su * Su).sum(1), (Su * Sv).sum(1), (Sv * Sv).sum(1); L, Mx, N = (Suu * n).sum(1), (Suv * n).sum(1), (Svv * n).sum(1)
    den = E_ * G_ - F_**2; K = (L * N - Mx**2) / den; Hm = (E_ * N - 2 * F_ * Mx + G_ * L) / (2 * den); s = np.sqrt(np.maximum(Hm**2 - K, 0))
    return np.sort(np.stack([Hm - s, Hm + s], 1), axis=1), n

def quadric_ABC(theta, E=None):
    """θ (в порядке мономов exps(2)) -> (A 3x3 симметричная, b, c) по явным экспонентам"""
    E = E or exps(2); A = np.zeros((3, 3)); b = np.zeros(3); c = 0.0
    for t, e in zip(theta, E):
        s_ = sum(e)
        if s_ == 0: c = t
        elif s_ == 1: b[int(np.argmax(e))] = t
        elif max(e) == 2: i = int(np.argmax(e)); A[i, i] = t
        else: i, j = [a for a in range(3) if e[a] == 1]; A[i, j] = A[j, i] = t / 2
    return A, b, c

def kappa_quadric(theta, P, nref):
    """главные кривизны (1/ед.) неявной квадрики в точках P; конвенция L = S_uu·n (положительна, если поверхность гнётся к n)"""
    A, b, _ = quadric_ABC(theta); out = []
    for p, nr in zip(P, nref):
        gr = 2 * A @ p + b; n = gr / np.linalg.norm(gr); sg = 1.0 if n @ nr > 0 else -1.0; n = sg * n
        t1 = np.cross(n, [1., 0, 0] if abs(n[0]) < .9 else [0, 1., 0]); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1); T = np.stack([t1, t2], 1)
        out.append(-np.linalg.eigvalsh(sg * (T.T @ (2 * A) @ T) / np.linalg.norm(gr)))
    return np.sort(np.array(out), axis=1)

def plucker_axis(P, D):
    m_i = np.cross(P, D); Mx = np.hstack([m_i, D]); u, s, vt = np.linalg.svd(Mx, full_matrices=False); v = vt[-1]
    l, m = v[:3], v[3:]; m = m - (l @ m) / (l @ l) * l; l_ = l / np.linalg.norm(l); m_ = m / np.linalg.norm(l); PL = np.cross(l_, m_)
    cr = np.cross(D, l_); dist = np.abs(((P - PL) * cr).sum(1)) / np.maximum(np.linalg.norm(cr, axis=1), 1e-12)
    return l_, PL, s, dist

def revolution_fit(X, start):
    """коника вращения, геометрическая подгонка на ЭТОЙ выборке (7 параметров), мультистарт вокруг start"""
    best = None
    for dk in (0, -0.4, 0.4):
        for db in (0, 0.03, -0.03):
            p0 = np.array(start, float); p0[6] += dk; p0[4] += db
            r = least_squares(lambda p: H.conic_res(p[5], p[6], *[(X - p[:3]) @ v for v in H.frame(p[3], p[4])]), p0, x_scale='jac', max_nfev=150)
            if best is None or r.cost < best.cost: best = r
    return best

def battery(X, N, start, with_cyl=False):
    """возвращает словарь показателей тестов на облаке X (мм) с нормалями N"""
    c0 = X.mean(0); P = (X - c0) / S0; out = {}
    rr = np.linalg.norm(X - c0, axis=1); inner = rr < np.percentile(rr, 60); outer = ~inner
    E2, E4 = exps(2), exps(4)
    th_q, _ = fit_implicit(P, E2); th_4, _ = fit_implicit(P, E4)
    Asph = np.c_[2 * P, np.ones(len(P))]; sol = np.linalg.lstsq(Asph, (P**2).sum(1), rcond=None)[0]; Rs = np.sqrt(sol[3] + sol[:3] @ sol[:3])
    out['sphere'] = um(np.linalg.norm(P - sol[:3], axis=1) - Rs)
    rv = revolution_fit(X, start); out['rev'] = um(rv.fun / S0); out['rev_p'] = rv.x
    out['quad'] = um(sampson(th_q, P, E2)); out['quart'] = um(sampson(th_4, P, E4))
    thq_in, _ = fit_implicit(P[inner], E2); th4_in, _ = fit_implicit(P[inner], E4)
    out['quad_in'] = um(sampson(thq_in, P[inner], E2)); out['quad_out'] = um(sampson(thq_in, P[outer], E2))
    out['quart_out'] = um(sampson(th4_in, P[outer], E4))
    rvi = revolution_fit(X[inner], rv.x); out['rev_out'] = um(H.conic_res(rvi.x[5], rvi.x[6], *[(X[outer] - rvi.x[:3]) @ v for v in H.frame(rvi.x[3], rvi.x[4])]) / S0)
    A, _b, _c = quadric_ABC(th_q)
    lam = np.linalg.eigvalsh(A); lam = lam[np.argsort(-np.abs(lam))]; out['lam'] = lam / np.abs(lam).max()
    pr = [abs(lam[i] - lam[j]) / np.abs(lam).max() for i, j in ((0, 1), (0, 2), (1, 2))]; out['lam_pair'] = min(pr)
    l_, PL, sv, dist = plucker_axis(P, N); out['axis'] = l_; out['axis_rms_mm'] = float(np.sqrt(np.mean(dist**2)) * S0); out['axis_sv'] = sv[-4:] / sv[0]
    # меридиан относительно найденной оси
    PLw = PL * S0 + c0; z = (X - PLw) @ l_; rho = np.linalg.norm((X - PLw) - np.outer(z, l_), axis=1); pm = np.c_[rho, z] / S0; pm[:, 1] -= pm[:, 1].mean()
    def conic2(th, Q):
        u, v = Q[:, 0], Q[:, 1]; g = th[0]*u*u + th[1]*u*v + th[2]*v*v + th[3]*u + th[4]*v + th[5]; gu = 2*th[0]*u + th[1]*v + th[3]; gv = th[1]*u + 2*th[2]*v + th[4]; return g / np.sqrt(gu**2 + gv**2 + 1e-300)
    g2 = None
    for th0 in (np.r_[0, 0, 1, 0, 0, -1.], np.r_[1, 0, 0, 0, 0, -1.], np.r_[0.1, 0, 0.5, 0, 1, 0], np.r_[1, .1, 1, .1, .1, -1]):
        try:
            r = least_squares(lambda t: conic2(t / np.linalg.norm(t), pm), th0, x_scale='jac', max_nfev=300)
            if g2 is None or r.cost < g2.cost: g2 = r
        except Exception: pass
    r2 = None
    for p0 in (np.r_[1, 1, 1, 0.], np.r_[1, .2, 1, 0.], np.r_[.1, .5, 1, 0.]):
        try:
            r = least_squares(lambda p: conic2(np.r_[p[0], 0, p[1], 0, p[2], p[3]] / np.linalg.norm(p), pm), p0, x_scale='jac', max_nfev=300)
            if r2 is None or r.cost < r2.cost: r2 = r
        except Exception: pass
    out['mer_gen'] = um(g2.fun); out['mer_rev'] = um(r2.fun)
    def spec(Pp, E):
        Mx, _ = mono_grad(Pp, E); sc = np.linalg.norm(Mx, axis=0); s_ = np.linalg.svd(Mx / sc, compute_uv=False); return s_[::-1] / s_[0]
    out['spec'] = np.log10(spec(P, E4)[:14])
    if with_cyl:
        Nc = np.cov(N.T); r0 = np.linalg.eigh(Nc)[1][:, 0]
        def cyl_res(p, Pp):
            a, b = p[0], p[1]; r = np.array([np.sin(a)*np.cos(b), np.sin(b), np.cos(a)*np.cos(b)]); t1 = np.cross(r, [1, 0, 0] if abs(r[0]) < .9 else [0, 1, 0]); t1 /= np.linalg.norm(t1); t2 = np.cross(r, t1)
            u, v = Pp @ t1, Pp @ t2; th = p[2:8]; gg = th[0]*u*u + th[1]*u*v + th[2]*v*v + th[3]*u + th[4]*v + th[5]; gu = 2*th[0]*u + th[1]*v + th[3]; gv = th[1]*u + 2*th[2]*v + th[4]; return gg / np.sqrt(gu**2 + gv**2 + 1e-300)
        bc = None
        for rr0 in [r0, np.array([1, 0, 0.]), np.array([0, .25, .97])]:
            a0, b0 = np.arcsin(np.clip(rr0[0], -1, 1)), np.arcsin(np.clip(rr0[1], -1, 1))
            for sc in (1, -1):
                try:
                    r = least_squares(cyl_res, np.r_[a0, b0, 1, 0, 1, 0, 0, -0.5 * sc], args=(P,), x_scale='jac', max_nfev=150)
                    if bc is None or r.cost < bc.cost: bc = r
                except Exception: pass
        out['cyl'] = um(bc.fun)
    out['theta_q'] = th_q; out['P'] = P
    return out

def synth_revolution(X, p):
    ex_, ey_, ez_ = H.frame(p[3], p[4]); R = np.stack([ex_, ey_, ez_]); loc = (X - p[:3]) @ R.T; c, k = p[5], p[6]; r2 = loc[:, 0]**2 + loc[:, 1]**2
    z = c * r2 / (1 + np.sqrt(np.maximum(1 - (1 + k) * c * c * r2, 1e-12)))
    Xs = p[:3] + np.c_[loc[:, 0], loc[:, 1], z] @ R
    g = np.stack([c * loc[:, 0], c * loc[:, 1], c * (1 + k) * z - 1], 1) @ R; return Xs, g / np.linalg.norm(g, axis=1)[:, None]

def synth_quadric(X, theta, c0):
    P = (X - c0) / S0; E2 = exps(2)
    for _ in range(8):                                   # проекция на неявную поверхность итерациями Сэмпсона
        M, dM = mono_grad(P, E2); g = M @ theta; gr = np.einsum('nkm,m->nk', dM, theta); P = P - (g / (gr**2).sum(1))[:, None] * gr
    M, dM = mono_grad(P, E2); gr = np.einsum('nkm,m->nk', dM, theta); return P * S0 + c0, gr / np.linalg.norm(gr, axis=1)[:, None]

def run_mirror(name, m, ind_x):
    d, _ = cKDTree(m.boundary3d).query(m.X); idx = np.where(d > 20.0)[0]; rng = np.random.default_rng(0); idx = rng.choice(idx, min(4500, len(idx)), replace=False)
    X, N, uv = m.X[idx], m.n_geo[idx], m.region_uv[idx]
    real = battery(X, N, ind_x, with_cyl=True)
    Xr, Nr = synth_revolution(X, real['rev_p']); idealrev = battery(Xr, Nr, real['rev_p'])
    Xq, Nq = synth_quadric(X, real['theta_q'], X.mean(0)); idealq = battery(Xq, Nq, real['rev_p'])
    cols = (('реальное зеркало', real), ('точная коника вращения', idealrev), ('точная общая квадрика', idealq))
    print(f'\n################ {name}  (внутренняя область, отступ 20 мм от кромки; {len(X)} точек) ################')
    print('остаток по Сэмпсону (мкм RMS)'.ljust(52) + ''.join(c[0].rjust(26) for c in cols))
    def row(label, f): print(label.ljust(52) + ''.join(f(c[1]).rjust(26) for c in cols))
    row('T1 сфера (4 пар.)', lambda r: f'{r["sphere"]:.1f}')
    row('T1 коника вращения (7)', lambda r: f'{r["rev"]:.2f}')
    row('T1 общая квадрика (9)', lambda r: f'{r["quad"]:.2f}')
    row('T1 общая квартика (34)', lambda r: f'{r["quart"]:.2f}')
    row('T1 экстраполяция: коника вращения (центр→край)', lambda r: f'{r["rev_out"]:.1f}')
    row('T1 экстраполяция: общая квадрика (центр→край)', lambda r: f'{r["quad_out"]:.1f}  (вн. {r["quad_in"]:.1f})')
    row('T1 экстраполяция: квартика (центр→край)', lambda r: f'{r["quart_out"]:.0f}')
    print(f'T1 цилиндр с произвольной 2D-коникой (8): {real["cyl"]:.0f} мкм (для реального зеркала)')
    row('T2 |Δλ|/|λmax| лучшей пары (вращение ⇒ 0)', lambda r: f'{r["lam_pair"]:.4f}')
    row('T2 λ-отношения', lambda r: '[' + ' '.join(f'{v:.3f}' for v in r['lam']) + ']')
    row('T3 нормали→ось: RMS расстояние, мм', lambda r: f'{r["axis_rms_mm"]:.3f}')
    row('T3 4 наим. сингулярных (норм.) ×1e3', lambda r: ' '.join(f'{v*1e3:.2f}' for v in r['axis_sv']))
    row('T4 меридиан: общая коника / коника с осью=осью (мкм)', lambda r: f'{r["mer_gen"]:.1f} / {r["mer_rev"]:.1f}')
    row('T6 lg σ[7..12] монометной матрицы (щель при 10?)', lambda r: ' '.join(f'{v:.1f}' for v in r['spec'][7:13]))
    # jackknife по 4 угловым секторам: устойчивость инвариантов
    ang = np.arctan2(*(X - X.mean(0))[:, [1, 2]].T[::-1]) if False else None
    L2 = (X - X.mean(0)); u_, s_, vt_ = np.linalg.svd(L2, full_matrices=False); a2 = np.arctan2(L2 @ vt_[1], L2 @ vt_[0]); blk = np.digitize(a2, [-np.pi/2, 0, np.pi/2])
    jl = []
    for bk in range(4):
        sel = blk != bk; Pb = (X[sel] - X[sel].mean(0)) / S0; thb, _ = fit_implicit(Pb, exps(2)); Ab, _, _ = quadric_ABC(thb); lb = np.linalg.eigvalsh(Ab); lb = lb[np.argsort(-np.abs(lb))]
        jl.append(min(abs(lb[i] - lb[j]) / np.abs(lb).max() for i, j in ((0, 1), (0, 2), (1, 2))))
    print(f'T2 jackknife (4 сектора, по 3/4 данных): |Δλ|/|λmax| лучшей пары = {np.round(jl, 4)}')
    # T5 кривизны
    sub = rng.choice(len(idx), 1200, replace=False); km, nref = curvature_measured(m, uv[sub]); P = real['P']
    kp = kappa_quadric(real['theta_q'], P[sub], nref) / S0; dk = km - kp; rel = np.sqrt(np.mean(dk**2, axis=0)) / np.mean(np.abs(km), axis=0)
    print(f'T5 главные кривизны по сплайну: κ1={km[:,0].mean():.6f}  κ2={km[:,1].mean():.6f} 1/мм (R1={1/km[:,0].mean():.0f}, R2={1/km[:,1].mean():.0f} мм); расхождение с подогнанной квадрикой: κ1 {rel[0]*100:.1f}%, κ2 {rel[1]*100:.1f}%')
    return real

def main():
    fn = sys.argv[1]; M, data, ind, q, res_co, order = H.analyze(fn)
    for n in order: run_mirror(n, M[n], ind[n].x)

if __name__ == '__main__': main()
