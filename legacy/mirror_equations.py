#!/usr/bin/env python3
"""Уравнения зеркал в глобальных координатах STEP: (1) коники вращения на общей оси, (2) общие квадрики.
Запуск: python mirror_equations.py файл.stp  -> mirror_equations.md / .json"""
import sys, os, json
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mirror_hypotheses as H
import quadric_tests as Q
np.set_printoptions(precision=6, suppress=True, linewidth=150)

def poly_coeffs_revolution(V, e, R, k):
    """(X-V)² + k[e·(X-V)]² - 2R e·(X-V) = 0  ->  коэффициенты x²,y²,z²,xy,xz,yz,x,y,z,1"""
    ee = np.outer(e, e); A = np.eye(3) + k * ee; b = -2 * A @ V - 2 * R * e; c = V @ A @ V + 2 * R * (e @ V)
    return np.array([A[0, 0], A[1, 1], A[2, 2], 2 * A[0, 1], 2 * A[0, 2], 2 * A[1, 2], *b, c])

def eval_poly(co, X):
    x, y, z = X.T; return co[0]*x*x + co[1]*y*y + co[2]*z*z + co[3]*x*y + co[4]*x*z + co[5]*y*z + co[6]*x + co[7]*y + co[8]*z + co[9]

def main():
    fn = sys.argv[1]; M, data, ind, q, res_co, order = H.analyze(fn)
    P0 = np.array([q[0], q[1], 0.]); ex, ey, ez = H.frame(q[2], q[3]); out = {'axis_e': ez.tolist(), 'axis_point': P0.tolist(), 'mirrors': {}}
    md = ['# Уравнения зеркал (глобальные координаты STEP, мм)\n',
          'Общая ось e = (%.6f, %.6f, %.6f), проходит через (%.3f, %.3f, 0).\n' % (*ez, P0[0], P0[1]),
          'Коника вращения: **(X−V)² + k·[e·(X−V)]² − 2R·[e·(X−V)] = 0**, где V — вершина на оси, R — радиус при вершине, k — коническая постоянная.',
          'Явно: z_loc = c·r²/(1+√(1−(1+k)c²r²)), c = 1/R, где z_loc = e·(X−V), r² = |X−V|² − z_loc².\n']
    for i, n in enumerate(order):
        s, c, k = q[4 + 3 * i:7 + 3 * i]; R = 1 / c; V = P0 + s * ez
        co = poly_coeffs_revolution(V, ez, R, k)
        X = data[n]; g = eval_poly(co, X); gr = np.stack([2*co[0]*X[:,0] + co[3]*X[:,1] + co[4]*X[:,2] + co[6], 2*co[1]*X[:,1] + co[3]*X[:,0] + co[5]*X[:,2] + co[7], 2*co[2]*X[:,2] + co[4]*X[:,0] + co[5]*X[:,1] + co[8]], 1)
        rms_um = float(np.sqrt(np.mean((g / np.linalg.norm(gr, axis=1))**2)) * 1000)
        # проверка эквивалентности записи в локальных координатах
        d_ = X - V; zl = d_ @ ez; chk = np.abs(((d_ * d_).sum(1) + k * zl**2 - 2 * R * zl) - g).max()
        a_ax = R / (1 + k) if abs(1 + k) > 1e-9 else np.inf; Cc = V + a_ax * ez
        typ = 'вытянутый эллипсоид вращения' if -1 < k < 0 else ('сплюснутый эллипсоид' if k > 0 else ('параболоид' if abs(k + 1) < 1e-9 else 'двуполостный гиперболоид'))
        if k == 0: typ = 'сфера'
        semi = dict(A=abs(R / (1 + k)), B=R / np.sqrt(abs(1 + k)))
        # общая квадрика (9 параметров) по внутренней области
        m = M[n]; d, _ = cKDTree(m.boundary3d).query(m.X); idx = np.where(d > 20)[0]; rng = np.random.default_rng(0); idx = rng.choice(idx, min(6000, len(idx)), replace=False)
        Xi = m.X[idx]; c0 = Xi.mean(0); P = (Xi - c0) / Q.S0; th, _ = Q.fit_implicit(P, Q.exps(2)); A3, b3, cc3 = Q.quadric_ABC(th)
        # перевод в глобальные: P=(X-c0)/S0  ->  Q(X)
        Ag = A3 / Q.S0**2; bg = b3 / Q.S0 - 2 * Ag @ c0; cg = cc3 + c0 @ Ag @ c0 - (b3 / Q.S0) @ c0
        gl = np.array([Ag[0,0], Ag[1,1], Ag[2,2], 2*Ag[0,1], 2*Ag[0,2], 2*Ag[1,2], *bg, cg]); gl = gl / np.abs(gl[:3]).max()
        rms_q = Q.um(Q.sampson(th, P, Q.exps(2)))
        lam = np.linalg.eigvalsh(Ag); lam = lam[np.argsort(-np.abs(lam))]
        out['mirrors'][n] = dict(V=V.tolist(), R=R, k=float(k), type=typ, center_on_axis=Cc.tolist(), semi_axes=semi, poly_revolution=co.tolist(), rms_um_full_region=rms_um,
                                  general_quadric=gl.tolist(), general_lambda_ratios=(lam / np.abs(lam).max()).tolist(), general_rms_um_interior=rms_q, check_max_diff=float(chk))
        sg = ' + '.join(f'{v:+.6e}·{t}' for v, t in zip(co, ['x²', 'y²', 'z²', 'xy', 'xz', 'yz', 'x', 'y', 'z', '1']))
        md += [f'\n## {n}\n', f'- V = ({V[0]:.3f}, {V[1]:.3f}, {V[2]:.3f}),  R = {R:.3f},  k = {k:.4f}  → {typ}',
               f'- центр кривизны на оси: V + R·e = ({(V+R*ez)[0]:.1f}, {(V+R*ez)[1]:.1f}, {(V+R*ez)[2]:.1f});  центр квадрики: ({Cc[0]:.1f}, {Cc[1]:.1f}, {Cc[2]:.1f})',
               f'- полуоси (в каноническом виде (z−z_c)²/A² ± ρ²/B² = 1): A = {semi["A"]:.1f}, B = {semi["B"]:.1f}',
               f'- развёрнуто: {sg} = 0  (|Δ| к локальной записи ≤ {chk:.1e})',
               f'- расстояние точек поверхности до этой квадрики: RMS {rms_um:.1f} мкм (вся область грани)',
               f'- **общая квадрика** (9 пар., по внутренней области, нормировка max|коэфф. при x²,y²,z²| = 1): {np.array2string(gl, precision=6)}; отношения собств. значений A: {np.array2string(lam/np.abs(lam).max(), precision=4)}; RMS {rms_q:.1f} мкм']
    # чувствительность типа к k: фиксируем k и пересчитываем
    md.append('\n## Насколько определён тип (профиль k, СКО по всей области грани, мкм)\n')
    for i, n in enumerate(order):
        row = []
        for kk in (-1.0, 0.0, q[6 + 3 * i]):
            idx2 = [j for j in range(len(q)) if j != 6 + 3 * i]
            def f(p):
                qq = q.copy(); qq[idx2] = p; qq[6 + 3 * i] = kk; return res_co(qq)
            r = least_squares(f, q[idx2], x_scale='jac', loss='soft_l1', f_scale=0.1, max_nfev=200); row.append(r.fun.std() * 1000)
        md.append(f'- {n}: k = −1 (параболоид) → {row[0]:.1f};  k = 0 (сфера) → {row[1]:.1f};  k = {q[6+3*i]:.3f} (подгонка) → {row[2]:.1f}')
        out['mirrors'][n]['rms_k_fixed'] = dict(k_minus1=row[0], k_zero=row[1], k_fit=row[2])
    open('mirror_equations.md', 'w', encoding='utf8').write('\n'.join(md)); json.dump(out, open('mirror_equations.json', 'w'), indent=1)
    print('\n'.join(md))

if __name__ == '__main__': main()
