#!/usr/bin/env python3
"""
Пакет для Zemax: M1, M3, M2 = коники на ОБЩЕЙ оси (материнские поверхности) + точная поправка Grid Sag,
F = Biconic (цилиндр). Все числа проверяются собственной трассировкой в системе координат Zemax
(рамки всех поверхностей ориентированы одинаково, после зеркала толщина отрицательная).
Запуск: python make_zemax_package.py файл.stp
Нужны рядом: mirror_hypotheses.py, thz_raytrace.py, thz_receiver_trace.py, src/{mirrorlib,stepcore}.py
Выход: папка zemax/
"""
import sys, os, json
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.spatial import cKDTree
from matplotlib.path import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mirror_hypotheses as H
import thz_raytrace as T
from thz_receiver_trace import extract_pixels
np.set_printoptions(precision=4, suppress=True, linewidth=150)
OUT = 'zemax'; os.makedirs(OUT, exist_ok=True)
DELTA = 5.0                                   # шаг сетки Grid Sag, мм

def conic_sag(c, k, x, y):
    r2 = x * x + y * y; return c * r2 / (1 + np.sqrt(np.maximum(1 - (1 + k) * c * c * r2, 1e-12)))

def bic_sag(cx, cy, kx, ky, x, y):
    return (cx * x * x + cy * y * y) / (1 + np.sqrt(np.maximum(1 - (1 + kx) * cx**2 * x * x - (1 + ky) * cy**2 * y * y, 1e-12)))

class Surf:
    """поверхность в рамке (V, R=строки осей): conic/biconic + необязательная поправка (RectBivariateSpline)"""
    def __init__(self, name, V, Rm, cx, cy, kx, ky, resid=None, poly=None):
        self.name, self.V, self.Rm, self.cx, self.cy, self.kx, self.ky, self.resid, self.poly = name, V, Rm, cx, cy, kx, ky, resid, poly
    def sag(self, x, y):
        z = bic_sag(self.cx, self.cy, self.kx, self.ky, x, y)
        if self.resid is not None: z = z + self.resid.ev(x, y)
        return z
    def center(self): return self.V
    def inside(self, X):
        if self.poly is None: return np.ones(len(X), bool)
        l = (X - self.V) @ self.Rm.T; return self.poly.contains_points(l[:, :2])
    def intersect(self, o, d):
        ol = (o - self.V) @ self.Rm.T; dl = d @ self.Rm.T; h = 1e-3
        t = -ol[:, 2] / dl[:, 2]
        for _ in range(30):
            p = ol + t[:, None] * dl; x, y = p[:, 0], p[:, 1]
            g = self.sag(x, y) - p[:, 2]
            gx = (self.sag(x + h, y) - self.sag(x - h, y)) / (2 * h); gy = (self.sag(x, y + h) - self.sag(x, y - h)) / (2 * h)
            dg = gx * dl[:, 0] + gy * dl[:, 1] - dl[:, 2]; step = g / dg; t = t - step
            if np.abs(step).max() < 1e-10: break
        p = ol + t[:, None] * dl; x, y = p[:, 0], p[:, 1]
        gx = (self.sag(x + h, y) - self.sag(x - h, y)) / (2 * h); gy = (self.sag(x, y + h) - self.sag(x, y - h)) / (2 * h)
        nl = np.stack([-gx, -gy, np.ones_like(gx)], 1); nl /= np.linalg.norm(nl, axis=1)[:, None]
        return self.V + p @ self.Rm, nl @ self.Rm, t > 0

def euler_small(Rrel):
    """углы (град) для R = Rz(γ)Ry(β)Rx(α); для малых вторых углов порядок несущественен"""
    b = -np.arcsin(np.clip(Rrel[2, 0], -1, 1)); a = np.arctan2(Rrel[2, 1], Rrel[2, 2]); g = np.arctan2(Rrel[1, 0], Rrel[0, 0])
    return np.degrees([a, b, g])

def write_grid(fname, nx, ny, d, xdec, ydec, Z, DX, DY, DXY, nod, xfast=True):
    with open(fname, 'w') as f:
        f.write(f'{nx} {ny} {d:.6f} {d:.6f} 0 {xdec:.6f} {ydec:.6f}\n')
        idx = [(i, j) for j in range(ny) for i in range(nx)] if xfast else [(i, j) for i in range(nx) for j in range(ny)]
        for i, j in idx:
            f.write(f'{Z[j,i]:.9e} {DX[j,i]:.9e} {DY[j,i]:.9e} {DXY[j,i]:.9e} {int(nod[j,i])}\n')

def main():
    fn = sys.argv[1]
    M, data, ind, q, res_co, order = H.analyze(fn)
    P0 = np.array([q[0], q[1], 0.]); ex, ey, ez = H.frame(q[2], q[3])
    zZ = -ez; xZ, yZ = ey, ex
    if xZ[0] < 0: xZ, yZ = -xZ, -yZ
    assert np.allclose(np.cross(xZ, yZ), zZ, atol=1e-9)
    Rm = np.stack([xZ, yZ, zZ])
    mir = {}
    for i, n in enumerate(order):
        s, c, k = q[4 + 3 * i:7 + 3 * i]; mir[n] = dict(s=s, c_Z=-c, R_Z=-1 / c, k=k, V=P0 + s * ez)
    S = T.build(fn); M1e, M3e, M2e, Fe = S; exact = {'M1': M1e, 'M3': M3e, 'M2': M2e}
    # ---------------- сетки Grid Sag (остаток над коникой и полный sag)
    surfs = {}; report = {}
    for n in order:
        m = M[n]; mi = mir[n]; V = mi['V']
        L = (m.X - V) @ Rm.T                                   # точки области грани в локальной рамке
        xmin, xmax, ymin, ymax = L[:, 0].min(), L[:, 0].max(), L[:, 1].min(), L[:, 1].max()
        xc, yc = round((xmin + xmax) / 2 / DELTA) * DELTA, round((ymin + ymax) / 2 / DELTA) * DELTA
        nx = int(np.ceil((xmax - xmin) / DELTA)) + 5; ny = int(np.ceil((ymax - ymin) / DELTA)) + 5
        nx += (nx + 1) % 2; ny += (ny + 1) % 2                 # нечётные, центральный узел = (xdec, ydec)
        gx = xc + (np.arange(nx) - (nx - 1) / 2) * DELTA; gy = yc + (np.arange(ny) - (ny - 1) / 2) * DELTA
        GX, GY = np.meshgrid(gx, gy)                           # [j(y), i(x)]
        tree = cKDTree(L[:, :2]); _, nn = tree.query(np.c_[GX.ravel(), GY.ravel()]); uv = m.region_uv[nn].copy()
        tgt = np.c_[GX.ravel(), GY.ravel()]
        for _ in range(40):                                    # Ньютон: (x,y)(u,v) = узел сетки
            Sx = m.S(uv) - V; Su = m.S(uv, nu=(1, 0)); Sv = m.S(uv, nu=(0, 1))
            xy = np.c_[Sx @ xZ, Sx @ yZ]; J = np.stack([np.c_[Su @ xZ, Sv @ xZ], np.c_[Su @ yZ, Sv @ yZ]], 1)
            dx = np.linalg.solve(J, (tgt - xy)[..., None])[..., 0]; uv = uv + dx
            if np.abs(dx).max() < 1e-12: break
        Sx = m.S(uv) - V; Su = m.S(uv, nu=(1, 0)); Sv = m.S(uv, nu=(0, 1))
        err = np.abs(np.c_[Sx @ xZ, Sx @ yZ] - tgt).max(1)
        zc = Sx @ zZ
        Jxy = np.stack([np.c_[Su @ xZ, Sv @ xZ], np.c_[Su @ yZ, Sv @ yZ]], 1)
        zu, zv = Su @ zZ, Sv @ zZ; det = Jxy[:, 0, 0] * Jxy[:, 1, 1] - Jxy[:, 0, 1] * Jxy[:, 1, 0]
        zx = (zu * Jxy[:, 1, 1] - zv * Jxy[:, 1, 0]) / det; zy = (-zu * Jxy[:, 0, 1] + zv * Jxy[:, 0, 0]) / det
        valid = (err < 1e-6) & np.all((uv > 0) & (uv < 1), 1) & m.in_region_uv(uv)
        shp = GX.shape; Z = zc.reshape(shp); DXf = zx.reshape(shp); DYf = zy.reshape(shp); nod = ~valid.reshape(shp)
        c0, k0 = mi['c_Z'], mi['k']; h = 1e-4
        zb = conic_sag(c0, k0, GX, GY); zbx = (conic_sag(c0, k0, GX + h, GY) - conic_sag(c0, k0, GX - h, GY)) / (2 * h)
        zby = (conic_sag(c0, k0, GX, GY + h) - conic_sag(c0, k0, GX, GY - h)) / (2 * h)
        Rz, Rx_, Ry_ = Z - zb, DXf - zbx, DYf - zby
        for arr in (Z, DXf, DYf, Rz, Rx_, Ry_): arr[nod] = 0.0
        def mixed(A, dx_=DELTA): return np.gradient(np.gradient(A, dx_, axis=1), dx_, axis=0)
        # смешанная производная: из dz/dx по y
        DXY_full = np.gradient(DXf, DELTA, axis=0); DXY_res = np.gradient(Rx_, DELTA, axis=0)
        DXY_full[nod] = 0; DXY_res[nod] = 0
        for tag, (A, B, C, D_) in {'full': (Z, DXf, DYf, DXY_full), 'resid': (Rz, Rx_, Ry_, DXY_res)}.items():
            for xf in (True, False):
                write_grid(f'{OUT}/{n}_{tag}_{"xfast" if xf else "yfast"}.dat', nx, ny, DELTA, xc, yc, A, B, C, D_, nod, xf)
        # интерполянт поправки для проверочной трассировки
        Rfill = Rz.copy(); 
        if nod.any():                                          # заполнить узлы без данных ближайшими валидными
            vj, vi = np.where(~nod); tt = cKDTree(np.c_[vi, vj]); bj, bi = np.where(nod); _, ii = tt.query(np.c_[bi, bj]); Rfill[bj, bi] = Rz[vj[ii], vi[ii]]
        resid = RectBivariateSpline(gx, gy, Rfill.T, kx=3, ky=3)
        # граница апертуры в локальной рамке
        bnd = ((m.boundary3d - V) @ Rm.T)[:, :2]; poly = Path(bnd)
        surfs[n] = Surf(n, V, Rm, c0, c0, k0, k0, resid, poly)
        report[n] = dict(R_Zemax=mi['R_Z'], conic=k0, vertex_global=V.tolist(), s_axis=mi['s'], grid=dict(nx=nx, ny=ny, delta=DELTA, xdec=xc, ydec=yc),
                         aperture_bbox_local=dict(x=[xmin, xmax], y=[ymin, ymax]), resid_rms_um=float(Rz[~nod].std() * 1000), resid_pv_um=float(np.ptp(Rz[~nod]) * 1000),
                         resid_max_um=float(np.abs(Rz[~nod]).max() * 1000), full_sag_range_mm=[float(Z[~nod].min()), float(Z[~nod].max())], newton_err_max=float(err[valid].max()),
                         valid_fraction=float(valid.mean()))
        # контрольные точки
        cps = []
        for (px, py) in ((xc, yc), (xc + 50, yc), (xc - 50, yc), (xc, yc + 50), (xc, yc - 50)):
            j = int(round((py - gy[0]) / DELTA)); i = int(round((px - gx[0]) / DELTA))
            cps.append(dict(x=float(gx[i]), y=float(gy[j]), sag_full=float(Z[j, i]), sag_conic=float(zb[j, i]), sag_resid=float(Rz[j, i])))
        report[n]['checkpoints'] = cps
    # ---------------- F (Biconic, цилиндр)
    F, xF, yF, zF = Fe, None, None, Fe.n0
    xF = F.ad - (F.ad @ zF) * zF; xF /= np.linalg.norm(xF); yF = np.cross(zF, xF)
    RF = np.stack([xF, yF, zF])
    # ---------------- глобальные положения и повороты относительно рамки Zemax (рамка M1 = опорная)
    V1 = mir['M1']['V']; Vloc = lambda X: Rm @ (X - V1)
    pres = []
    # приёмник (объект)
    bott, a = extract_pixels(fn); pix_e = bott - a * 10.0   # вход кармана
    pc = pix_e.mean(0)
    # главный луч: от центра линейки в центр области M1 (точные сплайны)
    c1 = M1e.center(); d0 = (c1 - pc) / np.linalg.norm(c1 - pc)
    path, alive, oo, dd = T.trace(S, pc[None], d0[None]); hits = [p[0] for p in path[1:]]
    # входное направление на каждой поверхности и углы падения
    dirs = [d0]; o_ = pc[None]; d_ = d0[None]; aoi = []
    for s_ in S:
        X, n, ok = s_.intersect(o_, d_); aoi.append(float(np.degrees(np.arccos(abs(float(n[0] @ d_[0])))))); d_ = T.reflect(d_, n); o_ = X; dirs.append(d_[0])
    d_out = dirs[-1]
    # положение F относительно вершины M2 (в рамке Zemax)
    V2 = mir['M2']['V']; Tf = Rm @ (F.c - V2)
    RFrel = Rm @ RF.T                                       # столбцы = оси рамки F в координатах Zemax; R_rel = Rm @ [xF yF zF]
    RFrel = np.stack([Rm @ xF, Rm @ yF, Rm @ zF], 1)
    angF = euler_small(RFrel)
    # плоскость изображения: перпендикулярна выходному лучу, на расстоянии D от центра F
    zI = d_out; xI = np.array([1., 0, 0]) - zI * zI[0]; xI /= np.linalg.norm(xI); yI = np.cross(zI, xI)
    RIrel = np.stack([RF @ xI, RF @ yI, RF @ zI], 1)        # рамка изображения в рамке F
    angI = euler_small(RIrel)
    # объект: пиксели в рамке Zemax относительно вершины M1
    PL = (pix_e - V1) @ Rm.T; z_obj = float(PL[:, 2].mean())
    np.savetxt(f'{OUT}/pixels_object_plane.csv', np.c_[PL, (bott - a * 0.0 - V1) @ Rm.T], delimiter=',',
               header='x_entrance,y_entrance,z_entrance,x_bottom,y_bottom,z_bottom  (рамка Zemax, начало = вершина M1, мм; z<0 = перед M1)', comments='')
    # ---------------- проверочная трассировка: модель Zemax против точных сплайнов
    Fsurf = Surf('F', F.c, RF, 0.0, -1.0 / F.R, 0.0, 0.0, None, None)
    Fsurf.poly = Path(np.array([[-330, -283], [330, -283], [330, 283], [-330, 283]]))
    chain_z = [surfs['M1'], surfs['M3'], surfs['M2'], Fsurf]
    def cone(p, na, n=9):
        ey_ = np.cross(d0, [1., 0, 0]); ey_ /= np.linalg.norm(ey_); ex_ = np.cross(ey_, d0)
        g = np.linspace(-na, na, n); A, B = np.meshgrid(g, g); mm = A**2 + B**2 <= na**2
        dd_ = (c1 - p); dd_ /= np.linalg.norm(dd_); ey2 = np.cross(dd_, [1., 0, 0]); ey2 /= np.linalg.norm(ey2); ex2 = np.cross(ey2, dd_)
        d = dd_ + np.outer(A[mm], ex2) + np.outer(B[mm], ey2); d /= np.linalg.norm(d, axis=1)[:, None]; return np.tile(p, (len(d), 1)), d
    Dimg = 2000.0; ref = F.c + Dimg * d_out
    def plane_hit(o, d):
        s = ((ref - o) @ d_out) / (d @ d_out); return o + s[:, None] * d
    def trace_plain(chain, o, d):
        alive = np.ones(len(o), bool)
        for s_ in chain:
            X, n, ok = s_.intersect(o, d); alive &= ok & s_.inside(X); d = T.reflect(d, n); o = X
        return o, d, alive
    cmp_rows = []
    for i in np.argsort(pix_e[:, 0])[::5]:
        o, d = cone(pix_e[i], 0.06)
        oe, de, ae = trace_plain(S, o, d); oz, dz, az = trace_plain(chain_z, o, d)
        ok = ae & az
        if ok.sum() < 10: continue
        Xe, Xz = plane_hit(oe[ok], de[ok]), plane_hit(oz[ok], dz[ok])
        cmp_rows.append((float(pix_e[i, 0]), float(np.linalg.norm(Xe - Xz, axis=1).max()), float(np.linalg.norm(Xe.mean(0) - Xz.mean(0))), int(ok.sum()), len(o)))
    # ---------------- сводка
    pres = dict(
        frame_Zemax=dict(x=xZ.tolist(), y=yZ.tolist(), z=zZ.tolist(), origin_axis_point=P0.tolist(), note='начало рамки = вершина M1; z вдоль света на входе'),
        surfaces=[
            dict(n='OBJ', note='плоскость входа карманов приёмника', thickness_to_M1=-z_obj),
            dict(n='M1', type='Standard+GridSag', R=mir['M1']['R_Z'], k=mir['M1']['k'], mirror=True, thickness_to_next=-(mir['M3']['s'] - mir['M1']['s'])),
            dict(n='M3', type='Standard+GridSag', R=mir['M3']['R_Z'], k=mir['M3']['k'], mirror=True, thickness_to_next=-(mir['M2']['s'] - mir['M3']['s'])),
            dict(n='M2', type='Standard+GridSag', R=mir['M2']['R_Z'], k=mir['M2']['k'], mirror=True, thickness_to_CB=float(Tf[2])),
            dict(n='CB_F', decenter_x=float(Tf[0]), decenter_y=float(Tf[1]), tilt_xyz_deg=angF.tolist(), note='после CB - поверхность F (Biconic), толщина 0'),
            dict(n='F', type='Biconic', R_y=-F.R, R_x=0, mirror=True, tilt_axis='X через центр поверхности (ось цапф)', aperture=dict(x_half=330, y_half=283, corner_R=150)),
            dict(n='CB_IMG', note=f'толщина F→CB = dz, decenter Y = dy (для D={Dimg:.0f} мм: dz,dy ниже), tilt X = beta',
                 D_unit_vector_in_F_frame=(RF @ d_out).tolist(), tilt_xyz_deg=angI.tolist()),
        ],
        AOI_deg=dict(zip(['M1', 'M3', 'M2', 'F'], aoi)),
        chief_ray_global=dict(start=pc.tolist(), d0=d0.tolist(), hits=[h_.tolist() for h_ in hits], d_out=d_out.tolist()),
        F=dict(R_cyl=F.R, center=F.c.tolist(), axis_dir=F.ad.tolist(), normal_to_beam_side=zF.tolist()),
        mirrors=report, check_zemax_vs_exact=dict(Dimg=Dimg, rows=cmp_rows, columns='x_pix, max|Δ| на 2 м, Δ центров, лучей ok, лучей'))
    json.dump(pres, open(f'{OUT}/prescription.json', 'w'), indent=1, ensure_ascii=False)
    # ---------------- печать
    print('\n===== РАМКА ZEMAX (начало = вершина M1) =====')
    print('x_Z =', xZ.round(4), ' y_Z =', yZ.round(4), ' z_Z =', zZ.round(4))
    print('\n===== ПРЕСКРИПЦИЯ (последовательный режим) =====')
    print(f'OBJ  толщина до M1 = {-z_obj:.3f} мм (плоскость входа карманов; пиксели в zemax/pixels_object_plane.csv)')
    for n in order:
        mi = mir[n]; r = report[n]
        t = {'M1': pres['surfaces'][1]['thickness_to_next'], 'M3': pres['surfaces'][2]['thickness_to_next'], 'M2': float(Tf[2])}[n]
        print(f'{n}: Standard  R={mi["R_Z"]:.3f}  k={mi["k"]:.4f}  зеркало  толщина после = {t:.3f}   | апертура (в рамке вершины): x {r["aperture_bbox_local"]["x"][0]:.1f}..{r["aperture_bbox_local"]["x"][1]:.1f}  y {r["aperture_bbox_local"]["y"][0]:.1f}..{r["aperture_bbox_local"]["y"][1]:.1f}')
        print(f'     Grid Sag: {n}_resid_*.dat  nx={r["grid"]["nx"]} ny={r["grid"]["ny"]} шаг {DELTA} xdec={r["grid"]["xdec"]:.1f} ydec={r["grid"]["ydec"]:.1f};  поправка rms={r["resid_rms_um"]:.1f} мкм, макс {r["resid_max_um"]:.0f} мкм')
    print(f'CB_F: decenter X={Tf[0]:.3f} Y={Tf[1]:.3f}; tilt X,Y,Z = {angF.round(3)} град')
    print(f'F: Biconic  R_y={-F.R:.1f}  R_x=∞(0)  зеркало; апертура 660 x 566, скругление 150')
    print(f'CB_IMG: tilt X,Y,Z = {angI.round(3)} град; направление выходного луча в рамке F = {(RF @ d_out).round(4)}  (F→изобр.: dz,dy = D*(этот вектор))')
    print('AOI (град):', {k: round(v, 2) for k, v in pres['AOI_deg'].items()})
    print('\n===== ПРОВЕРКА: модель Zemax (коника+Grid Sag+Biconic) против точных сплайнов, плоскость на 2000 мм =====')
    print(' x_pix   max|Δ| луча   Δ центров   лучей')
    for r in cmp_rows: print(f'{r[0]:7.1f}  {r[1]:9.4f} мм  {r[2]:8.4f} мм   {r[3]}/{r[4]}')
    print('\n===== КОНТРОЛЬНЫЕ ТОЧКИ Grid Sag (в рамке вершины зеркала) =====')
    for n in order:
        print(n); 
        for c in report[n]['checkpoints']: print(f'   x={c["x"]:8.2f} y={c["y"]:8.2f}  sag_полный={c["sag_full"]:10.5f}  коника={c["sag_conic"]:10.5f}  поправка={c["sag_resid"]*1000:8.2f} мкм')

if __name__ == '__main__':
    main()
