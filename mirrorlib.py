#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mirrorlib.py — извлечение геометрии зеркал из STEP + локальные системы координат.

Этап 1: точная B-spline поверхность через scipy.interpolate.NdBSpline
        (узлы с кратностями; контрольные точки — НЕ облако).
Этап 2: область грани строится в (u,v): рёбра внешней петли проецируются
        на поверхность (Ньютон от ближайшей точки грубой сетки), полигон
        в параметрическом пространстве (НЕ выпуклая оболочка в 3D).
        Рабочая (отражающая) сторона = вогнутая сторона, подтверждается:
        a) знаком центра кривизныBest-fit сферы относительно наружной нормали,
        b) положением плоской задней грани подложки.
Этап 3: локальная СК зеркал (вершина/ось — в fitlib.py после подгонки конуса).
Этап 5: плоское зеркало — точная плоскость, контур со скруглениями, толщина,
        отклонение задней грани от плоскости.
"""
import json
import numpy as np
from scipy.spatial import cKDTree
from matplotlib.path import Path

from stepcore import (read_step, refs, kind, point, direction, axis2_placement,
                      parse_bspline_surface, make_ndbspline, solid_faces,
                      face_surface, face_bounds, bound_loops, loop_edges,
                      edge_curve_of, edge_geometry, face_loop_pointsets,
                      loop_points)

# ---------------------------------------------------------------- проекция в (u,v)
class UVProjector:
    """Проекция 3D точек на поверхность S: старт от ближайшей точки грубой сетки, затем Ньютон."""

    def __init__(self, S, u_range=(0.0, 1.0), v_range=(0.0, 1.0), nu=140, nv=140, margin=0.06):
        self.S = S
        uu = np.linspace(u_range[0] - margin, u_range[1] + margin, nu)
        vv = np.linspace(v_range[0] - margin, v_range[1] + margin, nv)
        U, V = np.meshgrid(uu, vv, indexing='ij')
        self.grid_uv = np.stack([U.ravel(), V.ravel()], 1)
        self.grid_P = S(self.grid_uv)
        self.tree = cKDTree(self.grid_P)

    def project(self, P, uv0=None, iters=60, tol=1e-10, clip=(-0.12, 1.12)):
        P = np.atleast_2d(P)
        if uv0 is None:
            _, idx = self.tree.query(P)
            uv = self.grid_uv[idx].copy()
        else:
            uv = np.array(uv0, float).copy()
        P = np.atleast_2d(P)
        for _ in range(iters):
            F = self.S(uv) - P                       # (N,3)
            Su = self.S(uv, nu=(1, 0))
            Sv = self.S(uv, nu=(0, 1))
            # Гаусс-Ньютон: min |F|^2
            a = (Su * Su).sum(1); b = (Su * Sv).sum(1); c = (Sv * Sv).sum(1)
            gu = (F * Su).sum(1); gv = (F * Sv).sum(1)
            det = a * c - b * b
            det[np.abs(det) < 1e-14] = 1e-14
            du = -(c * gu - b * gv) / det
            dv = -(a * gv - b * gu) / det
            step = np.maximum(-0.15, np.minimum(0.15, np.stack([du, dv], 1)))
            uv = np.clip(uv + step, clip[0], clip[1])
            if np.abs(step).max() < tol:
                break
        resid = np.linalg.norm(self.S(uv) - P, axis=1)
        return uv, resid


# ---------------------------------------------------------------- сферическая подгонка (алгебраическая)
def fit_sphere_algebraic(X):
    """Линейная алгебраическая подгонка сферы: возвращает (C, R). Стартовая оценка."""
    A = np.c_[2 * X, np.ones(len(X))]
    b = (X ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    C = sol[:3]
    R = np.sqrt(sol[3] + (C ** 2).sum())
    return C, R


# ---------------------------------------------------------------- зеркало со сплайн-гранью
class SplineMirror:
    def __init__(self, ents, solid_id, name, n_sample_uv=170):
        self.name = name
        self.solid_id = solid_id
        faces = solid_faces(ents, solid_id)
        self.faces = faces
        # найти сплайн-грань и заднюю плоскую грань
        self.face_id = self.sid = None
        for f in faces:
            s, same = face_surface(ents, f)
            if kind(ents, s).startswith('B_SPLINE_SURFACE'):
                self.face_id, self.sid, self.same_sense = f, s, same
        assert self.face_id is not None
        spl = parse_bspline_surface(ents, self.sid)
        self.spl = spl
        self.S = make_ndbspline(spl)
        self.proj = UVProjector(self.S)

        # --- контур грани: петли в 3D -> проекция в (u,v) ---
        loops3d = face_loop_pointsets(ents, self.face_id, n_per_edge=240)
        self.n_loops = len(loops3d)
        self.loops_uv = []
        self.loops3d_pts = []
        for L in loops3d:
            P3 = loop_points([L])
            uv, res = self.proj.project(P3, iters=120, tol=1e-12)
            # 3D-рёбра C3D-экспорта могут отклоняться от поверхности на несколько мкм
            self.boundary_proj_resid = max(getattr(self, 'boundary_proj_resid', 0.0), float(res.max()))
            assert res.max() < 5e-2, (name, res.max())
            self.loops3d_pts.append(P3)
            self.loops_uv.append(uv)
        # внешняя петля = с наибольшей площадью (shoelace в uv)
        areas = [0.5 * abs(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
                 for p in self.loops_uv]
        self.outer_i = int(np.argmax(areas))
        self.boundary_uv = self.loops_uv[self.outer_i]
        self.boundary3d = self.loops3d_pts[self.outer_i]
        self.inner_loops_uv = [self.loops_uv[i] for i in range(len(loops3d)) if i != self.outer_i]
        self.path_uv = Path(self.boundary_uv)
        self.inner_paths_uv = [Path(p) for p in self.inner_loops_uv]

        # --- область выборки: сетка в (u,v), только внутри полигона ---
        umin, umax = self.boundary_uv[:, 0].min(), self.boundary_uv[:, 0].max()
        vmin, vmax = self.boundary_uv[:, 1].min(), self.boundary_uv[:, 1].max()
        gu = np.linspace(umin, umax, n_sample_uv)
        gv = np.linspace(vmin, vmax, n_sample_uv)
        U, V = np.meshgrid(gu, gv, indexing='ij')
        uv = np.stack([U.ravel(), V.ravel()], 1)
        inside = self.path_uv.contains_points(uv)
        for ip in self.inner_paths_uv:
            inside &= ~ip.contains_points(uv)
        self.region_uv = uv[inside]
        self.X = self.S(self.region_uv)                      # точки поверхности (на ней!)
        Su = self.S(self.region_uv, nu=(1, 0))
        Sv = self.S(self.region_uv, nu=(0, 1))
        n_geo = np.cross(Su, Sv)
        n_geo /= np.linalg.norm(n_geo, axis=1, keepdims=True)
        self.n_geo = n_geo
        # наружная нормаль грани (замкнутая оболочка, same_sense из STEP)
        sgn = 1.0 if self.same_sense else -1.0
        self.n_out = sgn * n_geo

        # --- задняя плоская грань и боковые ---
        self.back = None
        self.side_planes = []
        self.fillets = []
        for f in faces:
            if f == self.face_id:
                continue
            s, same = face_surface(ents, f)
            if kind(ents, s) == 'PLANE':
                loc, z, x = axis2_placement(ents, refs(ents, s)[0])
                # центроид грани
                P = []
                for b, _o in face_bounds(ents, f):
                    for lp in bound_loops(ents, b):
                        for oe, _oo in loop_edges(ents, lp):
                            ec, _ = edge_curve_of(ents, oe)
                            v1, v2, cid = edge_geometry(ents, ec)
                            P.append(point(ents, refs(ents, v1)[0]))
                P = np.array(P)
                P = np.unique(np.round(P, 6), axis=0)
                ctr = P.mean(0)
                n_f = z if same else -z
                info = dict(face=f, loc=loc, n=n_f, ctr=ctr)
                if abs(n_f @ self.n_out.mean(0)) > 0.8 and (ctr - self.X.mean(0)) @ self.n_out.mean(0) < 0:
                    self.back = info
                else:
                    self.side_planes.append(info)
            elif kind(ents, s) == 'CYLINDRICAL_SURFACE':
                r = refs(ents, s)
                loc, z, x = axis2_placement(ents, r[0])
                rad = float(ents[s].rsplit(',', 1)[1].rstrip(')'))
                self.fillets.append(dict(face=f, axis_loc=loc, axis=z, R=rad))

        # --- факты о кривизне и рабочей стороне ---
        c_face = self.X.mean(0)
        no = self.n_out.mean(0); no /= np.linalg.norm(no)
        self.mean_n_out = no
        # a) наружная нормаль указывает ПРОЧЬ от задней грани (валидация ориентации)
        away = (c_face - self.back['ctr']) @ no
        # b) Best-fit сфера: центр кривизны
        C, R = fit_sphere_algebraic(self.X)
        self.sphere_C0, self.sphere_R0 = C, R
        curv_side = (C - c_face) @ no
        # >0: центр кривизны снаружи => грань ВОГНУТА снаружи (как A_top, C_bot)
        # <0: центр кривизны в подложке  => грань ВЫПУКЛА снаружи (как B_mid!)
        self.concave_outside = bool(curv_side > 0)
        self.checks = dict(away_from_back=float(away), sphere_R0=float(R),
                           curv_side=float(curv_side),
                           concave_outside=self.concave_outside,
                           curvature_note=('граничная поверхность ВОГНУТАЯ снаружи'
                                           if self.concave_outside else
                                           'граничная поверхность ВЫПУКЛАЯ снаружи (вогнутость обращена в подложку)'))
        # отражающая нормаль (единичная, наружу от подложки); рабочая сторона
        # подтверждается трассировкой на этапе 6
        self.n_refl = no

        # --- толщина подложки (вдоль нормали задней грани, положительная) ---
        nb = self.back['n']
        d = -(self.X - self.back['loc']) @ nb
        self.thickness = dict(min=float(d.min()), mean=float(d.mean()), max=float(d.max()))

        # --- геометрические характеристики области ---
        b3 = self.boundary3d
        self.perimeter = float(np.linalg.norm(np.diff(np.r_[b3, b3[:1]], axis=0), axis=1).sum())
        # площадь через uv-триангуляцию + якобиан (грубо: средний |Su x Sv|)
        from matplotlib.tri import Triangulation
        tri = Triangulation(self.boundary_uv[:, 0], self.boundary_uv[:, 1])
        # только треугольники внутри области
        cent = (self.boundary_uv[tri.triangles]).mean(1)
        keep = self.path_uv.contains_points(cent)
        for ip in self.inner_paths_uv:
            keep &= ~ip.contains_points(cent)
        tris = tri.triangles[keep]
        _a = self.boundary_uv[tris[:, 1]] - self.boundary_uv[tris[:, 0]]
        _b = self.boundary_uv[tris[:, 2]] - self.boundary_uv[tris[:, 0]]
        uvA = 0.5 * np.abs(_a[:, 0] * _b[:, 1] - _a[:, 1] * _b[:, 0]).sum()
        jac = np.linalg.norm(np.cross(Su, Sv), axis=1).mean()
        self.area_mm2 = float(uvA * jac)
        self.uv_range = dict(u=[float(umin), float(umax)], v=[float(vmin), float(vmax)])

    # ---------------- производные ----------------
    def normal_out(self, uv):
        uv = np.atleast_2d(uv)
        Su = self.S(uv, nu=(1, 0)); Sv = self.S(uv, nu=(0, 1))
        n = np.cross(Su, Sv); n /= np.linalg.norm(n, axis=1, keepdims=True)
        return (1.0 if self.same_sense else -1.0) * n

    def evaluate(self, uv):
        return self.S(np.atleast_2d(uv))

    def in_region_uv(self, uv):
        ok = self.path_uv.contains_points(np.atleast_2d(uv))
        for ip in self.inner_paths_uv:
            ok &= ~ip.contains_points(np.atleast_2d(uv))
        return ok


# ---------------------------------------------------------------- плоское зеркало
class FlatMirror:
    def __init__(self, ents, solid_id, name):
        self.name = name
        self.solid_id = solid_id
        faces = solid_faces(ents, solid_id)
        planes, cyls = [], []
        for f in faces:
            s, same = face_surface(ents, f)
            if kind(ents, s) == 'PLANE':
                r = refs(ents, s)
                loc, z, x = axis2_placement(ents, r[0])
                loops = []
                P = []
                for b, _o in face_bounds(ents, f):
                    for lp in bound_loops(ents, b):
                        loops.append(lp)
                        for oe, _oo in loop_edges(ents, lp):
                            ec, _ = edge_curve_of(ents, oe)
                            v1, v2, cid = edge_geometry(ents, ec)
                            P.append(point(ents, refs(ents, v1)[0]))
                P = np.array(P)
                planes.append(dict(face=f, loc=loc, n=(z if same else -z), n_raw=z,
                                   same=same, npts=len(P), ctr=P.mean(0), loops=len(loops)))
            else:
                r = refs(ents, s)
                loc, z, x = axis2_placement(ents, r[0])
                rad = float(ents[s].rsplit(',', 1)[1].rstrip(')'))
                cyls.append(dict(face=f, axis_loc=loc, axis=z, R=rad, same=same))
        # рабочая (передняя) грань = плоскость с наибольшим числом рёбер контура (8)
        front = max(planes, key=lambda p: p['npts'])
        self.front = front
        self.n_out = front['n'] / np.linalg.norm(front['n'])
        self.c0 = front['ctr']
        # задняя грань = цилиндр огромного радиуса ИЛИ вторая большая плоскость
        self.back_cyl = max(cyls, key=lambda c: c['R']) if cyls else None
        self.corners = [c for c in cyls if abs(c['axis'] @ self.n_out) > 0.9]
        self.edge_planes = [p for p in planes if p['face'] != front['face']]
        # контур передней грани: рёбра (линии/дуги)
        loops3d = face_loop_pointsets(ents, front['face'], n_per_edge=300)
        self.boundary3d = loop_points(loops3d)
        # локальная СК в плоскости: x вдоль глобального X (грань почти перпендикулярна X? нет — n_out ~ (0,.885,.466))
        ex = np.array([1.0, 0, 0])
        ex = ex - (ex @ self.n_out) * self.n_out; ex /= np.linalg.norm(ex)
        ey = np.cross(self.n_out, ex)
        self.ex, self.ey = ex, ey
        l = self.boundary3d - self.c0
        xs, ys = l @ ex, l @ ey
        self.extent_local = dict(x=[float(xs.min()), float(xs.max())], y=[float(ys.min()), float(ys.max())])
        self.perimeter = float(np.linalg.norm(np.diff(np.r_[self.boundary3d, self.boundary3d[:1]], axis=0), axis=1).sum())
        # площадь контура (плоская фигура)
        self.area_mm2 = float(0.5 * abs(np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys)))
        # стороны прямоугольника и скругления: прямые рёбра контура
        self.edge_info = []
        for L in loops3d[0]:
            v1, v2 = L[0], L[-1]
            length = np.linalg.norm(v2 - v1)
            self.edge_info.append((float(length), (v1 + v2) / 2))
        # толщина: расстояние от задней поверхности до передней плоскости
        if self.back_cyl is not None:
            # точки задней грани
            bfaces = [f for f in faces if f == self.back_cyl['face']][0]
            loops = face_loop_pointsets(ents, bfaces, n_per_edge=200)
            Pb = loop_points(loops)
            # дополнительно: сетка точек на самой цилиндрической поверхности в пределах контура
            th_b = -(Pb - front['loc']) @ self.n_out
            self.thickness_boundary = dict(min=float(th_b.min()), mean=float(th_b.mean()), max=float(th_b.max()))
            # плотная карта толщины: проекция точек передней грани назад на цилиндр
            self.back_P = Pb
        self.planes = planes
        self.cyls = cyls

    def back_surface_deviation(self):
        """Отклонение задней (цилиндрической) грани от её наилучшей плоскости, мкм."""
        Pb = self.back_P
        c = Pb.mean(0)
        u, s, vt = np.linalg.svd(Pb - c)
        n = vt[2]
        d = (Pb - c) @ n
        return dict(rms_um=float(d.std() * 1000), pv_um=float((d.max() - d.min()) * 1000),
                    n=n.tolist(), cylR_mm=float(self.back_cyl['R']) if self.back_cyl else None)
