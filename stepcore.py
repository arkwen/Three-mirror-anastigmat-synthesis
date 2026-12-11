#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stepcore.py — разбор STEP AP203 (экспорт C3D) для задачи реверса зеркал ТГЦ-сканера.

Принцип (по ТЗ): НЕ построчный разбор. Весь файл: убираем все пробельные символы,
делим по ';', собираем словарь #id -> тело сущности. Сущности могут быть перенесены
в файле произвольно — после склейки это не важно.

Дальше: точный B_SPLINE_SURFACE_WITH_KNOTS -> scipy.interpolate.NdBSpline
(с повтором узлов по кратностям). Контрольные точки НЕ используются как облако.
"""
import re
import numpy as np
from scipy.interpolate import NdBSpline

STEP_FN = 'uploads/ТГЦ сканер (только зеркала + источник).txt'


def read_step(fn=STEP_FN):
    """Полный словарь сущностей: {int id: str body}. Пробелы удалены ГЛОБАЛЬНО."""
    txt = open(fn, encoding='latin1').read()
    txt = re.sub(r'\s+', '', txt)
    ents = {}
    for m in re.finditer(r'#(\d+)=([^;]*);', txt):
        ents[int(m.group(1))] = m.group(2)
    return ents


def refs(ents, i):
    """Все #ссылки внутри сущности i (по порядку)."""
    return [int(x) for x in re.findall(r'#(\d+)', ents[i])]


def kind(ents, i):
    v = ents[i]
    if v.startswith('('):
        # complex entity: (TYPE1()TYPE2(...)...) — вернуть определяющий геометрический тип
        for t in ('B_SPLINE_CURVE_WITH_KNOTS', 'B_SPLINE_SURFACE_WITH_KNOTS', 'B_SPLINE_CURVE',
                  'B_SPLINE_SURFACE', 'CIRCLE', 'LINE', 'PLANE', 'CYLINDRICAL_SURFACE', 'ELLIPSE'):
            if t in v:
                return t
        return re.findall(r'([A-Z_0-9]+)\(', v)[-1] if re.findall(r'([A-Z_0-9]+)\(', v) else ''
    return v.split('(')[0]


def _tuple_of_floats(s):
    return np.array([float(x) for x in s.strip('()').split(',') if x != ''])


def point(ents, i):
    """CARTESIAN_POINT -> np.array(3)."""
    m = re.search(r"\((?:'[^']*')?,\(([^)]*)\)\)", ents[i])
    return _tuple_of_floats('(' + m.group(1) + ')')


def direction(ents, i):
    """DIRECTION -> единичный np.array(3) (нормируем сами)."""
    m = re.search(r"\((?:'[^']*')?,\(([^)]*)\)\)", ents[i])
    d = _tuple_of_floats('(' + m.group(1) + ')')
    n = np.linalg.norm(d)
    return d / n if n > 0 else d


def axis2_placement(ents, i):
    """AXIS2_PLACEMENT_3D -> (loc, z_axis, x_axis)."""
    r = refs(ents, i)
    loc = point(ents, r[0])
    z = direction(ents, r[1])
    x = direction(ents, r[2]) if len(r) > 2 else None
    return loc, z, x


# ---------------------------------------------------------------- B-spline
def parse_bspline_surface(ents, sid):
    """
    B_SPLINE_SURFACE_WITH_KNOTS -> dict:
      du, dv            степени (u_degree, v_degree)
      P (nu+1, nv+1, 3) контрольные точки (по ссылкам CARTESIAN_POINT)
      ku, kv            ВЕКТОРЫ УЗЛОВ С КРАТНОСТЯМИ (полные, для NdBSpline)
      ku_s, mv_s        исходные (unique) узлы и кратности из файла
      rational          флаг
    Формат C3D:
      B_SPLINE_SURFACE_WITH_KNOTS('',du,dv,((#p,..),(#p,..),..),.UNSPECIFIED.,
        .F.,.F.,.F.,(mu..),(mv..),(ku..),(kv..),.UNSPECIFIED.)
    """
    body = ents[sid]
    assert body.startswith('B_SPLINE_SURFACE_WITH_KNOTS(')
    b = body[len('B_SPLINE_SURFACE_WITH_KNOTS('):-1]
    m = re.match(r"'[^']*',(?:[^,]*,)?(\d+),(\d+),(\(.*?\)\))?,?"
                 r"((?:\([^)]*\)|\.\w+\.|[^()])*)$", b)
    # надёжнее разберём вручную:
    # 1) имя, 2) u_degree, 3) v_degree, 4) ((refs)), 5) surface_form, 6..9 флаги .X.,
    # 10) (u_mult), 11) (v_mult), 12) (u_knots), 13) (v_knots), 14) knot_spec
    parts = []
    depth = 0
    cur = ''
    for ch in b:
        if ch in '((':
            depth += 1
        if ch == ')' :
            depth -= 1
        if ch == ',' and depth == 0:
            parts.append(cur); cur = ''
        else:
            cur += ch
    parts.append(cur)
    # parts[0]='' (имя), далее по схеме
    du, dv = int(parts[1]), int(parts[2])
    cp_block = parts[3]
    rows = re.findall(r'\(([^()]*)\)', cp_block)
    P = np.array([[point(ents, int(t)) for t in re.findall(r'#(\d+)', r)] for r in rows])
    fl = [p for p in parts[4:] if re.fullmatch(r'\.\w+\.?', p.strip('.')) or p.strip('.').replace('.', '').isalpha()]
    # числовые списки — последние 4 кортежа
    nums = [p for p in parts[4:] if p.startswith('(')]
    mu = [int(x) for x in nums[0].strip('()').split(',')]
    mv = [int(x) for x in nums[1].strip('()').split(',')]
    ku_s = [float(x) for x in nums[2].strip('()').split(',')]
    kv_s = [float(x) for x in nums[3].strip('()').split(',')]
    ku = np.repeat(np.array(ku_s), mu)
    kv = np.repeat(np.array(kv_s), mv)
    rational = ('.T.' in ''.join(p for p in parts[4:] if not p.startswith('(')))
    assert len(ku) == P.shape[0] + du + 1 and len(kv) == P.shape[1] + dv + 1, (len(ku), P.shape, du)
    return dict(sid=sid, du=du, dv=dv, P=P, ku=ku, kv=kv, ku_s=np.array(ku_s), kv_s=np.array(kv_s),
                mu=np.array(mu), mv=np.array(mv), rational=rational)


def make_ndbspline(spl):
    return NdBSpline((spl['ku'], spl['kv']), spl['P'], (spl['du'], spl['dv']))


def parse_bspline_curve(ents, cid):
    """B_SPLINE_CURVE_WITH_KNOTS (в т.ч. complex entity с RATIONAL_B_SPLINE_CURVE)
    -> dict(deg, P, k(полные узлы), w(веса или None))."""
    v = ents[cid]
    if v.startswith('('):
        # complex entity: атрибуты разнесены по супертипам
        deg = int(re.search(r'B_SPLINE_CURVE\((\d+),', v).group(1))
        cp_block = re.search(r'B_SPLINE_CURVE\(\d+,\(([^)]*)\)', v).group(1)
        cps = [int(t) for t in re.findall(r'#(\d+)', cp_block)]
        P = np.array([point(ents, p) for p in cps])
        mm = re.search(r'B_SPLINE_CURVE_WITH_KNOTS\(\(([^)]*)\),\(([^)]*)\)', v)
        mult = [int(x) for x in mm.group(1).split(',')]
        knots = [float(x) for x in mm.group(2).split(',')]
        wm = re.search(r'RATIONAL_B_SPLINE_CURVE\(\(([^)]*)\)', v)
        w = np.array([float(x) for x in wm.group(1).split(',')]) if wm else None
        k_full = np.repeat(np.array(knots), mult)
        return dict(cid=cid, deg=deg, P=P, k=k_full, knots=np.array(knots),
                    mult=np.array(mult), w=w)
    body = v[len('B_SPLINE_CURVE_WITH_KNOTS('):-1]
    parts, depth, cur = [], 0, ''
    for ch in body:
        if ch == '(':
            depth += 1
        if ch == ')':
            depth -= 1
        if ch == ',' and depth == 0:
            parts.append(cur); cur = ''
        else:
            cur += ch
    parts.append(cur)
    deg = int(parts[1])
    cps = [int(t) for t in re.findall(r'#(\d+)', parts[2])]
    P = np.array([point(ents, p) for p in cps])
    nums = [p for p in parts[3:] if p.startswith('(')]
    mult = [int(x) for x in nums[0].strip('()').split(',')]
    knots = [float(x) for x in nums[1].strip('()').split(',')]
    k_full = np.repeat(np.array(knots), mult)
    return dict(cid=cid, deg=deg, P=P, k=k_full, knots=np.array(knots),
                mult=np.array(mult), w=None)


def eval_curve(ents, cid, n=200):
    """Точки кривой (рациональной — делением однородных координат)."""
    from scipy.interpolate import BSpline
    c = parse_bspline_curve(ents, cid)
    if c['w'] is not None:
        Ph = np.c_[c['P'] * c['w'][:, None], c['w']]
    else:
        Ph = c['P']
    B = BSpline(c['k'], Ph, c['deg'])
    t = np.linspace(c['k'][c['deg']], c['k'][-c['deg'] - 1], n)
    Q = B(t)
    return Q[:, :3] / Q[:, 3:4] if c['w'] is not None else Q


# ---------------------------------------------------------------- топология
def solid_faces(ents, solid):
    """MANIFOLD_SOLID_BREP -> список ADVANCED_FACE id."""
    shell = refs(ents, solid)[0]
    return refs(ents, shell)


def face_surface(ents, face):
    """ADVANCED_FACE -> (surface_id, same_sense:bool)."""
    r = refs(ents, face)
    return r[-1], ('.T.' in ents[face].rsplit(',', 1)[-1])


def face_bounds(ents, face):
    """ADVANCED_FACE -> список (bound_id, is_outer:bool)."""
    out = []
    for b in refs(ents, face)[:-1]:
        out.append((b, kind(ents, b) == 'FACE_OUTER_BOUND'))
    return out


def bound_loops(ents, bound):
    """FACE_BOUND -> [EDGE_LOOP id]."""
    return refs(ents, bound)


def loop_edges(ents, loop):
    """EDGE_LOOP -> [(ORIENTED_EDGE id, orientation bool)] в порядке обхода."""
    out = []
    for oe in refs(ents, loop):
        ori = '.T.' in ents[oe].rsplit(',', 1)[-1]
        out.append((oe, ori))
    return out


def edge_curve_of(ents, oe):
    """ORIENTED_EDGE('',#edge_curve,.ORI.) -> (EDGE_CURVE id, orientation bool).
    Ориентация .T. означает: обход от vertex1 к vertex2 самого EDGE_CURVE."""
    m = re.search(r"#(\d+),\.([TF])\.\)$", ents[oe])
    ec, ori = m.groups()
    return int(ec), ori == 'T'


def edge_geometry(ents, ec):
    """EDGE_CURVE -> (v1, v2, curve_id)."""
    r = refs(ents, ec)
    return r[0], r[1], r[2]


def sample_edge(ents, ec, n=200):
    """
    Дискретизация ребра EDGE_CURVE в 3D: LINE (по двум вершинам), CIRCLE (по оси/радиусу),
    B_SPLINE_CURVE_WITH_KNOTS (точно, через KnotSpline), ELLIPSE и пр. — через вершины+тип.
    Возвращает точки ОТ первой вершины КО второй (без учёта ориентации ORIENTED_EDGE).
    """
    v1, v2, cid = edge_geometry(ents, ec)
    p1, p2 = point(ents, refs(ents, v1)[0]), point(ents, refs(ents, v2)[0])
    k = kind(ents, cid)
    if k == 'LINE':
        return np.linspace(p1, p2, n)
    if k == 'CIRCLE':
        r = refs(ents, cid)
        loc, z, x = axis2_placement(ents, r[0])
        mnum = re.search(r',([-+0-9.eE]+)\)$', ents[cid])
        rad = float(mnum.group(1))
        y = np.cross(z, x)
        ang = lambda p: np.arctan2((p - loc) @ y, (p - loc) @ x)
        a1, a2 = ang(p1), ang(p2)
        # обход против часовой вокруг оси z окружности (естественная параметризация CIRCLE)
        da = (a2 - a1) % (2 * np.pi)
        ts = np.linspace(0, 1, n)
        aa = a1 + da * ts
        pts = loc + rad * (np.outer(np.cos(aa), x) + np.outer(np.sin(aa), y))
        return pts
    if k in ('B_SPLINE_CURVE_WITH_KNOTS', 'B_SPLINE_CURVE'):
        pts = eval_curve(ents, cid, n)
        if np.linalg.norm(pts[0] - p1) > np.linalg.norm(pts[0] - p2):
            pts = pts[::-1]
        return pts
    if k == 'ELLIPSE':
        r = refs(ents, cid)
        loc, z, x = axis2_placement(ents, r[0])
        nums = [float(v) for v in re.findall(r'[-+0-9.eE]+\)$|,([-+0-9.eE]+)', ents[cid])]
        a_, b_ = nums[-2], nums[-1]
        y = np.cross(z, x)
        a1 = np.arctan2((p1 - loc) @ y / b_, (p1 - loc) @ x / a_)
        a2 = np.arctan2((p2 - loc) @ y / b_, (p2 - loc) @ x / a_)
        da = (a2 - a1) % (2 * np.pi)
        ts = np.linspace(0, 1, n)
        return np.array([loc + a_ * np.cos(a1 + da * t) * x + b_ * np.sin(a1 + da * t) * y for t in ts])
    raise NotImplementedError(k)


def face_loop_pointsets(ents, face, n_per_edge=200):
    """
    Для каждой грани: список петель; каждая петля — список массивов точек рёбер,
    СОГЛАСОВАННО соединённых в порядок обхода (каждое следующее ребро стартует
    из конца предыдущего). Ориентация ORIENTED_EDGE учитывается как начальный
    переворот, затем стыковка проверяется геометрически (надёжнее флагов).
    """
    loops = []
    for b, _outer in face_bounds(ents, face):
        for lp in bound_loops(ents, b):
            edges = []
            prev_end = None
            for oe, ori in loop_edges(ents, lp):
                ec, _oe_ori = edge_curve_of(ents, oe)
                pts = sample_edge(ents, ec, n_per_edge)
                if not ori:
                    pts = pts[::-1]
                if prev_end is not None:
                    d_fwd = np.linalg.norm(pts[0] - prev_end)
                    d_rev = np.linalg.norm(pts[-1] - prev_end)
                    if d_rev < d_fwd:
                        pts = pts[::-1]
                    assert min(d_fwd, d_rev) < 1e-3, (face, ec, d_fwd, d_rev)
                edges.append(pts)
                prev_end = pts[-1]
            # замкнутость петли
            assert np.linalg.norm(edges[0][0] - edges[-1][-1]) < 1e-3
            loops.append(edges)
    return loops


def loop_points(loops, iloop=0, stride=1):
    """Склеить рёбра петли в один массив точек (без дублей на стыках)."""
    pts = []
    for e in loops[iloop]:
        pts.append(e[::stride])
    P = np.concatenate(pts, 0)
    # убрать почти-дубликаты подряд
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-9]
    return P[keep]
