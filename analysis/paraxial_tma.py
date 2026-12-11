#!/usr/bin/env python3
"""First-order (paraxial) analysis of the STEP-derived three-mirror TMA.

The physical propagation direction is scene -> detector:
    M2_STEP -> M3_STEP -> M1_STEP.

The control-ray order recorded in step_baseline.md is the reciprocal trace:
    detector -> scene: M1_STEP -> M3_STEP -> M2_STEP.

All lengths are millimetres. The transfer state is [h_t, alpha_t, h_s, alpha_s],
where h is transverse ray height and alpha is the paraxial angle in radians.
The tangential/sagittal frame is built from the chief ray and global STEP X axis.

This is a geometric first-order calculation around the STEP chief ray. It is not
a full finite-field optical optimization and does not model B-spline residuals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

import numpy as np

EPS = 1e-12

# STEP global coordinates, mm.
AXIS = np.array([0.002923, 0.250512, 0.968109], dtype=float)
V_M1 = np.array([-2.018, 12.430, -250.432], dtype=float)
V_M3 = np.array([-0.818, 115.303, 147.121], dtype=float)
V_M2 = np.array([-2.192, -2.522, -308.214], dtype=float)

# Rounded chief-ray hit coordinates from data/step_baseline.md.
HIT_M1 = np.array([-1.3, 248.2, -279.1], dtype=float)
HIT_M3 = np.array([-0.2, 132.2, 142.9], dtype=float)
HIT_M2 = np.array([-0.7, -212.0, -237.0], dtype=float)

R_M1 = 899.230
R_M3 = 893.957
R_M2 = 1493.304
K_M1 = -0.1623
K_M3_NOMINAL = -0.7182  # fitted value; poorly identified by STEP data
K_M2_NOMINAL = -1.2211  # likely fitted value; compare with -1 (paraboloid)


@dataclass(frozen=True)
class ConicMirror:
    name: str
    vertex: np.ndarray
    radius: float
    conic: float
    axis: np.ndarray = field(default_factory=lambda: AXIS.copy())

    def normal(self, point: np.ndarray) -> np.ndarray:
        delta = np.asarray(point, dtype=float) - self.vertex
        axial = float(np.dot(delta, self.axis))
        grad = 2.0 * (delta + self.conic * axial * self.axis - self.radius * self.axis)
        return unit(grad)

    def intersect(self, origin: np.ndarray, direction: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Return nearest forward intersection, point and unit normal."""
        d = unit(direction)
        q = np.asarray(origin, dtype=float) - self.vertex
        q_axis = float(np.dot(q, self.axis))
        d_axis = float(np.dot(d, self.axis))

        a = float(np.dot(d, d) + self.conic * d_axis * d_axis)
        b = 2.0 * (float(np.dot(q, d)) + self.conic * q_axis * d_axis - self.radius * d_axis)
        c = float(np.dot(q, q) + self.conic * q_axis * q_axis - 2.0 * self.radius * q_axis)

        if abs(a) < EPS:
            if abs(b) < EPS:
                raise RuntimeError(f"Ray is parallel to {self.name}")
            roots = [-c / b]
        else:
            discriminant = b * b - 4.0 * a * c
            if discriminant < -1e-10:
                raise RuntimeError(f"Ray misses {self.name}; discriminant={discriminant:g}")
            root = math.sqrt(max(discriminant, 0.0))
            # Stable enough for these millimetre-scale system coordinates.
            roots = [(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)]

        positive = [float(t) for t in roots if t > 1e-8]
        if not positive:
            raise RuntimeError(f"No forward intersection with {self.name}; roots={roots}")
        distance = min(positive)
        point = np.asarray(origin, dtype=float) + distance * d
        return distance, point, self.normal(point)


def unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    if norm < EPS:
        raise ValueError("Cannot normalize a zero-length vector")
    return vector / norm


def reflect(direction: np.ndarray, normal: np.ndarray) -> np.ndarray:
    d = unit(direction)
    n = unit(normal)
    return unit(d - 2.0 * float(np.dot(d, n)) * n)


def transverse_basis(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (tangential, sagittal) unit vectors for a chief ray."""
    d = unit(direction)
    global_x = np.array([1.0, 0.0, 0.0])
    sagittal = unit(global_x - float(np.dot(global_x, d)) * d)
    tangential = unit(np.cross(sagittal, d))
    return tangential, sagittal


def make_mirrors(k_m3: float = K_M3_NOMINAL, k_m2: float = K_M2_NOMINAL) -> list[ConicMirror]:
    """Return physical scene-to-detector order: M2, M3, M1."""
    return [
        ConicMirror("M2_STEP", V_M2, R_M2, k_m2),
        ConicMirror("M3_STEP", V_M3, R_M3, k_m3),
        ConicMirror("M1_STEP", V_M1, R_M1, K_M1),
    ]


def trace_path(
    origin: np.ndarray,
    direction: np.ndarray,
    mirrors: Sequence[ConicMirror],
) -> list[dict[str, np.ndarray | float | str]]:
    """Trace a ray and return the hit, normal, incident and reflected vectors."""
    point = np.asarray(origin, dtype=float)
    ray = unit(direction)
    records: list[dict[str, np.ndarray | float | str]] = []
    for mirror in mirrors:
        distance, hit, normal = mirror.intersect(point, ray)
        outgoing = reflect(ray, normal)
        records.append({
            "mirror": mirror.name,
            "distance": distance,
            "hit": hit.copy(),
            "normal": normal.copy(),
            "incident": ray.copy(),
            "outgoing": outgoing.copy(),
            "aoi_deg": math.degrees(math.acos(min(1.0, abs(float(np.dot(ray, normal)))))),
        })
        # Step off the surface to avoid a zero-distance re-intersection.
        point = hit + 1e-7 * outgoing
        ray = outgoing
    return records


def build_chief_ray() -> tuple[np.ndarray, np.ndarray, list[dict[str, np.ndarray | float | str]]]:
    """Reconstruct the reciprocal chief ray from the rounded STEP hits."""
    # M1 -> M3 direction is the detector-to-scene leg in the STEP baseline.
    m1_to_m3 = unit(HIT_M3 - HIT_M1)
    m1 = ConicMirror("M1_STEP", V_M1, R_M1, K_M1)
    # Reflection is reciprocal: this gives the ray incident on M1 from detector side.
    detector_to_m1 = reflect(m1_to_m3, m1.normal(HIT_M1))

    reverse_start = HIT_M1 - 1000.0 * detector_to_m1
    reverse_trace = trace_path(
        reverse_start,
        detector_to_m1,
        [
            ConicMirror("M1_STEP", V_M1, R_M1, K_M1),
            ConicMirror("M3_STEP", V_M3, R_M3, K_M3_NOMINAL),
            ConicMirror("M2_STEP", V_M2, R_M2, K_M2_NOMINAL),
        ],
    )
    # The detector-to-scene ray exits M2. The physical scene-to-detector ray is its reverse.
    scene_to_m2 = -unit(np.asarray(reverse_trace[-1]["outgoing"]))
    m2_hit = np.asarray(reverse_trace[-1]["hit"])
    first_plane_origin = m2_hit - 0.1 * scene_to_m2
    return first_plane_origin, scene_to_m2, reverse_trace


def paraxial_matrix(
    first_plane_origin: np.ndarray,
    chief_in: np.ndarray,
    mirrors: Sequence[ConicMirror],
    position_step_mm: float = 1e-3,
    angle_step_rad: float = 1e-6,
) -> tuple[np.ndarray, list[dict[str, np.ndarray | float | str]]]:
    """Numerically linearize the exact conic ray trace around the chief ray."""
    chief_records = trace_path(first_plane_origin, chief_in, mirrors)
    chief_out_hit = np.asarray(chief_records[-1]["hit"])
    chief_out = unit(np.asarray(chief_records[-1]["outgoing"]))
    in_t, in_s = transverse_basis(chief_in)
    out_t, out_s = transverse_basis(chief_out)

    def propagate_to_output_plane(origin: np.ndarray, direction: np.ndarray) -> np.ndarray:
        records = trace_path(origin, direction, mirrors)
        point = np.asarray(records[-1]["hit"])
        outgoing = unit(np.asarray(records[-1]["outgoing"]))
        denom = float(np.dot(outgoing, chief_out))
        if abs(denom) < 1e-9:
            raise RuntimeError("Perturbed ray is nearly parallel to the output reference plane")
        distance = float(np.dot(chief_out_hit - point, chief_out) / denom)
        at_plane = point + distance * outgoing
        delta = at_plane - chief_out_hit
        alpha_t = math.atan2(float(np.dot(outgoing, out_t)), float(np.dot(outgoing, chief_out)))
        alpha_s = math.atan2(float(np.dot(outgoing, out_s)), float(np.dot(outgoing, chief_out)))
        return np.array([
            float(np.dot(delta, out_t)), alpha_t,
            float(np.dot(delta, out_s)), alpha_s,
        ])

    matrix = np.zeros((4, 4), dtype=float)
    steps = [position_step_mm, angle_step_rad, position_step_mm, angle_step_rad]
    for column, step in enumerate(steps):
        values = []
        for sign in (-1.0, 1.0):
            origin = np.asarray(first_plane_origin, dtype=float).copy()
            direction = unit(chief_in)
            if column == 0:
                origin += sign * step * in_t
            elif column == 1:
                direction = unit(direction + sign * step * in_t)
            elif column == 2:
                origin += sign * step * in_s
            else:
                direction = unit(direction + sign * step * in_s)
            values.append(propagate_to_output_plane(origin, direction))
        matrix[:, column] = (values[1] - values[0]) / (2.0 * step)
    return matrix, chief_records


def image_distance(ABCD: np.ndarray, object_distance_mm: float) -> float:
    """Image distance after the final mirror for an object plane before the first mirror."""
    a, b = float(ABCD[0, 0]), float(ABCD[0, 1])
    c, d = float(ABCD[1, 0]), float(ABCD[1, 1])
    denominator = c * object_distance_mm + d
    if abs(denominator) < EPS:
        return math.copysign(math.inf, -(a * object_distance_mm + b))
    return -(a * object_distance_mm + b) / denominator


def object_distance_for_image(ABCD: np.ndarray, image_distance_mm: float) -> float:
    """Object distance before the first mirror that gives the specified image distance."""
    a, b = float(ABCD[0, 0]), float(ABCD[0, 1])
    c, d = float(ABCD[1, 0]), float(ABCD[1, 1])
    denominator = a + image_distance_mm * c
    if abs(denominator) < EPS:
        return math.copysign(math.inf, -(b + image_distance_mm * d))
    return -(b + image_distance_mm * d) / denominator


def main() -> None:
    start, chief_in, _ = build_chief_ray()
    nominal_mirrors = make_mirrors()
    matrix, records = paraxial_matrix(start, chief_in, nominal_mirrors)

    print("Physical propagation: scene -> detector: M2_STEP -> M3_STEP -> M1_STEP")
    print("Transfer state: [h_t, alpha_t, h_s, alpha_s]")
    print("Chief-ray intersections (global STEP coordinates, mm):")
    for record, target in zip(records, [HIT_M2, HIT_M3, HIT_M1]):
        hit = np.asarray(record["hit"])
        delta = hit - target
        print(
            f"  {record['mirror']}: hit={hit}, delta_to_rounded_STEP={delta}, "
            f"AOI={float(record['aoi_deg']):.3f} deg"
        )

    tangential = matrix[:2, :2]
    sagittal = matrix[2:, 2:]
    print("\n4x4 transfer matrix:")
    print(matrix)
    print(f"\nTangential ABCD determinant: {np.linalg.det(tangential):.9f}")
    print(f"Sagittal ABCD determinant:   {np.linalg.det(sagittal):.9f}")
    print(f"Cross-coupling max abs:      {max(np.max(np.abs(matrix[:2, 2:])), np.max(np.abs(matrix[2:, :2]))):.6g}")
    print(f"Collimated focus T/S:        {-tangential[0,0]/tangential[1,0]:.3f} / {-sagittal[0,0]/sagittal[1,0]:.3f} mm")

    image_plane = 580.0  # approximate receiver distance from M1 in step_baseline.md
    object_t = object_distance_for_image(tangential, image_plane)
    object_s = object_distance_for_image(sagittal, image_plane)
    print(f"Object distance for image plane {image_plane:.1f} mm: T={object_t:.3f} mm, S={object_s:.3f} mm")

    print("\nFinite-conjugate check (object distance measured from M2_STEP, mm):")
    for obj in (1500.0, 2000.0, 2400.0, 3000.0, 5000.0, 10000.0):
        t_focus = image_distance(tangential, obj)
        s_focus = image_distance(sagittal, obj)
        print(f"  {obj:7.1f}: T={t_focus:9.3f}, S={s_focus:9.3f}, separation={t_focus-s_focus:8.3f} mm")

    print("\nSensitivity of object conjugate for a 580 mm image plane:")
    for k_m3 in (-1.0, K_M3_NOMINAL, 0.0):
        varied = make_mirrors(k_m3=k_m3)
        j, _ = paraxial_matrix(start, chief_in, varied)
        s_t = object_distance_for_image(j[:2, :2], image_plane)
        s_s = object_distance_for_image(j[2:, 2:], image_plane)
        print(f"  k(M3_STEP)={k_m3:7.4f}: object T={s_t:9.3f}, S={s_s:9.3f}, delta={s_t-s_s:8.3f} mm")
    for k_m2 in (K_M2_NOMINAL, -1.0):
        varied = make_mirrors(k_m2=k_m2)
        j, _ = paraxial_matrix(start, chief_in, varied)
        s_t = object_distance_for_image(j[:2, :2], image_plane)
        s_s = object_distance_for_image(j[2:, 2:], image_plane)
        print(f"  k(M2_STEP)={k_m2:7.4f}: object T={s_t:9.3f}, S={s_s:9.3f}, delta={s_t-s_s:8.3f} mm")


if __name__ == "__main__":
    main()
