#!/usr/bin/env python3
"""Геометрическая трассировка лучей через материнские коники TMA."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np


EPS = 1e-12


def unit(vector: np.ndarray) -> np.ndarray:
    """Return a normalized 3D vector."""
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    if norm < EPS:
        raise ValueError("Cannot normalize a zero-length vector")
    return vector / norm


def reflect(direction: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Reflect a ray direction about a surface normal."""
    d = unit(direction)
    n = unit(normal)
    return unit(d - 2.0 * np.dot(d, n) * n)


@dataclass
class ConicMirror:
    """Conic of revolution in global coordinates.

    The surface is defined by:
        |X - V|^2 + k * (e dot (X - V))^2 - 2 R * (e dot (X - V)) = 0
    """

    vertex: np.ndarray
    axis: np.ndarray
    radius: float
    conic: float
    aperture_x: float | None = None
    aperture_y: float | None = None
    local_x: np.ndarray | None = None
    name: str = "mirror"

    def __post_init__(self) -> None:
        self.vertex = np.asarray(self.vertex, dtype=float)
        self.axis = unit(self.axis)

        if self.vertex.shape != (3,):
            raise ValueError("vertex must be a 3-vector")
        if abs(self.radius) < EPS:
            raise ValueError("radius must be non-zero")

        trial = (
            np.array([1.0, 0.0, 0.0])
            if abs(self.axis[0]) < 0.9
            else np.array([0.0, 1.0, 0.0])
        )
        x_axis = trial if self.local_x is None else np.asarray(self.local_x, dtype=float)
        self.local_x = unit(x_axis - np.dot(x_axis, self.axis) * self.axis)
        self.local_y = unit(np.cross(self.axis, self.local_x))

    def intersect(
        self,
        origin: np.ndarray,
        direction: np.ndarray,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Return nearest positive hit distance, point, and surface normal."""
        origin = np.asarray(origin, dtype=float)
        direction = unit(direction)

        q = origin - self.vertex
        q_axis = float(np.dot(q, self.axis))
        d_axis = float(np.dot(direction, self.axis))

        a = float(np.dot(direction, direction) + self.conic * d_axis**2)
        b = 2.0 * (
            float(np.dot(q, direction))
            + self.conic * q_axis * d_axis
            - self.radius * d_axis
        )
        c = float(
            np.dot(q, q)
            + self.conic * q_axis**2
            - 2.0 * self.radius * q_axis
        )

        if abs(a) < EPS:
            if abs(b) < EPS:
                raise RuntimeError(f"Ray is parallel to {self.name}")
            roots = [-c / b]
        else:
            discriminant = b * b - 4.0 * a * c
            if discriminant < 0.0:
                raise RuntimeError(f"Ray misses {self.name}")
            root = math.sqrt(max(discriminant, 0.0))
            roots = [
                (-b - root) / (2.0 * a),
                (-b + root) / (2.0 * a),
            ]

        forward_roots = [value for value in roots if value > 1e-9]
        if not forward_roots:
            raise RuntimeError(f"No forward intersection with {self.name}: {roots}")

        distance = min(forward_roots)
        hit = origin + distance * direction
        delta = hit - self.vertex
        axial_coordinate = float(np.dot(delta, self.axis))

        gradient = 2.0 * (
            delta
            + self.conic * axial_coordinate * self.axis
            - self.radius * self.axis
        )
        normal = unit(gradient)

        if self.aperture_x is not None:
            if abs(float(np.dot(delta, self.local_x))) > self.aperture_x:
                raise RuntimeError(f"Ray is outside {self.name} X aperture")
        if self.aperture_y is not None:
            if abs(float(np.dot(delta, self.local_y))) > self.aperture_y:
                raise RuntimeError(f"Ray is outside {self.name} Y aperture")

        return distance, hit, normal


def trace_sequence(
    mirrors: Iterable[ConicMirror],
    origin: np.ndarray,
    direction: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Trace one ray through mirrors in the supplied physical order."""
    point = np.asarray(origin, dtype=float)
    ray = unit(direction)
    hits: list[np.ndarray] = []
    outgoing_directions: list[np.ndarray] = []

    for mirror in mirrors:
        _, hit, normal = mirror.intersect(point, ray)
        ray = reflect(ray, normal)
        point = hit
        hits.append(hit)
        outgoing_directions.append(ray)

    return hits, outgoing_directions


def self_check() -> None:
    """Basic sphere-intersection and reflection sign check."""
    sphere = ConicMirror(
        vertex=np.zeros(3),
        axis=np.array([0.0, 0.0, 1.0]),
        radius=100.0,
        conic=0.0,
        name="test sphere",
    )
    distance, hit, normal = sphere.intersect(
        np.array([0.0, 0.0, 500.0]),
        np.array([0.0, 0.0, -1.0]),
    )

    assert abs(distance - 300.0) < 1e-9
    assert np.allclose(hit, [0.0, 0.0, 200.0])
    assert np.allclose(reflect([0.0, 0.0, -1.0], normal), [0.0, 0.0, 1.0])


if __name__ == "__main__":
    self_check()
    print("conic_raytrace self-check: OK")
