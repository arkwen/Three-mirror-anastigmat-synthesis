#!/usr/bin/env python3
"""Exact geometric ray intersections/reflections for STEP parent quadrics."""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Optional
import numpy as np

EPS = 1e-12


def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < EPS:
        raise ValueError("zero-length vector")
    return v / n


def reflect(direction, normal):
    d, n = unit(direction), unit(normal)
    return unit(d - 2.0 * np.dot(d, n) * n)


def rotate(v, axis, angle):
    k = unit(axis)
    return v*math.cos(angle) + np.cross(k, v)*math.sin(angle) + k*np.dot(k, v)*(1-math.cos(angle))


@dataclass
class ConicMirror:
    vertex: np.ndarray
    axis: np.ndarray
    radius: float
    conic: float
    aperture_x: Optional[float] = None
    aperture_y: Optional[float] = None
    local_x: Optional[np.ndarray] = None
    name: str = "conic"

    def __post_init__(self):
        self.vertex = np.asarray(self.vertex, dtype=float)
        self.axis = unit(self.axis)
        if abs(self.radius) < EPS:
            raise ValueError("radius must be non-zero")
        trial = np.array([1.0, 0.0, 0.0]) if abs(self.axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x = trial if self.local_x is None else np.asarray(self.local_x, dtype=float)
        self.local_x = unit(x - np.dot(x, self.axis)*self.axis)
        self.local_y = unit(np.cross(self.axis, self.local_x))

    def intersect(self, origin, direction):
        """Nearest positive root of the exact ray/quadric quadratic."""
        o, d = np.asarray(origin, float), unit(direction)
        q = o - self.vertex
        qe, de = np.dot(q, self.axis), np.dot(d, self.axis)
        a = np.dot(d, d) + self.conic*de*de
        b = 2.0*(np.dot(q, d) + self.conic*qe*de - self.radius*de)
        c = np.dot(q, q) + self.conic*qe*qe - 2.0*self.radius*qe
        if abs(a) < EPS:
            if abs(b) < EPS:
                raise RuntimeError("ray parallel to conic")
            roots = [-c/b]
        else:
            disc = b*b - 4*a*c
            if disc < 0:
                raise RuntimeError(f"ray misses {self.name}")
            root = math.sqrt(max(disc, 0.0))
            roots = [(-b-root)/(2*a), (-b+root)/(2*a)]
        forward = [t for t in roots if t > 1e-9]
        if not forward:
            raise RuntimeError(f"no forward hit on {self.name}: {roots}")
        t = min(forward)
        hit = o + t*d
        delta = hit - self.vertex
        zloc = np.dot(delta, self.axis)
        normal = unit(2.0*(delta + self.conic*zloc*self.axis - self.radius*self.axis))
        rel = hit - self.vertex
        if self.aperture_x is not None and abs(np.dot(rel, self.local_x)) > self.aperture_x:
            raise RuntimeError(f"outside {self.name} X aperture")
        if self.aperture_y is not None and abs(np.dot(rel, self.local_y)) > self.aperture_y:
            raise RuntimeError(f"outside {self.name} Y aperture")
        return t, hit, normal


@dataclass
class PlaneScanner:
    center: np.ndarray
    normal: np.ndarray
    pivot: np.ndarray
    rotation_axis: np.ndarray
    half_x: Optional[float] = None
    half_y: Optional[float] = None
    name: str = "S"

    def __post_init__(self):
        self.center = np.asarray(self.center, float)
        self.normal = unit(self.normal)
        self.pivot = np.asarray(self.pivot, float)
        self.rotation_axis = unit(self.rotation_axis)
        trial = np.array([1.0, 0.0, 0.0]) if abs(self.normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        self.local_x = unit(trial - np.dot(trial, self.normal)*self.normal)
        self.local_y = unit(np.cross(self.normal, self.local_x))

    def hit_and_reflect(self, origin, direction, mechanical_angle_rad):
        n = unit(rotate(self.normal, self.rotation_axis, mechanical_angle_rad))
        x = unit(rotate(self.local_x, self.rotation_axis, mechanical_angle_rad))
        y = unit(np.cross(n, x))
        c = self.pivot + rotate(self.center-self.pivot, self.rotation_axis, mechanical_angle_rad)
        o, d = np.asarray(origin, float), unit(direction)
        denom = np.dot(d, n)
        if abs(denom) < EPS:
            raise RuntimeError("ray parallel to S")
        t = np.dot(c-o, n)/denom
        if t <= 1e-9:
            raise RuntimeError("S is behind ray")
        hit = o+t*d
        rel = hit-c
        if self.half_x is not None and abs(np.dot(rel, x)) > self.half_x:
            raise RuntimeError("outside S X aperture")
        if self.half_y is not None and abs(np.dot(rel, y)) > self.half_y:
            raise RuntimeError("outside S Y aperture")
        return hit, reflect(d, n), n


def self_check():
    sph = ConicMirror(np.zeros(3), np.array([0.,0.,1.]), 100., 0., name="sphere")
    t, hit, normal = sph.intersect([0.,0.,500.], [0.,0.,-1.])
    assert abs(t-300.0) < 1e-9
    assert np.allclose(hit, [0.,0.,200.])
    assert np.allclose(reflect([0.,0.,-1.], normal), [0.,0.,1.])

    s = PlaneScanner(np.zeros(3), [0.,0.,1.], np.zeros(3), [1.,0.,0.])
    _, d_out, _ = s.hit_and_reflect([0.,0.,-10.], [0.,0.,1.], math.radians(5))
    angle = math.degrees(math.acos(np.clip(np.dot(d_out, [0.,0.,-1.]), -1., 1.)))
    assert abs(angle-10.0) < 1e-9
    print("conic_raytrace self-check: OK")


if __name__ == "__main__":
    self_check()
