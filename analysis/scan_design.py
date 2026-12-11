#!/usr/bin/env python3
"""First-order THz scan/pupil-relay calculation. Requires NumPy."""
from __future__ import annotations
import csv
import math
from pathlib import Path
import numpy as np

LAMBDA = 1.0
W_TARGET = 9.6
Z_TARGET = 2000.0
MAG = -3.0
D_S = 150.0
F1 = 100.0
CLIP = 0.01


def gaussian_budget():
    z_rayleigh = math.pi * W_TARGET**2 / LAMBDA
    w_exit = W_TARGET * math.sqrt(1.0 + (Z_TARGET / z_rayleigh)**2)
    factor = math.sqrt(-math.log(CLIP) / 2.0)
    return {
        "zR": z_rayleigh,
        "theta_waist_rad": LAMBDA / (math.pi * W_TARGET),
        "w_exit": w_exit,
        "D_exit": 2.0 * w_exit,
        "clear_factor": factor,
    }


def fields():
    xa = np.linspace(-126.6, 121.4, 32)
    xb = np.linspace(-122.6, 125.2, 32)
    out = []
    for row, (xs, y) in enumerate(((xa, -5.25), (xb, 5.25))):
        for x in xs:
            out.append((len(out), float(x), y, row))
    assert len(out) == 64
    return out


def scan_table(d_exit):
    for ds in (60.0, 100.0, 150.0):
        for theta in (10.0, 20.0, 30.0):
            phi = math.degrees(math.radians(theta) * d_exit / (2.0 * ds))
            print(f"DS={ds:5.1f} mm, output=±{theta:2.0f} deg, S=±{phi:6.2f} deg")


def main():
    g = gaussian_budget()
    d_exit = g["D_exit"]
    gain = D_S / d_exit
    pupil_mag = 1.0 / gain
    f2 = F1 * pupil_mag
    field_angle = math.atan(abs(MAG) * 126.6 / Z_TARGET)
    input_field = field_angle / gain
    scan = math.radians(20.0)
    phi = scan / (2.0 * gain)
    u_max = input_field + 2.0 * phi
    fwalk = F1 * math.tan(u_max)

    s_clear = 2.0 * g["clear_factor"] * (D_S / 2.0)
    exit_clear = 2.0 * g["clear_factor"] * (d_exit / 2.0)
    m4_x = s_clear + 2.0 * fwalk
    m4_y = s_clear + 2.0 * F1 * math.tan(math.atan(3.0 * 5.25 / Z_TARGET) / gain)
    m5_x = exit_clear + 2.0 * fwalk
    m5_y = exit_clear + 2.0 * F1 * math.tan(math.atan(3.0 * 5.25 / Z_TARGET) / gain)

    rows = []
    for scan_deg in (-20.0, -10.0, 0.0, 10.0, 20.0):
        scan_rad = math.radians(scan_deg)
        phi_deg = math.degrees(scan_rad / (2.0 * gain))
        for pix_id, x_obj, y_obj, row in fields():
            x_image = MAG * x_obj
            angle_field = math.atan2(x_image, Z_TARGET)
            angle_out = angle_field + scan_rad
            rows.append({
                "scan_deg": scan_deg,
                "S_mechanical_deg": phi_deg,
                "pixel_id": pix_id,
                "row": row,
                "object_x_mm": x_obj,
                "object_y_mm": y_obj,
                "field_angle_at_S_deg": math.degrees(angle_field / gain),
                "target_x_mm": Z_TARGET * math.tan(angle_out),
                "target_y_mm": -MAG * y_obj,
                "target_angle_deg": math.degrees(angle_out),
                "exit_pupil_B_mm": 0.0,
            })

    out = Path(__file__).resolve().parent / "results" / "scan_sweep.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    defocus_25 = g["zR"] * math.sqrt(1.25**2 - 1.0)
    astig_growth = math.sqrt(1.0 + (200.0 / g["zR"])**2)
    petzval_base = 1/899.23 - 1/893.96 + 1/1493.30
    petzval_relay = 1/200.0 - 1/(2*f2) + 1/4000.0

    print(f"Rayleigh range: {g['zR']:.2f} mm")
    print(f"Exit Gaussian diameter: {d_exit:.2f} mm")
    print(f"Waist divergence: {math.degrees(g['theta_waist_rad']):.3f} deg")
    print(f"1% clear aperture at S (normal projection): {s_clear:.1f} mm")
    print(f"1% clear aperture at exit pupil: {exit_clear:.1f} mm")
    print(f"ABCD magnitudes: |A|={pupil_mag:.6f}, B=0, |D|={gain:.6f}")
    print(f"4f relay: f1={F1:.2f}, f2={f2:.2f}, d12={F1+f2:.2f}, R4={2*F1:.2f}, R5={2*f2:.2f}")
    print(f"Mechanical S scan for ±20 deg output: ±{math.degrees(phi):.3f} deg")
    print(f"Field at S: ±{math.degrees(input_field):.3f} deg; field+scan: ±{math.degrees(u_max):.3f} deg")
    print(f"M4 footprint estimate: {m4_x:.1f} x {m4_y:.1f} mm")
    print(f"M5 footprint estimate: {m5_x:.1f} x {m5_y:.1f} mm")
    print(f"400 mm astigmatic separation: midpoint waist growth={astig_growth:.3f}")
    print(f"25% waist-growth defocus limit: ±{defocus_25:.1f} mm")
    print(f"Petzval estimates: TMA={petzval_base:.6e}, relay={petzval_relay:.6e}, total={petzval_base+petzval_relay:.6e} mm^-1")
    print(f"Wrote {len(rows)} chief-ray rows to {out}")
    scan_table(d_exit)

    assert abs(W_TARGET * g["theta_waist_rad"] - LAMBDA/math.pi) < 1e-12
    assert abs(pupil_mag * gain - 1.0) < 1e-12
    assert abs(math.degrees(phi) - 8.93) < 0.1
    assert len(rows) == 320
    assert 200.0 < defocus_25


if __name__ == "__main__":
    main()
