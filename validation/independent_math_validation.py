import json, math, os
import mpmath as mp
import numpy as np
from scipy.integrate import solve_ivp

mp.mp.dps = 50  # 50-digit arbitrary precision

def mpmath_exact_raytrace(svp_z, svp_c, z0, theta0_deg, twtt):
    z_arr = [mp.mpf(str(v)) for v in svp_z]
    c_arr = [mp.mpf(str(v)) for v in svp_c]
    n = len(z_arr)
    z_cur = mp.mpf(str(z0))
    th0 = mp.mpf(str(theta0_deg)) * mp.pi / mp.mpf(180)
    sign = mp.mpf(-1) if th0 < 0 else mp.mpf(1)
    abs_th = abs(th0)
    t_rem = mp.mpf("0.5") * mp.mpf(str(twtt))

    k = 0
    if z_cur <= z_arr[0]:
        k = 0; c_cur = c_arr[0]
    elif z_cur >= z_arr[-1]:
        k = n - 1; c_cur = c_arr[-1]
    else:
        while k + 1 < n and z_arr[k + 1] <= z_cur:
            k += 1
        g0 = (c_arr[k + 1] - c_arr[k]) / (z_arr[k + 1] - z_arr[k])
        c_cur = c_arr[k] + g0 * (z_cur - z_arr[k])

    p = mp.sin(abs_th) / c_cur
    r_acc = mp.mpf(0)
    bounds = []

    while t_rem > 0:
        sin_th = min(mp.mpf(1), max(mp.mpf(0), p * c_cur))
        cos_th = mp.sqrt(max(mp.mpf(0), mp.mpf(1) - sin_th * sin_th))
        if k + 1 >= n:
            r_acc += c_cur * t_rem * sin_th
            z_cur += c_cur * t_rem * cos_th
            break
        z_next = z_arr[k + 1]
        c_next = c_arr[k + 1]
        dz = z_next - z_cur
        if dz <= 0:
            k += 1
            continue
        g = (c_next - c_cur) / dz
        if abs(g) < mp.mpf("1e-35"):
            vz = c_cur * cos_th
            if vz <= mp.mpf("1e-35"):
                r_acc += c_cur * t_rem * sin_th
                break
            dt_l = dz / vz
            if t_rem <= dt_l:
                r_acc += c_cur * t_rem * sin_th
                z_cur += vz * t_rem
                break
            else:
                r_acc += c_cur * dt_l * sin_th
                z_cur = z_next; c_cur = c_next; t_rem -= dt_l; k += 1
                bounds.append((k, float(sign * r_acc), float(z_cur)))
        elif p < mp.mpf("1e-35"):
            dt_l = mp.log(c_next / c_cur) / g
            if t_rem <= dt_l:
                z_cur += c_cur * (mp.exp(g * t_rem) - 1) / g
                break
            else:
                z_cur = z_next; c_cur = c_next; t_rem -= dt_l; k += 1
                bounds.append((k, float(sign * r_acc), float(z_cur)))
        else:
            sin_next = p * c_next
            if sin_next >= 1:
                u0 = sin_th / (1 + cos_th)
                dt_turn = (-mp.log(u0)) / g
                if t_rem <= dt_turn:
                    uf = u0 * mp.exp(g * t_rem)
                    den = 1 + uf * uf
                    sin_f = 2 * uf / den
                    cos_f = (1 - uf * uf) / den
                    r_acc += (cos_th - cos_f) / (p * g)
                    z_cur += (sin_f - sin_th) / (p * g)
                else:
                    r_acc += cos_th / (p * g)
                    z_cur += (1 - sin_th) / (p * g)
                break
            cos_next = mp.sqrt(max(mp.mpf(0), 1 - sin_next * sin_next))
            dt_l = mp.log((c_next * (1 + cos_th)) / (c_cur * (1 + cos_next))) / g
            if t_rem <= dt_l:
                u0 = sin_th / (1 + cos_th)
                uf = u0 * mp.exp(g * t_rem)
                den = 1 + uf * uf
                sin_f = 2 * uf / den
                cos_f = (1 - uf * uf) / den
                r_acc += (cos_th - cos_f) / (p * g)
                z_cur += (sin_f - sin_th) / (p * g)
                break
            else:
                r_acc += (cos_th - cos_next) / (p * g)
                z_cur = z_next; c_cur = c_next; t_rem -= dt_l; k += 1
                bounds.append((k, float(sign * r_acc), float(z_cur)))

    return float(z_cur), float(sign * r_acc), bounds

def dop853_ode_raytrace(svp_z, svp_c, z0, theta0_deg, twtt):
    """Completely independent adaptive DOP853 ODE solver for Snell's-law eikonal ray ODEs:
    dz/dt = c(z) cos(theta), dx/dt = c(z) sin(theta), dtheta/dt = g(z) sin(theta)."""
    z_arr = np.array(svp_z, dtype=np.float64)
    c_arr = np.array(svp_c, dtype=np.float64)
    t_target = 0.5 * twtt
    th_cur = math.radians(abs(theta0_deg))
    sign = -1.0 if theta0_deg < 0 else 1.0
    z_cur = float(z0)
    x_cur = 0.0
    t_cur = 0.0
    n = len(z_arr)

    # Locate starting layer
    k = 0
    while k + 1 < n and z_arr[k + 1] <= z_cur:
        k += 1

    while t_cur < t_target - 1e-15:
        if k + 1 >= n:
            c_const = c_arr[-1]
            dt = t_target - t_cur
            x_cur += c_const * math.sin(th_cur) * dt
            z_cur += c_const * math.cos(th_cur) * dt
            break
        z_lo, z_hi = z_arr[k], z_arr[k + 1]
        c_lo, c_hi = c_arr[k], c_arr[k + 1]
        g = (c_hi - c_lo) / (z_hi - z_lo)

        def rhs(t, y):
            z, x, th = y
            c = c_lo + g * (z - z_lo)
            return [c * math.cos(th), c * math.sin(th), g * math.sin(th)]

        def hit_bottom(t, y):
            return y[0] - z_hi
        hit_bottom.terminal = True
        hit_bottom.direction = 1

        def hit_turning(t, y):
            return y[2] - (0.5 * math.pi)
        hit_turning.terminal = True
        hit_turning.direction = 1

        sol = solve_ivp(
            rhs, (t_cur, t_target), [z_cur, x_cur, th_cur],
            method="DOP853", rtol=1e-13, atol=1e-15,
            events=[hit_bottom, hit_turning]
        )
        z_cur, x_cur, th_cur = float(sol.y[0, -1]), float(sol.y[1, -1]), float(sol.y[2, -1])
        t_cur = float(sol.t[-1])
        if len(sol.t_events[1]) > 0:
            break  # turning point reached
        if len(sol.t_events[0]) > 0:
            z_cur = z_hi
            k += 1
        else:
            break

    return z_cur, sign * x_cur

in_path = r"C:\Users\oyele\hydrography-gpu\validation\rust_math_outputs.json"
out_path = r"C:\Users\oyele\hydrography-gpu\validation\independent_math_validation.json"
with open(in_path, "r") as f:
    cases = json.load(f)

by_regime = {}
detailed = []
any_nan = False

for c in cases:
    mp_z, mp_r, mp_bounds = mpmath_exact_raytrace(c["svp_z"], c["svp_c"], c["z0"], c["theta0_deg"], c["twtt"])
    ode_z, ode_r = dop853_ode_raytrace(c["svp_z"], c["svp_c"], c["z0"], c["theta0_deg"], c["twtt"])

    vals = [c["cpu_fp64_z"], c["cpu_fp64_r"], c["gpu_fp64_z"], c["gpu_fp64_r"],
            c["cpu_fp32_z"], c["cpu_fp32_r"], c["gpu_fp32_z"], c["gpu_fp32_r"]]
    if any(not math.isfinite(v) for v in vals):
        any_nan = True

    rec = {
        "regime": c["regime"],
        "label": c["label"],
        "theta0_deg": c["theta0_deg"],
        "mpmath_z": mp_z, "mpmath_r": mp_r,
        "ode_z": ode_z, "ode_r": ode_r,
        "ode_vs_mpmath_dz_mm": abs(ode_z - mp_z) * 1000.0,
        "ode_vs_mpmath_dr_mm": abs(ode_r - mp_r) * 1000.0,
        "cpu_fp64_vs_mpmath_dz_mm": abs(c["cpu_fp64_z"] - mp_z) * 1000.0,
        "cpu_fp64_vs_mpmath_dr_mm": abs(c["cpu_fp64_r"] - mp_r) * 1000.0,
        "gpu_fp64_vs_mpmath_dz_mm": abs(c["gpu_fp64_z"] - mp_z) * 1000.0,
        "gpu_fp64_vs_mpmath_dr_mm": abs(c["gpu_fp64_r"] - mp_r) * 1000.0,
        "cpu_fp32_vs_mpmath_dz_mm": abs(c["cpu_fp32_z"] - mp_z) * 1000.0,
        "cpu_fp32_vs_mpmath_dr_mm": abs(c["cpu_fp32_r"] - mp_r) * 1000.0,
        "gpu_fp32_vs_mpmath_dz_mm": abs(c["gpu_fp32_z"] - mp_z) * 1000.0,
        "gpu_fp32_vs_mpmath_dr_mm": abs(c["gpu_fp32_r"] - mp_r) * 1000.0,
    }
    if c["intermediate_boundaries_cpu_fp64"] and mp_bounds:
        max_b_dz = 0.0
        max_b_dr = 0.0
        for (k1, r1, z1), (k2, r2, z2) in zip(c["intermediate_boundaries_cpu_fp64"], mp_bounds):
            max_b_dz = max(max_b_dz, abs(z1 - z2) * 1000.0)
            max_b_dr = max(max_b_dr, abs(r1 - r2) * 1000.0)
        rec["intermediate_boundaries_checked"] = min(len(c["intermediate_boundaries_cpu_fp64"]), len(mp_bounds))
        rec["intermediate_max_dz_mm"] = max_b_dz
        rec["intermediate_max_dr_mm"] = max_b_dr

    detailed.append(rec)
    by_regime.setdefault(c["regime"], []).append(rec)

summary = {}
for reg, items in by_regime.items():
    summary[reg] = {
        "n_cases": len(items),
        "ode_vs_mpmath_max_dz_mm": max(x["ode_vs_mpmath_dz_mm"] for x in items),
        "cpu_fp64_vs_mpmath_max_dz_mm": max(x["cpu_fp64_vs_mpmath_dz_mm"] for x in items),
        "cpu_fp64_vs_mpmath_max_dr_mm": max(x["cpu_fp64_vs_mpmath_dr_mm"] for x in items),
        "gpu_fp64_vs_mpmath_max_dz_mm": max(x["gpu_fp64_vs_mpmath_dz_mm"] for x in items),
        "gpu_fp64_vs_mpmath_max_dr_mm": max(x["gpu_fp64_vs_mpmath_dr_mm"] for x in items),
        "cpu_fp32_vs_mpmath_max_dz_mm": max(x["cpu_fp32_vs_mpmath_dz_mm"] for x in items),
        "cpu_fp32_vs_mpmath_max_dr_mm": max(x["cpu_fp32_vs_mpmath_dr_mm"] for x in items),
        "gpu_fp32_vs_mpmath_max_dz_mm": max(x["gpu_fp32_vs_mpmath_dz_mm"] for x in items),
        "gpu_fp32_vs_mpmath_max_dr_mm": max(x["gpu_fp32_vs_mpmath_dr_mm"] for x in items),
    }
    if any("intermediate_max_dz_mm" in x for x in items):
        summary[reg]["intermediate_max_dz_mm"] = max(x.get("intermediate_max_dz_mm", 0.0) for x in items)
        summary[reg]["intermediate_max_dr_mm"] = max(x.get("intermediate_max_dr_mm", 0.0) for x in items)

result = {
    "mpmath_precision_digits": 50,
    "ode_solver": "scipy.integrate.solve_ivp(method='DOP853', rtol=1e-13, atol=1e-15)",
    "zero_nans_or_infs": (not any_nan),
    "regime_summary": summary,
    "detailed_cases": detailed,
}
with open(out_path, "w") as f:
    json.dump(result, f, indent=2)

print("=== INDEPENDENT MATH VALIDATION SUMMARY (50-digit mpmath & DOP853 ODE) ===")
print("Zero NaNs/Infs:", not any_nan)
for reg, s in summary.items():
    print(f"  {reg:26s} | GPU64 dz={s['gpu_fp64_vs_mpmath_max_dz_mm']:.3e} mm | GPU32 dz={s['gpu_fp32_vs_mpmath_max_dz_mm']:.3e} mm | ODE dz={s['ode_vs_mpmath_max_dz_mm']:.3e} mm")
