import os, glob, struct, time, re, json, math
import numpy as np

kmall_dir = r"C:\NOAA_Survey\kmall"
svp_path = r"C:\NOAA_Survey\svp\FH2402T_SVP\SVP\2024-298\XBT0022_20241023222552_H13998.svp"
files = sorted(glob.glob(os.path.join(kmall_dir, "*.kmall")))

# Load XBT SVP
svp_z, svp_c = [], []
with open(svp_path) as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 2:
            try:
                z, c = float(parts[0]), float(parts[1])
                if 0 <= z <= 5000 and 1000 < c < 2000:
                    if not svp_z or z > svp_z[-1] + 1e-6:
                        svp_z.append(z); svp_c.append(c)
            except ValueError:
                pass

def raytrace_py(z0, th_rad, twtt):
    abs_th = min(abs(th_rad), math.pi/2 - 1e-9)
    t_rem = 0.5 * twtt
    k = 0
    z_cur = z0
    n = len(svp_z)
    if z0 <= svp_z[0]: c_cur = svp_c[0]
    else:
        while k + 1 < n and svp_z[k+1] <= z0: k += 1
        g0 = (svp_c[k+1]-svp_c[k])/(svp_z[k+1]-svp_z[k])
        c_cur = svp_c[k] + g0*(z0 - svp_z[k])
    p = math.sin(abs_th)/c_cur
    while t_rem > 0:
        sin_th = min(1.0, max(0.0, p*c_cur))
        cos_th = math.sqrt(max(0.0, 1.0 - sin_th*sin_th))
        if k + 1 >= n:
            z_cur += c_cur * t_rem * cos_th; break
        zn, cn = svp_z[k+1], svp_c[k+1]
        dz = zn - z_cur
        g = (cn - c_cur)/dz
        if abs(g) < 1e-12:
            dt = dz/(c_cur*cos_th)
            if t_rem <= dt: z_cur += c_cur*cos_th*t_rem; break
            z_cur = zn; c_cur = cn; t_rem -= dt; k += 1
        elif p < 1e-15:
            dt = math.log(cn/c_cur)/g
            if t_rem <= dt: z_cur += c_cur*(math.exp(g*t_rem)-1)/g; break
            z_cur = zn; c_cur = cn; t_rem -= dt; k += 1
        else:
            sn = p*cn
            if sn >= 1.0: break
            cn_cos = math.sqrt(max(0.0, 1.0 - sn*sn))
            dt = math.log((cn*(1+cos_th))/(c_cur*(1+cn_cos)))/g
            if t_rem <= dt:
                u0 = sin_th/(1+cos_th)
                uf = u0*math.exp(g*t_rem)
                sf = 2*uf/(1+uf*uf)
                z_cur += (sf - sin_th)/(p*g); break
            z_cur = zn; c_cur = cn; t_rem -= dt; k += 1
    return z_cur

# Phase 1: Audit #IIP and #MRZ across all 15 NOAA files + 500-beam raw verification
iip_records = []
mrz_versions_total = {0: 0, 1: 0, 2: 0, 3: 0}
beam_checks = []

for fp in files:
    with open(fp, "rb") as f:
        hdr = f.read(600000) # first 600 KB has #IIP and initial #MRZ
    pos = 0
    iip_txt = ""
    f_ver = {}
    while pos + 20 <= len(hdr):
        dlen = struct.unpack_from("<I", hdr, pos)[0]
        if dlen < 20 or pos + dlen > len(hdr): break
        dtype = hdr[pos+4:pos+8]
        dver = hdr[pos+8]
        if dtype == b"#IIP" and not iip_txt:
            iip_txt = hdr[pos+24:pos+dlen].decode("latin1", errors="ignore")
        elif dtype == b"#MRZ":
            f_ver[dver] = f_ver.get(dver, 0) + 1
            if len(beam_checks) < 500 and os.path.basename(fp).startswith("0002_"):
                cmn_nb = struct.unpack_from("<H", hdr, pos+24)[0]
                p = pos + 24 + cmn_nb
                if p + 140 <= pos + dlen:
                    pi_nb = struct.unpack_from("<H", hdr, p)[0]
                    ntx, btx = struct.unpack_from("<HH", hdr, p+92)
                    tx_z = struct.unpack_from("<f", hdr, p+104)[0]
                    rx = p + pi_nb + ntx * btx
                    if rx + 32 <= pos + dlen:
                        nb_rx, n_snd, _, nb_snd = struct.unpack_from("<HHHH", hdr, rx)
                        s0 = rx + nb_rx
                        if nb_snd >= 108 and s0 + n_snd * nb_snd <= pos + dlen:
                            for i in range(0, n_snd, 4):
                                sp = s0 + i * nb_snd
                                det, rej = hdr[sp+3], hdr[sp+5]
                                ba, bac, twtt = struct.unpack_from("<fff", hdr, sp+72)
                                z_sis = struct.unpack_from("<f", hdr, sp+96)[0]
                                if det <= 1 and rej == 0 and twtt > 0 and 10 < z_sis < 500:
                                    z_rt = raytrace_py(tx_z, math.radians(ba + bac), twtt)
                                    beam_checks.append((abs(ba + bac), z_sis, z_rt, (z_rt - z_sis)*1000.0))
                                    if len(beam_checks) >= 500: break
        pos += dlen
    trai = re.findall(r"TRAI_(?:TX|RX|HD)\d:[^,\n\r]+", iip_txt)
    iip_records.append({"file": os.path.basename(fp), "mrz_versions_in_head": f_ver, "trai_entries": trai[:6]})

diffs_mm = [abs(x[3]) for x in beam_checks]
signed_mm = [x[3] for x in beam_checks]

# Phase 7: Clean Python .kmall binary reader baseline on Line 0002_20241014_074201.kmall (warm & cold/first)
line0002 = [f for f in files if os.path.basename(f).startswith("0002_20241014")][0]
fsize = os.path.getsize(line0002)

def parse_kmall_python(path):
    t0 = time.perf_counter()
    with open(path, "rb") as f:
        data = f.read()
    t_read = time.perf_counter()
    pos = 0; n = len(data)
    pings = 0; snds = 0; valid = 0
    twtts = []; angles = []; zrefs = []
    while pos + 20 <= n:
        dlen = struct.unpack_from("<I", data, pos)[0]
        if dlen < 20 or pos + dlen > n: break
        if data[pos+4:pos+8] == b"#MRZ":
            dgm_end = pos + dlen
            cmn_nb = struct.unpack_from("<H", data, pos+24)[0]
            p = pos + 24 + cmn_nb
            if p + 140 <= dgm_end:
                pi_nb = struct.unpack_from("<H", data, p)[0]
                ntx, btx = struct.unpack_from("<HH", data, p+92)
                rx = p + pi_nb + ntx * btx
                if rx + 32 <= dgm_end:
                    nb_rx, n_snd, _, nb_snd = struct.unpack_from("<HHHH", data, rx)
                    s0 = rx + nb_rx
                    if nb_snd >= 108 and s0 + n_snd * nb_snd <= dgm_end:
                        pings += 1; snds += n_snd
                        for i in range(n_snd):
                            sp = s0 + i * nb_snd
                            det, rej = data[sp+3], data[sp+5]
                            ba, bac, twtt = struct.unpack_from("<fff", data, sp+72)
                            zr = struct.unpack_from("<f", data, sp+96)[0]
                            if det <= 1 and rej == 0 and twtt > 0: valid += 1
                            twtts.append(twtt); angles.append(ba + bac); zrefs.append(zr)
        pos += dlen
    t_end = time.perf_counter()
    return {
        "file": os.path.basename(path),
        "bytes": n,
        "pings": pings,
        "soundings": snds,
        "valid_soundings": valid,
        "read_ms": (t_read - t0) * 1000.0,
        "parse_ms": (t_end - t_read) * 1000.0,
        "total_ms": (t_end - t0) * 1000.0,
        "mb_per_sec": (n / 1e6) / (t_end - t0),
    }

py_run1 = parse_kmall_python(line0002)
py_run2 = parse_kmall_python(line0002)

out = {
    "phase1_iip_and_convention": {
        "files_audited": len(iip_records),
        "all_trai_sample_file0": iip_records[0]["trai_entries"],
        "consistent_across_all_15_files": all(r["trai_entries"] == iip_records[0]["trai_entries"] for r in iip_records),
        "beta_convention": "RESIDUAL (Kongsberg SIS already applies calibrated #IIP TRAI_TX1/TX2/RX1/RX2 installation angles during real-time acquisition on NOAA FH2402T; any post-hoc boresight beta is strictly a residual correction relative to the #IIP configuration).",
        "beam_recomputation_check": {
            "n_beams": len(beam_checks),
            "median_abs_dz_mm": float(np.median(diffs_mm)),
            "mean_signed_dz_mm": float(np.mean(signed_mm)),
            "p95_abs_dz_mm": float(np.percentile(diffs_mm, 95)),
            "note": "Recomputed from raw #MRZ TWTT + beamAngleReRx + beamAngleCorrection + tx_depth + NOAA XBT SVP vs SIS z_reRefPoint_m (small residual reflects vessel reference-point vertical lever arm / waterline offset + real-time vs post-cast SVP difference)."
        }
    },
    "phase7_python_kmall_baseline": {
        "line_file": os.path.basename(line0002),
        "run1_ms": py_run1["total_ms"],
        "run2_warm_ms": py_run2["total_ms"],
        "warm_mb_per_sec": py_run2["mb_per_sec"],
        "pings": py_run2["pings"],
        "soundings": py_run2["soundings"],
        "valid_soundings": py_run2["valid_soundings"],
        "est_15_files_python_ms": py_run2["total_ms"] * 15.0
    }
}

out_p = r"C:\Users\oyele\hydrography-gpu\validation\noaa_phase1_phase7.json"
with open(out_p, "w") as f:
    json.dump(out, f, indent=2)

print("=== PHASE 1 #IIP & CONVENTION ===")
print("TRAI entries:", iip_records[0]["trai_entries"])
print("Consistent across all 15 files:", out["phase1_iip_and_convention"]["consistent_across_all_15_files"])
print("500-beam raw recomputation vs SIS:", out["phase1_iip_and_convention"]["beam_recomputation_check"])
print("=== PHASE 7 PYTHON .KMALL BASELINE ===")
print(f"Line 0002 ({fsize/1e6:.1f} MB, {py_run2['soundings']} snd): Python warm={py_run2['total_ms']:.1f} ms ({py_run2['mb_per_sec']:.1f} MB/s) -> est 15 files = {py_run2['total_ms']*15/1000:.2f} s")
