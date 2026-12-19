use rayon::prelude::*;

/// Exact FP64 constant-gradient Snell's-law circular-arc ray tracer for a single beam.
#[inline]
pub fn raytrace_beam_f64(
    svp_z: &[f64],
    svp_c: &[f64],
    z0: f64,
    theta0: f64,
    twtt: f64,
) -> (f64, f64) {
    let (z, r, _) = raytrace_beam_f64_trace(svp_z, svp_c, z0, theta0, twtt, false);
    (z, r)
}

/// FP64 ray tracer that optionally records (layer_index, r_m, z_m) at every intermediate layer boundary.
pub fn raytrace_beam_f64_trace(
    svp_z: &[f64],
    svp_c: &[f64],
    z0: f64,
    theta0: f64,
    twtt: f64,
    record_boundaries: bool,
) -> (f64, f64, Vec<(usize, f64, f64)>) {
    let n = svp_z.len();
    let mut bounds = Vec::new();
    if n < 2 || twtt <= 0.0 || !twtt.is_finite() || !theta0.is_finite() {
        return (z0, 0.0, bounds);
    }

    let sign = if theta0 < 0.0 { -1.0 } else { 1.0 };
    let abs_theta0 = theta0.abs().min(std::f64::consts::FRAC_PI_2 - 1e-9);
    let mut t_rem = 0.5 * twtt;

    let mut k = 0usize;
    let mut z_cur = z0;
    let mut c_cur: f64;
    if z0 <= svp_z[0] {
        k = 0;
        c_cur = svp_c[0];
    } else if z0 >= svp_z[n - 1] {
        k = n - 1;
        c_cur = svp_c[n - 1];
    } else {
        while k + 1 < n && svp_z[k + 1] <= z0 {
            k += 1;
        }
        let dz_l = svp_z[k + 1] - svp_z[k];
        let g0 = (svp_c[k + 1] - svp_c[k]) / dz_l;
        c_cur = svp_c[k] + g0 * (z0 - svp_z[k]);
    }

    let p = abs_theta0.sin() / c_cur;
    let mut r_acc = 0.0f64;

    loop {
        if t_rem <= 0.0 {
            break;
        }

        let sin_th = (p * c_cur).clamp(0.0, 1.0);
        let cos_th = (1.0 - sin_th * sin_th).max(0.0).sqrt();

        if k + 1 >= n {
            r_acc += c_cur * t_rem * sin_th;
            z_cur += c_cur * t_rem * cos_th;
            break;
        }

        let z_next = svp_z[k + 1];
        let c_next = svp_c[k + 1];
        let dz = z_next - z_cur;
        if dz <= 0.0 {
            k += 1;
            continue;
        }
        let g = (c_next - c_cur) / dz;

        if g.abs() < 1e-7 {
            let vz = c_cur * cos_th;
            if vz <= 1e-15 {
                r_acc += c_cur * t_rem * sin_th;
                break;
            }
            let dt_layer = dz / vz;
            if t_rem <= dt_layer {
                r_acc += c_cur * t_rem * sin_th;
                z_cur += vz * t_rem;
                break;
            } else {
                r_acc += c_cur * dt_layer * sin_th;
                z_cur = z_next;
                c_cur = c_next;
                t_rem -= dt_layer;
                k += 1;
                if record_boundaries {
                    bounds.push((k, sign * r_acc, z_cur));
                }
            }
        } else if p < 1e-15 {
            let dt_layer = (c_next / c_cur).ln() / g;
            if t_rem <= dt_layer {
                z_cur += c_cur * ((g * t_rem).exp() - 1.0) / g;
                break;
            } else {
                z_cur = z_next;
                c_cur = c_next;
                t_rem -= dt_layer;
                k += 1;
                if record_boundaries {
                    bounds.push((k, sign * r_acc, z_cur));
                }
            }
        } else {
            let sin_next = p * c_next;
            if sin_next >= 1.0 {
                let u0 = sin_th / (1.0 + cos_th);
                let dt_turn = (-u0.ln()) / g;
                if t_rem <= dt_turn {
                    let uf = u0 * (g * t_rem).exp();
                    let denom = 1.0 + uf * uf;
                    let sin_f = (2.0 * uf) / denom;
                    let cos_f = (1.0 - uf * uf) / denom;
                    r_acc += (cos_th - cos_f) / (p * g);
                    z_cur += (sin_f - sin_th) / (p * g);
                } else {
                    r_acc += cos_th / (p * g);
                    z_cur += (1.0 - sin_th) / (p * g);
                }
                break;
            }

            let cos_next = (1.0 - sin_next * sin_next).max(0.0).sqrt();
            let dt_layer = ((c_next * (1.0 + cos_th)) / (c_cur * (1.0 + cos_next))).ln() / g;

            if t_rem <= dt_layer {
                let u0 = sin_th / (1.0 + cos_th);
                let uf = u0 * (g * t_rem).exp();
                let denom = 1.0 + uf * uf;
                let sin_f = (2.0 * uf) / denom;
                let cos_f = (1.0 - uf * uf) / denom;
                r_acc += (cos_th - cos_f) / (p * g);
                z_cur += (sin_f - sin_th) / (p * g);
                break;
            } else {
                r_acc += (cos_th - cos_next) / (p * g);
                z_cur = z_next;
                c_cur = c_next;
                t_rem -= dt_layer;
                k += 1;
                if record_boundaries {
                    bounds.push((k, sign * r_acc, z_cur));
                }
            }
        }
    }

    (z_cur, sign * r_acc, bounds)
}

/// FP32 constant-gradient Snell's-law circular-arc ray tracer for a single beam
/// (exact algorithmic match to the CUDA raytrace_fp32 kernel).
#[inline]
pub fn raytrace_beam_f32(
    svp_z: &[f32],
    svp_c: &[f32],
    z0: f32,
    theta0: f32,
    twtt: f32,
) -> (f32, f32) {
    let n = svp_z.len();
    if n < 2 || twtt <= 0.0 || !twtt.is_finite() || !theta0.is_finite() {
        return (z0, 0.0);
    }

    let sign = if theta0 < 0.0 { -1.0f32 } else { 1.0f32 };
    let abs_th = theta0.abs().min(1.570796f32);
    let mut t_rem = 0.5f32 * twtt;

    let mut k = 0usize;
    let mut z_cur = z0;
    let mut c_cur: f32;
    if z0 <= svp_z[0] {
        k = 0;
        c_cur = svp_c[0];
    } else if z0 >= svp_z[n - 1] {
        k = n - 1;
        c_cur = svp_c[n - 1];
    } else {
        while k + 1 < n && svp_z[k + 1] <= z0 {
            k += 1;
        }
        let dz_l = svp_z[k + 1] - svp_z[k];
        let g0 = (svp_c[k + 1] - svp_c[k]) / dz_l;
        c_cur = svp_c[k] + g0 * (z0 - svp_z[k]);
    }

    let p = abs_th.sin() / c_cur;
    let mut r_acc = 0.0f32;

    while t_rem > 0.0f32 {
        let sin_th = (p * c_cur).clamp(0.0f32, 1.0f32);
        let cos_th = (1.0f32 - sin_th * sin_th).max(0.0f32).sqrt();

        if k + 1 >= n {
            r_acc += c_cur * t_rem * sin_th;
            z_cur += c_cur * t_rem * cos_th;
            break;
        }

        let z_next = svp_z[k + 1];
        let c_next = svp_c[k + 1];
        let dz = z_next - z_cur;
        if dz <= 0.0f32 {
            k += 1;
            continue;
        }
        let g = (c_next - c_cur) / dz;

        if g.abs() < 1e-3f32 {
            let vz = c_cur * cos_th;
            if vz <= 1e-9f32 {
                r_acc += c_cur * t_rem * sin_th;
                break;
            }
            let dt_layer = dz / vz;
            if t_rem <= dt_layer {
                r_acc += c_cur * t_rem * sin_th;
                z_cur += vz * t_rem;
                break;
            } else {
                r_acc += c_cur * dt_layer * sin_th;
                z_cur = z_next;
                c_cur = c_next;
                t_rem -= dt_layer;
                k += 1;
            }
        } else if p < 1e-7f32 {
            let dt_layer = (c_next / c_cur).ln() / g;
            if t_rem <= dt_layer {
                z_cur += c_cur * ((g * t_rem).exp() - 1.0f32) / g;
                break;
            } else {
                z_cur = z_next;
                c_cur = c_next;
                t_rem -= dt_layer;
                k += 1;
            }
        } else {
            let sin_next = p * c_next;
            if sin_next >= 1.0f32 {
                let u0 = sin_th / (1.0f32 + cos_th);
                let dt_turn = (-u0.ln()) / g;
                if t_rem <= dt_turn {
                    let uf = u0 * (g * t_rem).exp();
                    let denom = 1.0f32 + uf * uf;
                    let sin_f = (2.0f32 * uf) / denom;
                    let cos_f = (1.0f32 - uf * uf) / denom;
                    r_acc += (cos_th - cos_f) / (p * g);
                    z_cur += (sin_f - sin_th) / (p * g);
                } else {
                    r_acc += cos_th / (p * g);
                    z_cur += (1.0f32 - sin_th) / (p * g);
                }
                break;
            }
            let cos_next = (1.0f32 - sin_next * sin_next).max(0.0f32).sqrt();
            let dt_layer = ((c_next * (1.0f32 + cos_th)) / (c_cur * (1.0f32 + cos_next))).ln() / g;
            if t_rem <= dt_layer {
                let u0 = sin_th / (1.0f32 + cos_th);
                let uf = u0 * (g * t_rem).exp();
                let denom = 1.0f32 + uf * uf;
                let sin_f = (2.0f32 * uf) / denom;
                let cos_f = (1.0f32 - uf * uf) / denom;
                r_acc += (cos_th - cos_f) / (p * g);
                z_cur += (sin_f - sin_th) / (p * g);
                break;
            } else {
                r_acc += (cos_th - cos_next) / (p * g);
                z_cur = z_next;
                c_cur = c_next;
                t_rem -= dt_layer;
                k += 1;
            }
        }
    }

    (z_cur, sign * r_acc)
}

pub fn raytrace_cpu_single(
    svp_z: &[f64],
    svp_c: &[f64],
    z0: &[f64],
    theta0: &[f64],
    twtt: &[f64],
    z_out: &mut [f64],
    r_out: &mut [f64],
) {
    let n = twtt.len();
    for i in 0..n {
        let (z, r) = raytrace_beam_f64(svp_z, svp_c, z0[i], theta0[i], twtt[i]);
        z_out[i] = z;
        r_out[i] = r;
    }
}

pub fn raytrace_cpu_rayon(
    svp_z: &[f64],
    svp_c: &[f64],
    z0: &[f64],
    theta0: &[f64],
    twtt: &[f64],
    z_out: &mut [f64],
    r_out: &mut [f64],
) {
    z_out
        .par_iter_mut()
        .zip(r_out.par_iter_mut())
        .enumerate()
        .for_each(|(i, (zo, ro))| {
            let (z, r) = raytrace_beam_f64(svp_z, svp_c, z0[i], theta0[i], twtt[i]);
            *zo = z;
            *ro = r;
        });
}

pub fn raytrace_cpu_single_f32(
    svp_z: &[f32],
    svp_c: &[f32],
    z0: &[f32],
    theta0: &[f32],
    twtt: &[f32],
    z_out: &mut [f32],
    r_out: &mut [f32],
) {
    let n = twtt.len();
    for i in 0..n {
        let (z, r) = raytrace_beam_f32(svp_z, svp_c, z0[i], theta0[i], twtt[i]);
        z_out[i] = z;
        r_out[i] = r;
    }
}

pub fn raytrace_cpu_rayon_f32(
    svp_z: &[f32],
    svp_c: &[f32],
    z0: &[f32],
    theta0: &[f32],
    twtt: &[f32],
    z_out: &mut [f32],
    r_out: &mut [f32],
) {
    z_out
        .par_iter_mut()
        .zip(r_out.par_iter_mut())
        .enumerate()
        .for_each(|(i, (zo, ro))| {
            let (z, r) = raytrace_beam_f32(svp_z, svp_c, z0[i], theta0[i], twtt[i]);
            *zo = z;
            *ro = r;
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_isovelocity_exact() {
        let svp_z = [0.0, 200.0];
        let svp_c = [1500.0, 1500.0];
        let theta = 45.0_f64.to_radians();
        let twtt = 0.04; // 0.02 s one-way => 30 m slant range
        let (z, r) = raytrace_beam_f64(&svp_z, &svp_c, 0.0, theta, twtt);
        let expected = 30.0 * theta.cos();
        assert!((z - expected).abs() < 1e-12);
        assert!((r - expected).abs() < 1e-12);
    }

    #[test]
    fn test_near_zero_gradient_continuity() {
        let theta = 50.0_f64.to_radians();
        let twtt = 0.06;
        let (z_iso, r_iso) = raytrace_beam_f64(&[0.0, 200.0], &[1500.0, 1500.0], 0.0, theta, twtt);
        let (z_tiny, r_tiny) = raytrace_beam_f64(&[0.0, 200.0], &[1500.0, 1500.0 + 2e-7 * 200.0], 0.0, theta, twtt);
        assert!((z_iso - z_tiny).abs() < 1e-5);
        assert!((r_iso - r_tiny).abs() < 1e-5);
    }

    #[test]
    fn test_critical_angle_no_nan() {
        let svp_z = [0.0, 200.0];
        let svp_c = [1480.0, 1480.0 + 2.0 * 200.0];
        let (z, r) = raytrace_beam_f64(&svp_z, &svp_c, 0.0, 75.0_f64.to_radians(), 0.5);
        assert!(z.is_finite() && r.is_finite());
        let (z32, r32) = raytrace_beam_f32(&[0.0, 200.0], &[1480.0, 1880.0], 0.0, 75.0_f32.to_radians(), 0.5);
        assert!(z32.is_finite() && r32.is_finite());
    }

    #[test]
    fn test_positive_and_negative_gradients_fp64_fp32() {
        let th = 45.0_f64.to_radians();
        let tw = 0.08;
        let (zp, rp) = raytrace_beam_f64(&[0.0, 200.0], &[1480.0, 1580.0], 0.0, th, tw);
        let (zn, rn) = raytrace_beam_f64(&[0.0, 200.0], &[1520.0, 1420.0], 0.0, th, tw);
        // Positive gradient refracts upward (shallower z, larger r); negative refracts downward (deeper z, smaller r)
        assert!(zp < zn && rp > rn);
        let (zp32, rp32) = raytrace_beam_f32(&[0.0, 200.0], &[1480.0, 1580.0], 0.0, th as f32, tw as f32);
        assert!((zp - zp32 as f64).abs() < 0.01);
        assert!((rp - rp32 as f64).abs() < 0.02);
    }

    #[test]
    fn test_multilayer_complete_trajectory_boundaries() {
        let svp_z = [0.0, 15.0, 35.0, 55.0, 80.0, 150.0];
        let svp_c = [1485.0, 1495.0, 1495.0, 1475.0, 1482.0, 1500.0];
        let (z, r, bounds) = raytrace_beam_f64_trace(&svp_z, &svp_c, 0.0, 45.0_f64.to_radians(), 0.16, true);
        assert!(bounds.len() >= 4, "Expected >= 4 intermediate layer boundaries, got {}", bounds.len());
        // Verify monotonic depth and range across all intermediate boundaries
        for w in bounds.windows(2) {
            assert!(w[1].2 > w[0].2, "Depth must increase monotonically across boundaries");
            assert!(w[1].1 > w[0].1, "Horizontal range must increase monotonically across boundaries");
        }
        assert!(z > bounds.last().unwrap().2);
        assert!(r > bounds.last().unwrap().1);
    }

    #[test]
    fn test_near_nadir_and_near_critical() {
        let svp_z = [0.0, 250.0];
        let svp_c = [1500.0, 1475.0];
        let (zn, rn) = raytrace_beam_f64(&svp_z, &svp_c, 0.0, 0.001_f64.to_radians(), 0.25);
        assert!(zn.is_finite() && zn > 180.0 && rn.abs() < 0.01);
        let (zc, rc) = raytrace_beam_f64(&svp_z, &svp_c, 0.0, 74.5_f64.to_radians(), 0.25);
        assert!(zc.is_finite() && rc.is_finite() && rc > 150.0);
    }
}
