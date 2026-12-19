use kmall_rs::SoundingBatch;
use raytrace_gpu::GpuRaytracer;
use rayon::prelude::*;
use std::ffi::c_void;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct Candidate3D {
    pub roll_deg: f64,
    pub pitch_deg: f64,
    pub yaw_deg: f64,
    pub overlap_cells: usize,
    pub mean_stddev_cm: f64,
    pub rmse_diff_cm: f64,
}

#[derive(Debug, Clone)]
pub struct ObservabilityCurve {
    pub parameter: String,
    pub angles_deg: Vec<f64>,
    pub rmse_diff_cm: Vec<f64>,
    pub best_angle_deg: f64,
    pub min_rmse_cm: f64,
    pub curvature_m2_per_deg2: f64,
    pub dynamic_range_cm: f64,
    pub observable: bool,
}

#[derive(Debug, Clone)]
pub struct SpatialCorrelationInfo {
    pub cell_size_m: f64,
    pub overlap_cells: usize,
    pub lags_m: Vec<f64>,
    pub autocorr: Vec<f64>,
    pub correlation_length_m: f64,
    pub block_size_cells: usize,
    pub block_size_m: f64,
    pub active_spatial_blocks: usize,
}

#[derive(Debug, Clone)]
pub struct RollRecoveryTrial {
    pub label: String,
    pub injected_roll_deg: f64,
    pub noise_sigma_m: f64,
    pub recovered_roll_deg: f64,
    pub signed_error_deg: f64,
    pub abs_error_deg: f64,
    pub ci95_low_deg: f64,
    pub ci95_high_deg: f64,
    pub ci95_width_deg: f64,
    pub covered_by_ci95: bool,
    pub curvature_m2_per_deg2: f64,
    pub pre_rmse_cm: f64,
    pub post_rmse_cm: f64,
}

#[derive(Debug, Clone)]
pub struct Phase2RollRigorResult {
    pub n_soundings_l1: usize,
    pub n_soundings_l2: usize,
    pub cell_size_m: f64,
    pub overlap_cells: usize,
    pub baseline_best_roll_deg: f64,
    pub baseline_zero_rmse_cm: f64,
    pub baseline_best_rmse_cm: f64,
    pub observability_roll: ObservabilityCurve,
    pub observability_pitch: ObservabilityCurve,
    pub observability_yaw: ObservabilityCurve,
    pub spatial_correlation: SpatialCorrelationInfo,
    pub injected_grid_trials: Vec<RollRecoveryTrial>,
    pub monte_carlo_trials: Vec<RollRecoveryTrial>,
    pub mc_bias_deg: f64,
    pub mc_rmse_deg: f64,
    pub mc_ci95_coverage_pct: f64,
    pub mc_mean_ci95_width_deg: f64,
    pub mc_failure_rate_pct: f64,
}

#[derive(Debug, Clone)]
pub struct Boresight3DBenchResult {
    pub n_candidates: usize,
    pub n_soundings_total: usize,
    pub overlap_cells: usize,
    pub gpu_e2e_trials_ms: Vec<f64>,
    pub gpu_e2e_mean_ms: f64,
    pub gpu_e2e_sd_ms: f64,
    pub gpu_e2e_median_ms: f64,
    pub cpu_24t_ms: f64,
    pub gpu_vs_cpu24t_speedup: f64,
}

#[derive(Clone)]
struct LineProjected {
    x_world: Vec<f32>,
    y_world: Vec<f32>,
    x_along: Vec<f32>,
    y_across: Vec<f32>,
    z_orig: Vec<f32>,
    heading_rad: Vec<f32>,
}

fn project_line(batch: &SoundingBatch, lat0: f64, lon0: f64) -> LineProjected {
    let m_per_deg_lat = 111_132.92;
    let m_per_deg_lon = 111_412.84 * lat0.to_radians().cos();

    let n = batch.valid.len();
    let mut x_world = Vec::with_capacity(batch.valid_soundings);
    let mut y_world = Vec::with_capacity(batch.valid_soundings);
    let mut x_along = Vec::with_capacity(batch.valid_soundings);
    let mut y_across = Vec::with_capacity(batch.valid_soundings);
    let mut z_orig = Vec::with_capacity(batch.valid_soundings);
    let mut heading_rad = Vec::with_capacity(batch.valid_soundings);

    for i in 0..n {
        if batch.valid[i] == 0 {
            continue;
        }
        let z = batch.z_ref_m[i];
        let y = batch.y_ref_m[i];
        let x = batch.x_ref_m[i];
        let lat = batch.lat_deg[i];
        let lon = batch.lon_deg[i];
        if !z.is_finite() || !y.is_finite() || !x.is_finite() || !lat.is_finite() || !lon.is_finite() {
            continue;
        }
        if z < 5.0 || z > 1000.0 || y.abs() > 700.0 {
            continue;
        }
        let e = ((lon - lon0) * m_per_deg_lon) as f32;
        let nn = ((lat - lat0) * m_per_deg_lat) as f32;
        x_world.push(e);
        y_world.push(nn);
        x_along.push(x);
        y_across.push(y);
        z_orig.push(z);
        heading_rad.push(batch.heading_deg[i].to_radians());
    }

    LineProjected {
        x_world,
        y_world,
        x_along,
        y_across,
        z_orig,
        heading_rad,
    }
}

/// Crop both lines to their spatial intersection bounding box (+margin_m) so the overlap grid is compact.
fn crop_to_overlap(l1: &LineProjected, l2: &LineProjected, margin_m: f32) -> (LineProjected, LineProjected, f32, f32, f32, f32) {
    let bbox = |l: &LineProjected| {
        let mut x0 = f32::INFINITY;
        let mut x1 = f32::NEG_INFINITY;
        let mut y0 = f32::INFINITY;
        let mut y1 = f32::NEG_INFINITY;
        for &x in &l.x_world {
            if x < x0 { x0 = x; }
            if x > x1 { x1 = x; }
        }
        for &y in &l.y_world {
            if y < y0 { y0 = y; }
            if y > y1 { y1 = y; }
        }
        (x0, x1, y0, y1)
    };
    let (a_x0, a_x1, a_y0, a_y1) = bbox(l1);
    let (b_x0, b_x1, b_y0, b_y1) = bbox(l2);
    let x0 = a_x0.max(b_x0) - margin_m;
    let x1 = a_x1.min(b_x1) + margin_m;
    let y0 = a_y0.max(b_y0) - margin_m;
    let y1 = a_y1.min(b_y1) + margin_m;

    let filter = |l: &LineProjected| {
        let mut out = LineProjected {
            x_world: Vec::new(),
            y_world: Vec::new(),
            x_along: Vec::new(),
            y_across: Vec::new(),
            z_orig: Vec::new(),
            heading_rad: Vec::new(),
        };
        for i in 0..l.z_orig.len() {
            let x = l.x_world[i];
            let y = l.y_world[i];
            if x >= x0 && x <= x1 && y >= y0 && y <= y1 {
                out.x_world.push(x);
                out.y_world.push(y);
                out.x_along.push(l.x_along[i]);
                out.y_across.push(l.y_across[i]);
                out.z_orig.push(l.z_orig[i]);
                out.heading_rad.push(l.heading_rad[i]);
            }
        }
        out
    };
    (filter(l1), filter(l2), x0, x1, y0, y1)
}

/// Apply forward Roll rotation R_x(roll_deg) to raw beam vectors (x_a, y_a, z) and world (e, n).
fn rotate_roll_raw_beams(line: &LineProjected, roll_deg: f64, noise_sigma_m: f64, rng_seed: &mut u64) -> LineProjected {
    let (sr, cr) = (roll_deg.to_radians() as f32).sin_cos();
    let n = line.z_orig.len();
    let mut out = line.clone();

    let next_gauss = |seed: &mut u64| -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u1 = (((*seed >> 11) as f64) / ((1u64 << 53) as f64)).max(1e-12);
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u2 = ((*seed >> 11) as f64) / ((1u64 << 53) as f64);
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    };

    for i in 0..n {
        let ya = line.y_across[i];
        let z = line.z_orig[i] + if noise_sigma_m > 0.0 { next_gauss(rng_seed) * (noise_sigma_m as f32) } else { 0.0 };
        let y_new = ya * cr - z * sr;
        let z_new = ya * sr + z * cr;
        let dy_v = y_new - ya;
        let (sh, ch) = line.heading_rad[i].sin_cos();
        out.x_world[i] = line.x_world[i] + dy_v * ch;
        out.y_world[i] = line.y_world[i] - dy_v * sh;
        out.y_across[i] = y_new;
        out.z_orig[i] = z_new;
    }
    out
}

fn eval_candidate_3d_cpu(
    l1: &LineProjected,
    l2: &LineProjected,
    roll_deg: f64,
    pitch_deg: f64,
    yaw_deg: f64,
    x_min: f32,
    y_min: f32,
    inv_cell: f32,
    nx: usize,
    ny: usize,
) -> Candidate3D {
    let n_cells = nx * ny;
    let mut s1 = vec![0.0f64; n_cells];
    let mut s21 = vec![0.0f64; n_cells];
    let mut c1 = vec![0u32; n_cells];
    let mut s2 = vec![0.0f64; n_cells];
    let mut s22 = vec![0.0f64; n_cells];
    let mut c2 = vec![0u32; n_cells];

    let (sr, cr) = (roll_deg.to_radians() as f32).sin_cos();
    let (sp, cp) = (pitch_deg.to_radians() as f32).sin_cos();
    let (sy, cy) = (yaw_deg.to_radians() as f32).sin_cos();

    let accum = |l: &LineProjected, s: &mut [f64], s2: &mut [f64], c: &mut [u32]| {
        for i in 0..l.z_orig.len() {
            let xa = l.x_along[i];
            let ya = l.y_across[i];
            let z = l.z_orig[i];
            let y1 = ya * cr - z * sr;
            let z1 = ya * sr + z * cr;
            let x2 = xa * cp + z1 * sp;
            let z2 = -xa * sp + z1 * cp;
            let x3 = x2 * cy - y1 * sy;
            let y3 = x2 * sy + y1 * cy;
            let dx_v = x3 - xa;
            let dy_v = y3 - ya;
            let (sh, ch) = l.heading_rad[i].sin_cos();
            let e_new = l.x_world[i] + dx_v * sh + dy_v * ch;
            let n_new = l.y_world[i] + dx_v * ch - dy_v * sh;
            let gx = ((e_new - x_min) * inv_cell).floor() as isize;
            let gy = ((n_new - y_min) * inv_cell).floor() as isize;
            if gx >= 0 && gx < nx as isize && gy >= 0 && gy < ny as isize {
                let cell = (gy as usize) * nx + (gx as usize);
                let zd = z2 as f64;
                s[cell] += zd;
                s2[cell] += zd * zd;
                c[cell] += 1;
            }
        }
    };
    accum(l1, &mut s1, &mut s21, &mut c1);
    accum(l2, &mut s2, &mut s22, &mut c2);

    let mut ov = 0usize;
    let mut sum_std = 0.0f64;
    let mut sum_dsq = 0.0f64;
    for cell in 0..n_cells {
        let n1 = c1[cell];
        let n2 = c2[cell];
        if n1 >= 2 && n2 >= 2 {
            let dn1 = n1 as f64;
            let dn2 = n2 as f64;
            let m1 = s1[cell] / dn1;
            let m2 = s2[cell] / dn2;
            let diff = m1 - m2;
            let nt = dn1 + dn2;
            let st = s1[cell] + s2[cell];
            let s2t = s21[cell] + s22[cell];
            let mean = st / nt;
            let var = (s2t / nt - mean * mean).max(0.0);
            ov += 1;
            sum_std += var.sqrt() * 100.0;
            sum_dsq += diff * diff;
        }
    }
    if ov == 0 {
        Candidate3D { roll_deg, pitch_deg, yaw_deg, overlap_cells: 0, mean_stddev_cm: 999.0, rmse_diff_cm: 999.0 }
    } else {
        Candidate3D {
            roll_deg,
            pitch_deg,
            yaw_deg,
            overlap_cells: ov,
            mean_stddev_cm: sum_std / (ov as f64),
            rmse_diff_cm: (sum_dsq / (ov as f64)).sqrt() * 100.0,
        }
    }
}

fn run_3d_batch_gpu(
    l1: &LineProjected,
    l2: &LineProjected,
    candidates: &[(f64, f64, f64)],
    x_min: f32,
    y_min: f32,
    inv_cell: f32,
    nx: usize,
    ny: usize,
    gpu: &GpuRaytracer,
) -> Result<(Vec<Candidate3D>, f64), String> {
    let n_cells = nx * ny;
    let n_cand = candidates.len();
    let t_start = Instant::now();

    let d1_x = gpu.driver.alloc(l1.x_world.len() * 4)?;
    let d1_y = gpu.driver.alloc(l1.y_world.len() * 4)?;
    let d1_xa = gpu.driver.alloc(l1.x_along.len() * 4)?;
    let d1_ya = gpu.driver.alloc(l1.y_across.len() * 4)?;
    let d1_z = gpu.driver.alloc(l1.z_orig.len() * 4)?;
    let d1_h = gpu.driver.alloc(l1.heading_rad.len() * 4)?;

    let d2_x = gpu.driver.alloc(l2.x_world.len() * 4)?;
    let d2_y = gpu.driver.alloc(l2.y_world.len() * 4)?;
    let d2_xa = gpu.driver.alloc(l2.x_along.len() * 4)?;
    let d2_ya = gpu.driver.alloc(l2.y_across.len() * 4)?;
    let d2_z = gpu.driver.alloc(l2.z_orig.len() * 4)?;
    let d2_h = gpu.driver.alloc(l2.heading_rad.len() * 4)?;

    gpu.driver.htod(d1_x, &l1.x_world)?;
    gpu.driver.htod(d1_y, &l1.y_world)?;
    gpu.driver.htod(d1_xa, &l1.x_along)?;
    gpu.driver.htod(d1_ya, &l1.y_across)?;
    gpu.driver.htod(d1_z, &l1.z_orig)?;
    gpu.driver.htod(d1_h, &l1.heading_rad)?;

    gpu.driver.htod(d2_x, &l2.x_world)?;
    gpu.driver.htod(d2_y, &l2.y_world)?;
    gpu.driver.htod(d2_xa, &l2.x_along)?;
    gpu.driver.htod(d2_ya, &l2.y_across)?;
    gpu.driver.htod(d2_z, &l2.z_orig)?;
    gpu.driver.htod(d2_h, &l2.heading_rad)?;

    let dg_s1 = gpu.driver.alloc(n_cells * 8)?;
    let dg_s21 = gpu.driver.alloc(n_cells * 8)?;
    let dg_c1 = gpu.driver.alloc(n_cells * 4)?;
    let dg_s2 = gpu.driver.alloc(n_cells * 8)?;
    let dg_s22 = gpu.driver.alloc(n_cells * 8)?;
    let dg_c2 = gpu.driver.alloc(n_cells * 4)?;

    let d_out = gpu.driver.alloc(n_cand * 3 * 8)?;
    let zero_out = vec![0.0f64; n_cand * 3];
    gpu.driver.htod(d_out, &zero_out)?;

    let block_x = 256u32;
    let g1 = ((l1.z_orig.len() as u32) + block_x - 1) / block_x;
    let g2 = ((l2.z_orig.len() as u32) + block_x - 1) / block_x;
    let gc = ((n_cells as u32) + block_x - 1) / block_x;

    let mut n1_i = l1.z_orig.len() as i32;
    let mut n2_i = l2.z_orig.len() as i32;
    let mut n_cells_i = n_cells as i32;
    let mut xm = x_min;
    let mut ym = y_min;
    let mut ic = inv_cell;
    let mut nx_i = nx as i32;
    let mut ny_i = ny as i32;

    let mut p_d1_x = d1_x; let mut p_d1_y = d1_y; let mut p_d1_xa = d1_xa; let mut p_d1_ya = d1_ya; let mut p_d1_z = d1_z; let mut p_d1_h = d1_h;
    let mut p_d2_x = d2_x; let mut p_d2_y = d2_y; let mut p_d2_xa = d2_xa; let mut p_d2_ya = d2_ya; let mut p_d2_z = d2_z; let mut p_d2_h = d2_h;
    let mut p_s1 = dg_s1; let mut p_s21 = dg_s21; let mut p_c1 = dg_c1;
    let mut p_s2 = dg_s2; let mut p_s22 = dg_s22; let mut p_c2 = dg_c2;

    for (k, &(r_deg, p_deg, y_deg)) in candidates.iter().enumerate() {
        let mut z_params: [*mut c_void; 7] = [
            &mut p_s1 as *mut _ as *mut c_void,
            &mut p_s21 as *mut _ as *mut c_void,
            &mut p_c1 as *mut _ as *mut c_void,
            &mut p_s2 as *mut _ as *mut c_void,
            &mut p_s22 as *mut _ as *mut c_void,
            &mut p_c2 as *mut _ as *mut c_void,
            &mut n_cells_i as *mut _ as *mut c_void,
        ];
        gpu.driver.launch_1d(gpu.fn_zero_grid, gc, block_x, &mut z_params)?;

        let (mut sr, mut cr) = (r_deg.to_radians() as f32).sin_cos();
        let (mut sp, mut cp) = (p_deg.to_radians() as f32).sin_cos();
        let (mut sy, mut cy) = (y_deg.to_radians() as f32).sin_cos();

        let mut p1: [*mut c_void; 21] = [
            &mut p_d1_x as *mut _ as *mut c_void, &mut p_d1_y as *mut _ as *mut c_void,
            &mut p_d1_xa as *mut _ as *mut c_void, &mut p_d1_ya as *mut _ as *mut c_void,
            &mut p_d1_z as *mut _ as *mut c_void, &mut p_d1_h as *mut _ as *mut c_void,
            &mut n1_i as *mut _ as *mut c_void,
            &mut cr as *mut _ as *mut c_void, &mut sr as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void, &mut sp as *mut _ as *mut c_void,
            &mut cy as *mut _ as *mut c_void, &mut sy as *mut _ as *mut c_void,
            &mut xm as *mut _ as *mut c_void, &mut ym as *mut _ as *mut c_void,
            &mut ic as *mut _ as *mut c_void, &mut nx_i as *mut _ as *mut c_void,
            &mut ny_i as *mut _ as *mut c_void,
            &mut p_s1 as *mut _ as *mut c_void, &mut p_s21 as *mut _ as *mut c_void,
            &mut p_c1 as *mut _ as *mut c_void,
        ];
        gpu.driver.launch_1d(gpu.fn_boresight_3d, g1, block_x, &mut p1)?;

        let mut p2: [*mut c_void; 21] = [
            &mut p_d2_x as *mut _ as *mut c_void, &mut p_d2_y as *mut _ as *mut c_void,
            &mut p_d2_xa as *mut _ as *mut c_void, &mut p_d2_ya as *mut _ as *mut c_void,
            &mut p_d2_z as *mut _ as *mut c_void, &mut p_d2_h as *mut _ as *mut c_void,
            &mut n2_i as *mut _ as *mut c_void,
            &mut cr as *mut _ as *mut c_void, &mut sr as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void, &mut sp as *mut _ as *mut c_void,
            &mut cy as *mut _ as *mut c_void, &mut sy as *mut _ as *mut c_void,
            &mut xm as *mut _ as *mut c_void, &mut ym as *mut _ as *mut c_void,
            &mut ic as *mut _ as *mut c_void, &mut nx_i as *mut _ as *mut c_void,
            &mut ny_i as *mut _ as *mut c_void,
            &mut p_s2 as *mut _ as *mut c_void, &mut p_s22 as *mut _ as *mut c_void,
            &mut p_c2 as *mut _ as *mut c_void,
        ];
        gpu.driver.launch_1d(gpu.fn_boresight_3d, g2, block_x, &mut p2)?;

        let mut out_ptr = d_out + (k * 3 * 8) as u64;
        let mut r_params: [*mut c_void; 8] = [
            &mut p_s1 as *mut _ as *mut c_void, &mut p_s21 as *mut _ as *mut c_void,
            &mut p_c1 as *mut _ as *mut c_void, &mut p_s2 as *mut _ as *mut c_void,
            &mut p_s22 as *mut _ as *mut c_void, &mut p_c2 as *mut _ as *mut c_void,
            &mut n_cells_i as *mut _ as *mut c_void, &mut out_ptr as *mut _ as *mut c_void,
        ];
        gpu.driver.launch_1d(gpu.fn_reduce_overlap, gc, block_x, &mut r_params)?;
    }

    gpu.driver.sync()?;
    let mut h_out = vec![0.0f64; n_cand * 3];
    gpu.driver.dtoh(&mut h_out, d_out)?;
    gpu.driver.sync()?;
    for ptr in [
        d1_x, d1_y, d1_xa, d1_ya, d1_z, d1_h,
        d2_x, d2_y, d2_xa, d2_ya, d2_z, d2_h,
        dg_s1, dg_s21, dg_c1, dg_s2, dg_s22, dg_c2, d_out,
    ] {
        gpu.driver.free(ptr);
    }
    let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;

    let mut out = Vec::with_capacity(n_cand);
    for (k, &(r_deg, p_deg, y_deg)) in candidates.iter().enumerate() {
        let ov = h_out[3 * k].round() as usize;
        let sum_std = h_out[3 * k + 1];
        let sum_dsq = h_out[3 * k + 2];
        if ov == 0 {
            out.push(Candidate3D { roll_deg: r_deg, pitch_deg: p_deg, yaw_deg: y_deg, overlap_cells: 0, mean_stddev_cm: 999.0, rmse_diff_cm: 999.0 });
        } else {
            out.push(Candidate3D {
                roll_deg: r_deg, pitch_deg: p_deg, yaw_deg: y_deg,
                overlap_cells: ov,
                mean_stddev_cm: sum_std / (ov as f64),
                rmse_diff_cm: (sum_dsq / (ov as f64)).sqrt() * 100.0,
            });
        }
    }
    Ok((out, elapsed_ms))
}

/// Measure 2D spatial correlation length of overlap residuals (z1 - z2) and derive block size.
fn measure_spatial_correlation(
    l1: &LineProjected,
    l2: &LineProjected,
    x_min: f32,
    y_min: f32,
    cell_m: f32,
    nx: usize,
    ny: usize,
) -> SpatialCorrelationInfo {
    let inv_cell = 1.0f32 / cell_m;
    let n_cells = nx * ny;
    let mut s1 = vec![0.0f64; n_cells];
    let mut c1 = vec![0u32; n_cells];
    let mut s2 = vec![0.0f64; n_cells];
    let mut c2 = vec![0u32; n_cells];

    let accum = |l: &LineProjected, s: &mut [f64], c: &mut [u32]| {
        for i in 0..l.z_orig.len() {
            let gx = ((l.x_world[i] - x_min) * inv_cell).floor() as isize;
            let gy = ((l.y_world[i] - y_min) * inv_cell).floor() as isize;
            if gx >= 0 && gx < nx as isize && gy >= 0 && gy < ny as isize {
                let cell = (gy as usize) * nx + (gx as usize);
                s[cell] += l.z_orig[i] as f64;
                c[cell] += 1;
            }
        }
    };
    accum(l1, &mut s1, &mut c1);
    accum(l2, &mut s2, &mut c2);

    let mut res = vec![f64::NAN; n_cells];
    let mut vals = Vec::new();
    for i in 0..n_cells {
        if c1[i] >= 3 && c2[i] >= 3 {
            let d = (s1[i] / c1[i] as f64) - (s2[i] / c2[i] as f64);
            res[i] = d;
            vals.push(d);
        }
    }
    let ov = vals.len();
    let mean = if ov > 0 { vals.iter().sum::<f64>() / (ov as f64) } else { 0.0 };
    let var = if ov > 1 { vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (ov as f64) } else { 1.0 };

    let mut lags_m = Vec::new();
    let mut autocorr = Vec::new();
    let mut corr_len_m = (cell_m as f64) * 2.0;
    let mut found_e = false;

    for lag in 1..=15usize {
        let mut prod = 0.0f64;
        let mut cnt = 0usize;
        for gy in 0..ny {
            for gx in 0..nx {
                let v0 = res[gy * nx + gx];
                if !v0.is_finite() { continue; }
                let d0 = v0 - mean;
                if gx + lag < nx {
                    let vx = res[gy * nx + (gx + lag)];
                    if vx.is_finite() {
                        prod += d0 * (vx - mean);
                        cnt += 1;
                    }
                }
                if gy + lag < ny {
                    let vy = res[(gy + lag) * nx + gx];
                    if vy.is_finite() {
                        prod += d0 * (vy - mean);
                        cnt += 1;
                    }
                }
            }
        }
        let rho = if cnt > 10 && var > 1e-12 { (prod / cnt as f64) / var } else { 0.0 };
        let lm = (lag as f64) * (cell_m as f64);
        lags_m.push(lm);
        autocorr.push(rho);
        if !found_e && rho <= (1.0 / std::f64::consts::E) {
            corr_len_m = lm;
            found_e = true;
        }
    }
    if !found_e {
        corr_len_m = 15.0 * (cell_m as f64);
    }

    // Spatial block size >= 2 * correlation length, clamped to [4, 24] cells
    let block_cells = (((2.0 * corr_len_m) / (cell_m as f64)).ceil() as usize).clamp(4, 24);
    let tx_n = (nx + block_cells - 1) / block_cells;
    let ty_n = (ny + block_cells - 1) / block_cells;
    let mut block_cnt = vec![0usize; tx_n * ty_n];
    for gy in 0..ny {
        for gx in 0..nx {
            if res[gy * nx + gx].is_finite() {
                block_cnt[(gy / block_cells) * tx_n + (gx / block_cells)] += 1;
            }
        }
    }
    let active_blocks = block_cnt.iter().filter(|&&c| c >= 3).count();

    SpatialCorrelationInfo {
        cell_size_m: cell_m as f64,
        overlap_cells: ov,
        lags_m,
        autocorr,
        correlation_length_m: corr_len_m,
        block_size_cells: block_cells,
        block_size_m: (block_cells as f64) * (cell_m as f64),
        active_spatial_blocks: active_blocks,
    }
}

/// Recover 1D Roll on GPU (coarse + 0.01 deg fine + parabolic) and compute 200-resample
/// spatial-block-bootstrap 95% CI using the correlation-derived block size!
fn recover_roll_with_block_bootstrap(
    l1: &LineProjected,
    l2: &LineProjected,
    x_min: f32,
    y_min: f32,
    cell_m: f32,
    nx: usize,
    ny: usize,
    block_cells: usize,
    gpu: &GpuRaytracer,
    boot_seed: u64,
) -> Result<(f64, f64, f64, f64, f64, f64), String> {
    let inv_cell = 1.0f32 / cell_m;
    // 1. Coarse GPU sweep [-1.5, +1.5] step 0.05 (61 candidates)
    let coarse: Vec<(f64, f64, f64)> = (-30..=30).map(|k| (k as f64 * 0.05, 0.0, 0.0)).collect();
    let (cres, _) = run_3d_batch_gpu(l1, l2, &coarse, x_min, y_min, inv_cell, nx, ny, gpu)?;
    let pre_rmse = cres[30].rmse_diff_cm;
    let cbest = cres.iter().min_by(|a, b| a.rmse_diff_cm.partial_cmp(&b.rmse_diff_cm).unwrap()).unwrap().roll_deg;

    // 2. Fine GPU sweep around cbest +-0.10 step 0.01 (21 candidates)
    let fine: Vec<(f64, f64, f64)> = (-10..=10).map(|k| (cbest + k as f64 * 0.01, 0.0, 0.0)).collect();
    let (fres, _) = run_3d_batch_gpu(l1, l2, &fine, x_min, y_min, inv_cell, nx, ny, gpu)?;
    let (best_idx, best_c) = fres.iter().enumerate().min_by(|a, b| a.1.rmse_diff_cm.partial_cmp(&b.1.rmse_diff_cm).unwrap()).unwrap();
    let mut best_roll = best_c.roll_deg;
    let post_rmse = best_c.rmse_diff_cm;

    // Parabolic sub-grid interpolation & curvature d^2 L / d beta^2 (L in m^2)
    let mut curvature = 0.0f64;
    if best_idx > 0 && best_idx + 1 < fres.len() {
        let jm = (fres[best_idx - 1].rmse_diff_cm / 100.0).powi(2);
        let j0 = (fres[best_idx].rmse_diff_cm / 100.0).powi(2);
        let jp = (fres[best_idx + 1].rmse_diff_cm / 100.0).powi(2);
        let h = 0.01f64;
        let denom = jm - 2.0 * j0 + jp;
        curvature = denom / (h * h);
        if denom > 1e-15 {
            let frac = 0.5 * (jm - jp) / denom;
            best_roll += frac.clamp(-0.5, 0.5) * h;
        }
    }

    // 3. Spatial block bootstrap (200 resamples) over 15-point local profile around best_roll
    let n_cells = nx * ny;
    let tx_n = (nx + block_cells - 1) / block_cells;
    let ty_n = (ny + block_cells - 1) / block_cells;
    let n_tiles = tx_n * ty_n;
    let step = 0.015f64;
    let offsets: Vec<f64> = (-7..=7).map(|k| best_roll + (k as f64) * step).collect();

    let profiles: Vec<(Vec<f64>, Vec<usize>)> = offsets
        .par_iter()
        .map(|&r_deg| {
            let mut s1 = vec![0.0f64; n_cells];
            let mut c1 = vec![0u32; n_cells];
            let mut s2 = vec![0.0f64; n_cells];
            let mut c2 = vec![0u32; n_cells];
            let (sr, cr) = (r_deg.to_radians() as f32).sin_cos();
            let accum = |l: &LineProjected, s: &mut [f64], c: &mut [u32]| {
                for i in 0..l.z_orig.len() {
                    let ya = l.y_across[i];
                    let z = l.z_orig[i];
                    let y1 = ya * cr - z * sr;
                    let z1 = ya * sr + z * cr;
                    let dy_v = y1 - ya;
                    let (sh, ch) = l.heading_rad[i].sin_cos();
                    let e_new = l.x_world[i] + dy_v * ch;
                    let n_new = l.y_world[i] - dy_v * sh;
                    let gx = ((e_new - x_min) * inv_cell).floor() as isize;
                    let gy = ((n_new - y_min) * inv_cell).floor() as isize;
                    if gx >= 0 && gx < nx as isize && gy >= 0 && gy < ny as isize {
                        let cell = (gy as usize) * nx + (gx as usize);
                        s[cell] += z1 as f64;
                        c[cell] += 1;
                    }
                }
            };
            accum(l1, &mut s1, &mut c1);
            accum(l2, &mut s2, &mut c2);

            let mut t_dsq = vec![0.0f64; n_tiles];
            let mut t_cnt = vec![0usize; n_tiles];
            for gy in 0..ny {
                let ty = gy / block_cells;
                for gx in 0..nx {
                    let cell = gy * nx + gx;
                    if c1[cell] >= 3 && c2[cell] >= 3 {
                        let d = (s1[cell] / c1[cell] as f64) - (s2[cell] / c2[cell] as f64);
                        let t = ty * tx_n + (gx / block_cells);
                        t_dsq[t] += d * d;
                        t_cnt[t] += 1;
                    }
                }
            }
            (t_dsq, t_cnt)
        })
        .collect();

    let mid = offsets.len() / 2;
    let active_tiles: Vec<usize> = (0..n_tiles).filter(|&t| profiles[mid].1[t] >= 3).collect();
    let n_active = active_tiles.len().max(1);

    let n_boot = 200usize;
    let mut seed = boot_seed ^ 0x9E3779B97F4A7C15u64;
    let mut boot_vals = Vec::with_capacity(n_boot);
    for _ in 0..n_boot {
        let mut weights = vec![0usize; n_active];
        for _ in 0..n_active {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let idx = ((seed >> 33) as usize) % n_active;
            weights[idx] += 1;
        }
        let mut costs = Vec::with_capacity(offsets.len());
        for (td, tc) in &profiles {
            let mut num = 0.0f64;
            let mut den = 0usize;
            for (ai, &t) in active_tiles.iter().enumerate() {
                let w = weights[ai];
                if w > 0 {
                    num += (w as f64) * td[t];
                    den += w * tc[t];
                }
            }
            costs.push(if den > 0 { num / den as f64 } else { 1e9 });
        }
        let mi = costs.iter().enumerate().min_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        let mut r_est = offsets[mi];
        if mi > 0 && mi + 1 < costs.len() {
            let denom = costs[mi - 1] - 2.0 * costs[mi] + costs[mi + 1];
            if denom > 1e-15 {
                let frac = 0.5 * (costs[mi - 1] - costs[mi + 1]) / denom;
                r_est += frac.clamp(-0.5, 0.5) * step;
            }
        }
        boot_vals.push(r_est);
    }
    boot_vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let ci_lo = boot_vals[(n_boot as f64 * 0.025).floor() as usize];
    let ci_hi = boot_vals[((n_boot as f64 * 0.975).ceil() as usize).min(n_boot - 1)];

    Ok((best_roll, ci_lo, ci_hi, curvature, pre_rmse, post_rmse))
}

/// Frozen v3.1 Phase 2: Observability + Spatial Block Bootstrap + Roll Grid + 20-Draw Noisy Monte Carlo.
pub fn run_phase2_roll_recovery_rigor(
    line1: &SoundingBatch,
    line2: &SoundingBatch,
    gpu: &GpuRaytracer,
) -> Result<Phase2RollRigorResult, String> {
    let lat0 = line1.lat_deg.iter().copied().find(|v| v.is_finite()).unwrap_or(42.52);
    let lon0 = line1.lon_deg.iter().copied().find(|v| v.is_finite()).unwrap_or(-68.15);
    let l1_full = project_line(line1, lat0, lon0);
    let l2_full = project_line(line2, lat0, lon0);
    let (l1, l2, x_min, x_max, y_min, y_max) = crop_to_overlap(&l1_full, &l2_full, 24.0);

    // Choose 4.0 m grid cell for ~190 m ocean depth (or 2.0 m if compact)
    let cell_m = 4.0f32;
    let inv_cell = 1.0f32 / cell_m;
    let nx = (((x_max - x_min) / cell_m).ceil() as usize).max(1);
    let ny = (((y_max - y_min) / cell_m).ceil() as usize).max(1);

    // Step 2a: Observability check for Roll, Pitch, Yaw
    let make_obs = |param: &str, cands: Vec<(f64, f64, f64)>, step: f64| -> Result<ObservabilityCurve, String> {
        let (res, _) = run_3d_batch_gpu(&l1, &l2, &cands, x_min, y_min, inv_cell, nx, ny, gpu)?;
        let angles: Vec<f64> = cands.iter().map(|&(r, p, y)| match param { "Roll" => r, "Pitch" => p, _ => y }).collect();
        let rmses: Vec<f64> = res.iter().map(|c| c.rmse_diff_cm).collect();
        let (mi, &min_r) = rmses.iter().enumerate().min_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap();
        let max_r = rmses.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let curv = if mi > 0 && mi + 1 < rmses.len() {
            let jm = (rmses[mi - 1] / 100.0).powi(2);
            let j0 = (rmses[mi] / 100.0).powi(2);
            let jp = (rmses[mi + 1] / 100.0).powi(2);
            (jm - 2.0 * j0 + jp) / (step * step)
        } else {
            0.0
        };
        let dyn_range = max_r - min_r;
        let obs = mi > 0 && mi + 1 < rmses.len() && curv > 1e-4 && dyn_range > 2.0;
        Ok(ObservabilityCurve {
            parameter: param.to_string(),
            best_angle_deg: angles[mi],
            angles_deg: angles,
            rmse_diff_cm: rmses,
            min_rmse_cm: min_r,
            curvature_m2_per_deg2: curv,
            dynamic_range_cm: dyn_range,
            observable: obs,
        })
    };

    let obs_roll = make_obs("Roll", (-40..=40).map(|k| (k as f64 * 0.05, 0.0, 0.0)).collect(), 0.05)?;
    let obs_pitch = make_obs("Pitch", (-20..=20).map(|k| (0.0, k as f64 * 0.10, 0.0)).collect(), 0.10)?;
    let obs_yaw = make_obs("Yaw", (-20..=20).map(|k| (0.0, 0.0, k as f64 * 0.20)).collect(), 0.20)?;

    let baseline_zero_rmse = obs_roll.rmse_diff_cm[40];
    let baseline_best_roll = obs_roll.best_angle_deg;
    let baseline_best_rmse = obs_roll.min_rmse_cm;

    // Align baseline by baseline_best_roll so synthetic injections have exact ground truth = injected_roll
    let mut dummy_seed = 1u64;
    let l1_base = rotate_roll_raw_beams(&l1, baseline_best_roll, 0.0, &mut dummy_seed);
    let l2_base = rotate_roll_raw_beams(&l2, baseline_best_roll, 0.0, &mut dummy_seed);

    // Step 2b: Spatial correlation length & block size
    let sp_corr = measure_spatial_correlation(&l1_base, &l2_base, x_min, y_min, cell_m, nx, ny);
    let block_cells = sp_corr.block_size_cells;

    // Step 2c: Injected Roll Grid (+-0.2, +-0.5, +-1.0 deg) — raw beam vector rotation
    let grid_levels = [-1.0, -0.5, -0.2, 0.2, 0.5, 1.0];
    let mut grid_trials = Vec::with_capacity(grid_levels.len());
    for (idx, &true_r) in grid_levels.iter().enumerate() {
        let mut s = 100 + idx as u64;
        let p1 = rotate_roll_raw_beams(&l1_base, -true_r, 0.0, &mut s);
        let p2 = rotate_roll_raw_beams(&l2_base, -true_r, 0.0, &mut s);
        let (rec, lo, hi, curv, pre, post) = recover_roll_with_block_bootstrap(
            &p1, &p2, x_min, y_min, cell_m, nx, ny, block_cells, gpu, 1000 + idx as u64,
        )?;
        let serr = rec - true_r;
        grid_trials.push(RollRecoveryTrial {
            label: format!("grid_{:+.1}deg", true_r),
            injected_roll_deg: true_r,
            noise_sigma_m: 0.0,
            recovered_roll_deg: rec,
            signed_error_deg: serr,
            abs_error_deg: serr.abs(),
            ci95_low_deg: lo,
            ci95_high_deg: hi,
            ci95_width_deg: hi - lo,
            covered_by_ci95: true_r >= lo && true_r <= hi,
            curvature_m2_per_deg2: curv,
            pre_rmse_cm: pre,
            post_rmse_cm: post,
        });
    }

    // Step 2d: 20 Noisy Monte Carlo draws (random Roll in [-1.0, +1.0], 5 cm Gaussian sounding noise)
    let mut mc_seed = 0x517CC1B727220A95u64;
    let mut mc_trials = Vec::with_capacity(20);
    for draw in 0..20usize {
        mc_seed = mc_seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((mc_seed >> 11) as f64) / ((1u64 << 53) as f64);
        let true_r = -1.0 + 2.0 * u;
        let p1 = rotate_roll_raw_beams(&l1_base, -true_r, 0.05, &mut mc_seed);
        let p2 = rotate_roll_raw_beams(&l2_base, -true_r, 0.05, &mut mc_seed);
        let (rec, lo, hi, curv, pre, post) = recover_roll_with_block_bootstrap(
            &p1, &p2, x_min, y_min, cell_m, nx, ny, block_cells, gpu, 2000 + draw as u64,
        )?;
        let serr = rec - true_r;
        mc_trials.push(RollRecoveryTrial {
            label: format!("mc_draw_{:02}", draw + 1),
            injected_roll_deg: true_r,
            noise_sigma_m: 0.05,
            recovered_roll_deg: rec,
            signed_error_deg: serr,
            abs_error_deg: serr.abs(),
            ci95_low_deg: lo,
            ci95_high_deg: hi,
            ci95_width_deg: hi - lo,
            covered_by_ci95: true_r >= lo && true_r <= hi,
            curvature_m2_per_deg2: curv,
            pre_rmse_cm: pre,
            post_rmse_cm: post,
        });
    }

    let n_mc = mc_trials.len() as f64;
    let mc_bias = mc_trials.iter().map(|t| t.signed_error_deg).sum::<f64>() / n_mc;
    let mc_rmse = (mc_trials.iter().map(|t| t.signed_error_deg.powi(2)).sum::<f64>() / n_mc).sqrt();
    let mc_cov = 100.0 * (mc_trials.iter().filter(|t| t.covered_by_ci95).count() as f64) / n_mc;
    let mc_width = mc_trials.iter().map(|t| t.ci95_width_deg).sum::<f64>() / n_mc;
    let mc_fail = 100.0 * (mc_trials.iter().filter(|t| t.abs_error_deg > 0.10).count() as f64) / n_mc;

    Ok(Phase2RollRigorResult {
        n_soundings_l1: l1.z_orig.len(),
        n_soundings_l2: l2.z_orig.len(),
        cell_size_m: cell_m as f64,
        overlap_cells: sp_corr.overlap_cells,
        baseline_best_roll_deg: baseline_best_roll,
        baseline_zero_rmse_cm: baseline_zero_rmse,
        baseline_best_rmse_cm: baseline_best_rmse,
        observability_roll: obs_roll,
        observability_pitch: obs_pitch,
        observability_yaw: obs_yaw,
        spatial_correlation: sp_corr,
        injected_grid_trials: grid_trials,
        monte_carlo_trials: mc_trials,
        mc_bias_deg: mc_bias,
        mc_rmse_deg: mc_rmse,
        mc_ci95_coverage_pct: mc_cov,
        mc_mean_ci95_width_deg: mc_width,
        mc_failure_rate_pct: mc_fail,
    })
}

/// Phase 4b: Complete end-to-end 1,089-candidate 3D boresight sweep benchmark (GPU vs 24T CPU).
pub fn benchmark_3d_boresight_e2e(
    line1: &SoundingBatch,
    line2: &SoundingBatch,
    gpu: &GpuRaytracer,
) -> Result<Boresight3DBenchResult, String> {
    let lat0 = line1.lat_deg.iter().copied().find(|v| v.is_finite()).unwrap_or(42.52);
    let lon0 = line1.lon_deg.iter().copied().find(|v| v.is_finite()).unwrap_or(-68.15);
    let l1_full = project_line(line1, lat0, lon0);
    let l2_full = project_line(line2, lat0, lon0);
    let (l1, l2, x_min, x_max, y_min, y_max) = crop_to_overlap(&l1_full, &l2_full, 24.0);
    let cell_m = 4.0f32;
    let inv_cell = 1.0f32 / cell_m;
    let nx = (((x_max - x_min) / cell_m).ceil() as usize).max(1);
    let ny = (((y_max - y_min) / cell_m).ceil() as usize).max(1);

    // 11 x 11 x 9 = 1,089 candidates
    let mut cands = Vec::with_capacity(1089);
    for ir in -5..=5 {
        for ip in -5..=5 {
            for iy in -4..=4 {
                cands.push((ir as f64 * 0.2, ip as f64 * 0.2, iy as f64 * 0.5));
            }
        }
    }

    // Warm-up GPU
    let (wres, _) = run_3d_batch_gpu(&l1, &l2, &cands, x_min, y_min, inv_cell, nx, ny, gpu)?;
    let ov_cells = wres[wres.len() / 2].overlap_cells;

    // N = 5 timed complete E2E GPU trials
    let mut gpu_trials = Vec::with_capacity(5);
    for _ in 0..5 {
        let (_, ms) = run_3d_batch_gpu(&l1, &l2, &cands, x_min, y_min, inv_cell, nx, ny, gpu)?;
        gpu_trials.push(ms);
    }
    let gpu_mean = gpu_trials.iter().sum::<f64>() / (gpu_trials.len() as f64);
    let gpu_sd = (gpu_trials.iter().map(|x| (x - gpu_mean).powi(2)).sum::<f64>() / ((gpu_trials.len() - 1) as f64)).sqrt();
    let mut sorted = gpu_trials.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let gpu_med = sorted[sorted.len() / 2];

    // Full 1,089-candidate 24-thread Rayon CPU baseline
    let t_cpu = Instant::now();
    let _cpu_res: Vec<Candidate3D> = cands
        .par_iter()
        .map(|&(r, p, y)| eval_candidate_3d_cpu(&l1, &l2, r, p, y, x_min, y_min, inv_cell, nx, ny))
        .collect();
    let cpu_24t_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;

    Ok(Boresight3DBenchResult {
        n_candidates: cands.len(),
        n_soundings_total: l1.z_orig.len() + l2.z_orig.len(),
        overlap_cells: ov_cells,
        gpu_e2e_trials_ms: gpu_trials,
        gpu_e2e_mean_ms: gpu_mean,
        gpu_e2e_sd_ms: gpu_sd,
        gpu_e2e_median_ms: gpu_med,
        cpu_24t_ms,
        gpu_vs_cpu24t_speedup: cpu_24t_ms / gpu_mean,
    })
}
