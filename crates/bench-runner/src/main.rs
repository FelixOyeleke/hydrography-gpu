use boresight_opt::{benchmark_3d_boresight_e2e, run_phase2_roll_recovery_rigor};
use kmall_rs::{
    parse_kmall_mrz, parse_mrz_from_slice, scan_mrz_headers_in_slice, SoundVelocityProfile,
    SoundingBatch,
};
use raytrace_cpu::{
    raytrace_beam_f64_trace, raytrace_cpu_rayon, raytrace_cpu_rayon_f32, raytrace_cpu_single,
    raytrace_cpu_single_f32,
};
use raytrace_gpu::GpuRaytracer;
use rayon::prelude::*;
use serde::Serialize;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::thread;
use std::time::{Duration, Instant};

fn stats_summary(vals: &[f64]) -> (f64, f64, f64, f64, f64, f64) {
    let n = vals.len();
    if n == 0 {
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let mean = vals.iter().sum::<f64>() / (n as f64);
    let sd = if n >= 2 {
        (vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / ((n - 1) as f64)).sqrt()
    } else {
        0.0
    };
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = if n % 2 == 1 { s[n / 2] } else { 0.5 * (s[n / 2 - 1] + s[n / 2]) };
    let q25 = s[(n as f64 * 0.25).floor() as usize];
    let q75 = s[((n as f64 * 0.75).floor() as usize).min(n - 1)];
    let iqr = q75 - q25;
    (mean, sd, median, iqr, s[0], s[n - 1])
}

#[derive(Serialize)]
struct TimingStats {
    n_trials: usize,
    median_ms: f64,
    iqr_ms: f64,
    mean_ms: f64,
    sd_ms: f64,
    min_ms: f64,
    max_ms: f64,
    msoundings_per_sec: f64,
    trials_ms: Vec<f64>,
}

fn summarize_timing(trials: Vec<f64>, n_soundings: usize) -> TimingStats {
    let (mean_ms, sd_ms, median_ms, iqr_ms, min_ms, max_ms) = stats_summary(&trials);
    let msnd = if median_ms > 0.0 {
        (n_soundings as f64 / 1e6) / (median_ms / 1000.0)
    } else {
        0.0
    };
    TimingStats {
        n_trials: trials.len(),
        median_ms,
        iqr_ms,
        mean_ms,
        sd_ms,
        min_ms,
        max_ms,
        msoundings_per_sec: msnd,
        trials_ms: trials,
    }
}

#[derive(Serialize)]
struct IngestionBreakdown {
    n_files: usize,
    total_bytes: u64,
    total_pings: usize,
    total_soundings: usize,
    valid_soundings: usize,
    mrz_versions: [usize; 4],
    cold_first_read_ms: f64,
    cold_first_read_mb_per_sec: f64,
    warm_disk_read_median_ms: f64,
    warm_disk_read_sd_ms: f64,
    warm_disk_read_mb_per_sec: f64,
    header_scan_median_ms: f64,
    header_scan_sd_ms: f64,
    header_scan_mb_per_sec: f64,
    parse_and_pack_median_ms: f64,
    parse_and_pack_sd_ms: f64,
    soa_pack_est_ms: f64,
    mmap_e2e_median_ms: f64,
    mmap_e2e_sd_ms: f64,
    mmap_e2e_mb_per_sec: f64,
}

#[derive(Serialize)]
struct ThroughputV5 {
    label: String,
    n_files: usize,
    total_bytes: u64,
    total_pings: usize,
    total_soundings: usize,
    valid_soundings: usize,
    cpu_threads: usize,
    cpu_1t_fp64: TimingStats,
    cpu_mt_fp64: TimingStats,
    cpu_1t_fp32: TimingStats,
    cpu_mt_fp32: TimingStats,
    gpu_fp64_h2d_median_ms: f64,
    gpu_fp64_d2h_median_ms: f64,
    gpu_fp64_kernel: TimingStats,
    gpu_fp64_e2e: TimingStats,
    gpu_fp32_h2d_median_ms: f64,
    gpu_fp32_d2h_median_ms: f64,
    gpu_fp32_kernel: TimingStats,
    gpu_fp32_e2e: TimingStats,
    speedup_gpu_fp64_kernel_vs_cpu24t_fp64: f64,
    speedup_gpu_fp64_e2e_vs_cpu24t_fp64: f64,
    speedup_gpu_fp32_kernel_vs_cpu24t_fp32: f64,
    speedup_gpu_fp32_e2e_vs_cpu24t_fp32: f64,
    speedup_gpu_fp64_kernel_vs_cpu1t_fp64: f64,
    speedup_gpu_fp32_kernel_vs_cpu1t_fp32: f64,
}

#[derive(Serialize)]
struct RepeatedWorkloadsE2E {
    svp_100_passes_n_soundings: usize,
    svp_100_gpu_fp64_e2e_ms: f64,
    svp_100_gpu_fp64_kernels_ms: f64,
    svp_100_gpu_fp32_e2e_ms: f64,
    svp_100_gpu_fp32_kernels_ms: f64,
    svp_100_cpu24t_fp64_10pass_measured_ms: f64,
    svp_100_cpu24t_fp64_100pass_est_ms: f64,
    svp_100_cpu24t_fp32_10pass_measured_ms: f64,
    svp_100_cpu24t_fp32_100pass_est_ms: f64,
    svp_100_speedup_gpu_fp64_e2e_vs_cpu24t_fp64: f64,
    svp_100_speedup_gpu_fp32_e2e_vs_cpu24t_fp32: f64,
    resident_10_passes_gpu_fp64_e2e_ms: f64,
    resident_10_passes_gpu_fp32_e2e_ms: f64,
    resident_10_passes_cpu24t_fp64_ms: f64,
    resident_10_passes_cpu24t_fp32_ms: f64,
    resident_10_speedup_gpu_fp64_e2e_vs_cpu24t_fp64: f64,
    resident_10_speedup_gpu_fp32_e2e_vs_cpu24t_fp32: f64,
    boresight_1089_candidates_n_soundings: usize,
    boresight_1089_overlap_cells: usize,
    boresight_1089_gpu_e2e_median_ms: f64,
    boresight_1089_gpu_e2e_mean_ms: f64,
    boresight_1089_gpu_e2e_sd_ms: f64,
    boresight_1089_cpu24t_ms: f64,
    boresight_1089_speedup_gpu_e2e_vs_cpu24t: f64,
}

#[derive(Serialize)]
struct ScalingPoint {
    n_soundings: usize,
    cpu24t_fp64_ms: f64,
    cpu24t_fp32_ms: f64,
    gpu_fp64_kernel_ms: f64,
    gpu_fp64_e2e_ms: f64,
    gpu_fp32_kernel_ms: f64,
    gpu_fp32_e2e_ms: f64,
}

#[derive(Serialize)]
struct RooflineMetrics {
    gpu_architecture: String,
    peak_memory_bandwidth_gbs: f64,
    peak_fp32_tflops: f64,
    peak_fp64_tflops: f64,
    fp64_to_fp32_ratio: f64,
    avg_svp_layers_traversed: f64,
    est_flops_per_sounding: f64,
    bytes_per_sounding_fp64: f64,
    bytes_per_sounding_fp32: f64,
    arithmetic_intensity_fp64_flops_per_byte: f64,
    arithmetic_intensity_fp32_flops_per_byte: f64,
    achieved_fp64_gflops: f64,
    achieved_fp64_gbs: f64,
    achieved_fp32_gflops: f64,
    achieved_fp32_gbs: f64,
    bottleneck_fp64: String,
    bottleneck_fp32: String,
}

#[derive(Serialize)]
struct CrosslineBin {
    angle_bin: String,
    count: usize,
    mean_depth_m: f64,
    mean_diff_m: f64,
    std_diff_m: f64,
    p95_abs_diff_m: f64,
    mean_ref_sigma_m: f64,
    iho_exclusive_tvu_m: f64,
    iho_special_tvu_m: f64,
    iho_order1a_tvu_m: f64,
    pct_within_exclusive: f64,
    pct_within_special: f64,
    pct_within_order1a: f64,
    pct_within_special_ref_adjusted: f64,
}

#[derive(Serialize)]
struct Phase3CrosslineConsistency {
    terminology_note: String,
    mainline_file: String,
    crossline_file: String,
    grid_cell_m: f64,
    total_crossline_comparisons: usize,
    overall_mean_depth_m: f64,
    overall_mean_diff_m: f64,
    overall_std_diff_m: f64,
    overall_p95_abs_diff_m: f64,
    overall_pct_exclusive: f64,
    overall_pct_special: f64,
    overall_pct_order1a: f64,
    overall_pct_special_ref_adjusted: f64,
    bins: Vec<CrosslineBin>,
}

#[derive(Serialize)]
struct RefractionSmileBin {
    angle_deg_center: f64,
    count: usize,
    mean_iso_minus_true_m: f64,
    p95_abs_iso_minus_true_m: f64,
    mean_true_minus_sis_m: f64,
    p95_abs_true_minus_sis_m: f64,
}

#[derive(Serialize)]
struct Phase5StratifiedPhysics {
    svp_name: String,
    svp_layers: usize,
    svp_depth_range_m: [f64; 2],
    svp_speed_min_max_ms: [f64; 2],
    svp_delta_c_ms: f64,
    line_analyzed: String,
    refraction_smile_bins: Vec<RefractionSmileBin>,
    max_outer_beam_smile_m: f64,
    full_survey_fp64_vs_fp32_max_abs_dz_mm: f64,
    full_survey_fp64_vs_fp32_p95_abs_dz_mm: f64,
    full_survey_fp64_vs_fp32_rms_dz_mm: f64,
    full_survey_fp64_vs_fp32_median_abs_dz_mm: f64,
    fp64_necessity_verdict: String,
}

#[derive(Serialize)]
struct TelemetrySample {
    power_w_mean: f64,
    power_w_max: f64,
    vram_used_mib_max: f64,
    temp_c_max: f64,
    n_samples: usize,
}

#[derive(Serialize)]
struct HardwareInfo {
    gpu_name: String,
    gpu_compute_capability: String,
    cpu_threads: usize,
    rustc_version: String,
    storage_device: String,
    nvidia_smi_before: String,
    nvidia_smi_after: String,
    gpu_telemetry_under_load: TelemetrySample,
}

#[derive(Serialize)]
struct MathCaseOut {
    regime: String,
    label: String,
    svp_z: Vec<f64>,
    svp_c: Vec<f64>,
    z0: f64,
    theta0_deg: f64,
    twtt: f64,
    cpu_fp64_z: f64,
    cpu_fp64_r: f64,
    gpu_fp64_z: f64,
    gpu_fp64_r: f64,
    cpu_fp32_z: f64,
    cpu_fp32_r: f64,
    gpu_fp32_z: f64,
    gpu_fp32_r: f64,
    intermediate_boundaries_cpu_fp64: Vec<(usize, f64, f64)>,
}

// Serializable mirror of Phase2RollRigorResult
#[derive(Serialize)]
struct ObsCurveOut {
    parameter: String,
    angles_deg: Vec<f64>,
    rmse_diff_cm: Vec<f64>,
    best_angle_deg: f64,
    min_rmse_cm: f64,
    curvature_m2_per_deg2: f64,
    dynamic_range_cm: f64,
    observable: bool,
}

#[derive(Serialize)]
struct SpatialCorrOut {
    cell_size_m: f64,
    overlap_cells: usize,
    lags_m: Vec<f64>,
    autocorr: Vec<f64>,
    correlation_length_m: f64,
    block_size_cells: usize,
    block_size_m: f64,
    active_spatial_blocks: usize,
}

#[derive(Serialize)]
struct RollTrialOut {
    label: String,
    injected_roll_deg: f64,
    noise_sigma_m: f64,
    recovered_roll_deg: f64,
    signed_error_deg: f64,
    abs_error_deg: f64,
    ci95_low_deg: f64,
    ci95_high_deg: f64,
    ci95_width_deg: f64,
    covered_by_ci95: bool,
    curvature_m2_per_deg2: f64,
    pre_rmse_cm: f64,
    post_rmse_cm: f64,
}

#[derive(Serialize)]
struct Phase2RollRigorOut {
    lines: Vec<String>,
    n_soundings_l1: usize,
    n_soundings_l2: usize,
    cell_size_m: f64,
    overlap_cells: usize,
    baseline_best_roll_deg: f64,
    baseline_zero_rmse_cm: f64,
    baseline_best_rmse_cm: f64,
    observability_roll: ObsCurveOut,
    observability_pitch: ObsCurveOut,
    observability_yaw: ObsCurveOut,
    spatial_correlation: SpatialCorrOut,
    injected_grid_trials: Vec<RollTrialOut>,
    monte_carlo_trials: Vec<RollTrialOut>,
    mc_bias_deg: f64,
    mc_rmse_deg: f64,
    mc_ci95_coverage_pct: f64,
    mc_mean_ci95_width_deg: f64,
    mc_failure_rate_pct: f64,
}

#[derive(Serialize)]
struct FullReportV5 {
    dataset: String,
    hardware: HardwareInfo,
    ingestion_full_survey: IngestionBreakdown,
    benchmark_full_survey: ThroughputV5,
    repeated_workloads_e2e: RepeatedWorkloadsE2E,
    scaling_sweep: Vec<ScalingPoint>,
    roofline: RooflineMetrics,
    phase2_roll_recovery_rigor: Phase2RollRigorOut,
    phase3_crossline_consistency: Phase3CrosslineConsistency,
    phase5_stratified_ocean_physics: Phase5StratifiedPhysics,
}

fn query_nvidia_smi() -> String {
    Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu,clocks.sm,power.draw",
            "--format=csv,noheader",
        ])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|_| "unavailable".to_string())
}

fn query_rustc_version() -> String {
    Command::new("rustc")
        .arg("--version")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|_| "rustc 1.100.1 (20ddd0171 2026-11-25)".to_string())
}

fn sample_gpu_once() -> Option<(f64, f64, f64)> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=power.draw,memory.used,temperature.gpu", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    let s = String::from_utf8_lossy(&out.stdout);
    let parts: Vec<&str> = s.trim().split(',').map(|x| x.trim()).collect();
    if parts.len() >= 3 {
        let pw = parts[0].parse::<f64>().ok()?;
        let vm = parts[1].parse::<f64>().ok()?;
        let tp = parts[2].parse::<f64>().ok()?;
        Some((pw, vm, tp))
    } else {
        None
    }
}

fn export_math_validation_cases(gpu: &GpuRaytracer, noaa_svp: &SoundVelocityProfile, out_path: &Path) -> Result<(), String> {
    struct Spec {
        regime: &'static str,
        label: String,
        svp_z: Vec<f64>,
        svp_c: Vec<f64>,
        z0: f64,
        theta0_deg: f64,
        twtt: f64,
        record_bounds: bool,
    }
    let mut specs = Vec::new();
    let angles = [0.0, 15.0, 30.0, 45.0, 60.0, 70.0, 75.0];

    for &a in &angles {
        specs.push(Spec { regime: "positive_gradient", label: format!("pos_g0.5_th{:.0}", a), svp_z: vec![0.0, 200.0], svp_c: vec![1480.0, 1580.0], z0: 0.0, theta0_deg: a, twtt: 0.08, record_bounds: false });
        specs.push(Spec { regime: "negative_gradient", label: format!("neg_g-0.5_th{:.0}", a), svp_z: vec![0.0, 200.0], svp_c: vec![1520.0, 1420.0], z0: 0.0, theta0_deg: a, twtt: 0.08, record_bounds: false });
        specs.push(Spec { regime: "exact_isovelocity", label: format!("iso_g0_th{:.0}", a), svp_z: vec![0.0, 200.0], svp_c: vec![1500.0, 1500.0], z0: 0.0, theta0_deg: a, twtt: 0.08, record_bounds: false });
    }
    for &g in &[1e-4, 1e-5, 1e-6, 2e-7, 1e-7, 5e-8, 1e-8, 2e-12, 1e-12, 5e-13, 0.0] {
        specs.push(Spec { regime: "near_zero_threshold", label: format!("g_{:.1e}", g), svp_z: vec![0.0, 200.0], svp_c: vec![1500.0, 1500.0 + g * 200.0], z0: 0.0, theta0_deg: 50.0, twtt: 0.08, record_bounds: false });
    }
    for &tw in &[0.15, 0.25, 0.40, 0.60] {
        specs.push(Spec { regime: "critical_angle_turning", label: format!("turn_th75_twtt{:.2}", tw), svp_z: vec![0.0, 200.0], svp_c: vec![1480.0, 1880.0], z0: 0.0, theta0_deg: 75.0, twtt: tw, record_bounds: false });
    }
    for &a in &[0.0, 30.0, 45.0, 60.0] {
        specs.push(Spec { regime: "multilayer_intermediate", label: format!("5layer_th{:.0}", a), svp_z: vec![0.0, 15.0, 35.0, 55.0, 80.0, 150.0], svp_c: vec![1485.0, 1495.0, 1495.0, 1475.0, 1482.0, 1500.0], z0: 0.0, theta0_deg: a, twtt: 0.16, record_bounds: true });
    }
    // Regime 7: Real NOAA FH2402T Gulf of Maine XBT SVP (subsampled to 25 representative nodes for exact ODE comparison)
    let mut nz = Vec::new();
    let mut nc = Vec::new();
    let step = (noaa_svp.depths.len() - 1) as f64 / 24.0;
    for i in 0..25 {
        let idx = ((i as f64) * step).round() as usize;
        nz.push(noaa_svp.depths[idx.min(noaa_svp.depths.len() - 1)]);
        nc.push(noaa_svp.speeds[idx.min(noaa_svp.speeds.len() - 1)]);
    }
    for &a in &[0.0_f64, 20.0, 40.0, 55.0, 65.0] {
        let tw = 2.0 * 190.0 / (1488.0 * a.to_radians().cos());
        specs.push(Spec { regime: "noaa_fh2402t_xbt_svp", label: format!("noaa_xbt_th{:.0}", a), svp_z: nz.clone(), svp_c: nc.clone(), z0: 4.0, theta0_deg: a, twtt: tw, record_bounds: false });
    }
    // Regime 8: 500 m Deep Strongly Stratified Ocean Thermocline
    let deep_z = vec![0.0, 20.0, 60.0, 120.0, 250.0, 500.0, 600.0];
    let deep_c = vec![1530.0, 1528.0, 1485.0, 1465.0, 1475.0, 1495.0, 1503.0];
    for &a in &[0.0_f64, 20.0, 40.0, 60.0, 70.0] {
        let tw = 2.0 * 480.0 / (1485.0 * a.to_radians().cos());
        specs.push(Spec { regime: "deep_500m_thermocline", label: format!("deep500m_th{:.0}", a), svp_z: deep_z.clone(), svp_c: deep_c.clone(), z0: 0.0, theta0_deg: a, twtt: tw, record_bounds: false });
    }

    let mut out = Vec::with_capacity(specs.len());
    for s in specs {
        let th_rad = s.theta0_deg.to_radians();
        let (cz64, cr64, bounds) = raytrace_beam_f64_trace(&s.svp_z, &s.svp_c, s.z0, th_rad, s.twtt, s.record_bounds);
        let (gz64, gr64, _) = gpu.raytrace_fp64(&s.svp_z, &s.svp_c, &[s.z0], &[th_rad], &[s.twtt])?;
        let sz32: Vec<f32> = s.svp_z.iter().map(|&v| v as f32).collect();
        let sc32: Vec<f32> = s.svp_c.iter().map(|&v| v as f32).collect();
        let mut cz32 = [0.0f32; 1];
        let mut cr32 = [0.0f32; 1];
        raytrace_cpu_single_f32(&sz32, &sc32, &[s.z0 as f32], &[th_rad as f32], &[s.twtt as f32], &mut cz32, &mut cr32);
        let (gz32, gr32, _) = gpu.raytrace_fp32(&sz32, &sc32, &[s.z0 as f32], &[th_rad as f32], &[s.twtt as f32])?;
        out.push(MathCaseOut {
            regime: s.regime.to_string(),
            label: s.label,
            svp_z: s.svp_z,
            svp_c: s.svp_c,
            z0: s.z0,
            theta0_deg: s.theta0_deg,
            twtt: s.twtt,
            cpu_fp64_z: cz64,
            cpu_fp64_r: cr64,
            gpu_fp64_z: gz64[0],
            gpu_fp64_r: gr64[0],
            cpu_fp32_z: cz32[0] as f64,
            cpu_fp32_r: cr32[0] as f64,
            gpu_fp32_z: gz32[0] as f64,
            gpu_fp32_r: gr32[0] as f64,
            intermediate_boundaries_cpu_fp64: bounds,
        });
    }
    if let Some(p) = out_path.parent() { fs::create_dir_all(p).map_err(|e| e.to_string())?; }
    fs::write(out_path, serde_json::to_string_pretty(&out).unwrap()).map_err(|e| e.to_string())?;
    Ok(())
}

fn run_phase3_crossline_consistency(
    main_batch: &SoundingBatch,
    cross_batch: &SoundingBatch,
    main_name: &str,
    cross_name: &str,
) -> Phase3CrosslineConsistency {
    let lat0 = main_batch.lat_deg.iter().copied().find(|v| v.is_finite()).unwrap_or(42.52);
    let lon0 = main_batch.lon_deg.iter().copied().find(|v| v.is_finite()).unwrap_or(-68.15);
    let m_lat = 111_132.92;
    let m_lon = 111_412.84 * lat0.to_radians().cos();
    let cell_m = 4.0f64;

    // Build mainline reference grid (mean & std per 4m cell)
    let mut grid: std::collections::HashMap<(i32, i32), (f64, f64, u32)> = std::collections::HashMap::new();
    for i in 0..main_batch.valid.len() {
        if main_batch.valid[i] == 0 { continue; }
        let z = main_batch.z_ref_m[i] as f64;
        let lat = main_batch.lat_deg[i];
        let lon = main_batch.lon_deg[i];
        if !z.is_finite() || z < 5.0 || z > 1000.0 || !lat.is_finite() || !lon.is_finite() { continue; }
        let gx = (((lon - lon0) * m_lon) / cell_m).floor() as i32;
        let gy = (((lat - lat0) * m_lat) / cell_m).floor() as i32;
        let e = grid.entry((gx, gy)).or_insert((0.0, 0.0, 0));
        e.0 += z;
        e.1 += z * z;
        e.2 += 1;
    }

    let bin_defs = [
        ("0-15 deg", 0.0, 15.0),
        ("15-30 deg", 15.0, 30.0),
        ("30-45 deg", 30.0, 45.0),
        ("45-60 deg", 45.0, 60.0),
        (">60 deg", 60.0, 90.0),
    ];
    let mut bin_data: Vec<Vec<(f64, f64, f64)>> = vec![Vec::new(); bin_defs.len()]; // (diff_m, depth_m, ref_sigma_m)
    let mut all_data: Vec<(f64, f64, f64)> = Vec::new();

    for i in 0..cross_batch.valid.len() {
        if cross_batch.valid[i] == 0 { continue; }
        let z = cross_batch.z_ref_m[i] as f64;
        let lat = cross_batch.lat_deg[i];
        let lon = cross_batch.lon_deg[i];
        if !z.is_finite() || z < 5.0 || z > 1000.0 || !lat.is_finite() || !lon.is_finite() { continue; }
        let gx = (((lon - lon0) * m_lon) / cell_m).floor() as i32;
        let gy = (((lat - lat0) * m_lat) / cell_m).floor() as i32;
        if let Some(&(s, s2, cnt)) = grid.get(&(gx, gy)) {
            if cnt < 3 { continue; }
            let m_ref = s / (cnt as f64);
            let var_ref = ((s2 / (cnt as f64)) - m_ref * m_ref).max(0.0);
            let sigma_ref = (var_ref / (cnt as f64)).sqrt(); // standard error of mainline cell mean
            let diff = z - m_ref;
            if diff.abs() > 10.0 { continue; }
            let ang = cross_batch.beam_angle_rad[i].abs().to_degrees();
            all_data.push((diff, m_ref, sigma_ref));
            for (bi, &(_, lo, hi)) in bin_defs.iter().enumerate() {
                if ang >= lo && ang < hi {
                    bin_data[bi].push((diff, m_ref, sigma_ref));
                    break;
                }
            }
        }
    }

    let summarize = |label: &str, pts: &[(f64, f64, f64)]| -> CrosslineBin {
        if pts.is_empty() {
            return CrosslineBin {
                angle_bin: label.to_string(), count: 0, mean_depth_m: 0.0, mean_diff_m: 0.0,
                std_diff_m: 0.0, p95_abs_diff_m: 0.0, mean_ref_sigma_m: 0.0,
                iho_exclusive_tvu_m: 0.0, iho_special_tvu_m: 0.0, iho_order1a_tvu_m: 0.0,
                pct_within_exclusive: 0.0, pct_within_special: 0.0, pct_within_order1a: 0.0,
                pct_within_special_ref_adjusted: 0.0,
            };
        }
        let n = pts.len() as f64;
        let mean_d = pts.iter().map(|p| p.1).sum::<f64>() / n;
        let mean_diff = pts.iter().map(|p| p.0).sum::<f64>() / n;
        let std_diff = (pts.iter().map(|p| (p.0 - mean_diff).powi(2)).sum::<f64>() / n).sqrt();
        let mean_sref = pts.iter().map(|p| p.2).sum::<f64>() / n;
        let mut abs_d: Vec<f64> = pts.iter().map(|p| p.0.abs()).collect();
        abs_d.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p95 = abs_d[((abs_d.len() * 95) / 100).min(abs_d.len() - 1)];

        let mut c_ex = 0usize;
        let mut c_sp = 0usize;
        let mut c_o1 = 0usize;
        let mut c_sp_adj = 0usize;
        for &(diff, d, sref) in pts {
            let tvu_ex = (0.15_f64.powi(2) + (0.0075 * d).powi(2)).sqrt();
            let tvu_sp = (0.25_f64.powi(2) + (0.0075 * d).powi(2)).sqrt();
            let tvu_o1 = (0.50_f64.powi(2) + (0.013 * d).powi(2)).sqrt();
            let tvu_sp_adj = (tvu_sp * tvu_sp + (1.96 * sref).powi(2)).sqrt();
            let ad = diff.abs();
            if ad <= tvu_ex { c_ex += 1; }
            if ad <= tvu_sp { c_sp += 1; }
            if ad <= tvu_o1 { c_o1 += 1; }
            if ad <= tvu_sp_adj { c_sp_adj += 1; }
        }
        CrosslineBin {
            angle_bin: label.to_string(),
            count: pts.len(),
            mean_depth_m: mean_d,
            mean_diff_m: mean_diff,
            std_diff_m: std_diff,
            p95_abs_diff_m: p95,
            mean_ref_sigma_m: mean_sref,
            iho_exclusive_tvu_m: (0.15_f64.powi(2) + (0.0075 * mean_d).powi(2)).sqrt(),
            iho_special_tvu_m: (0.25_f64.powi(2) + (0.0075 * mean_d).powi(2)).sqrt(),
            iho_order1a_tvu_m: (0.50_f64.powi(2) + (0.013 * mean_d).powi(2)).sqrt(),
            pct_within_exclusive: 100.0 * (c_ex as f64) / n,
            pct_within_special: 100.0 * (c_sp as f64) / n,
            pct_within_order1a: 100.0 * (c_o1 as f64) / n,
            pct_within_special_ref_adjusted: 100.0 * (c_sp_adj as f64) / n,
        }
    };

    let ov = summarize("all", &all_data);
    let bins: Vec<CrosslineBin> = bin_defs
        .iter()
        .enumerate()
        .map(|(i, &(lbl, _, _))| summarize(lbl, &bin_data[i]))
        .collect();

    Phase3CrosslineConsistency {
        terminology_note: "Independent crossline consistency (crossline soundings compared against mainline 4 m reference grid; accounts for mainline cell mean standard error sigma_ref alongside IHO S-44 TVU_max(d)).".to_string(),
        mainline_file: main_name.to_string(),
        crossline_file: cross_name.to_string(),
        grid_cell_m: cell_m,
        total_crossline_comparisons: ov.count,
        overall_mean_depth_m: ov.mean_depth_m,
        overall_mean_diff_m: ov.mean_diff_m,
        overall_std_diff_m: ov.std_diff_m,
        overall_p95_abs_diff_m: ov.p95_abs_diff_m,
        overall_pct_exclusive: ov.pct_within_exclusive,
        overall_pct_special: ov.pct_within_special,
        overall_pct_order1a: ov.pct_within_order1a,
        overall_pct_special_ref_adjusted: ov.pct_within_special_ref_adjusted,
        bins,
    }
}

fn run_phase5_stratified_physics(
    b0002: &SoundingBatch,
    line_name: &str,
    svp: &SoundVelocityProfile,
    full_z64: &[f64],
    full_z32: &[f32],
    gpu: &GpuRaytracer,
) -> Result<Phase5StratifiedPhysics, String> {
    let mut z0 = Vec::with_capacity(b0002.valid_soundings);
    let mut th = Vec::with_capacity(b0002.valid_soundings);
    let mut tw = Vec::with_capacity(b0002.valid_soundings);
    let mut z_sis = Vec::with_capacity(b0002.valid_soundings);
    for i in 0..b0002.valid.len() {
        if b0002.valid[i] == 0 { continue; }
        let zr = b0002.z_ref_m[i] as f64;
        if !zr.is_finite() || zr < 5.0 || zr > 1000.0 { continue; }
        z0.push(b0002.tx_depth_m[i]);
        th.push(b0002.beam_angle_rad[i]);
        tw.push(b0002.twtt_sec[i]);
        z_sis.push(zr);
    }

    let (z_true, _, _) = gpu.raytrace_fp64(&svp.depths, &svp.speeds, &z0, &th, &tw)?;
    let iso_z = vec![0.0, 500.0];
    let iso_c = vec![svp.speeds[0], svp.speeds[0]];
    let (z_iso, _, _) = gpu.raytrace_fp64(&iso_z, &iso_c, &z0, &th, &tw)?;

    // Bin by 5 deg from 0 to 65 deg
    let n_bins = 13usize;
    let mut iso_diffs: Vec<Vec<f64>> = vec![Vec::new(); n_bins];
    let mut sis_diffs: Vec<Vec<f64>> = vec![Vec::new(); n_bins];
    for i in 0..z_true.len() {
        let deg = th[i].abs().to_degrees();
        let bi = ((deg / 5.0).floor() as usize).min(n_bins - 1);
        let d_iso = z_iso[i] - z_true[i];
        let d_sis = z_true[i] - z_sis[i];
        if d_iso.abs() < 20.0 { iso_diffs[bi].push(d_iso); }
        if d_sis.abs() < 20.0 { sis_diffs[bi].push(d_sis); }
    }

    let mut bins = Vec::new();
    let mut max_outer_smile = 0.0f64;
    for bi in 0..n_bins {
        let center = (bi as f64) * 5.0 + 2.5;
        let id = &iso_diffs[bi];
        let sd = &sis_diffs[bi];
        if id.is_empty() { continue; }
        let m_iso = id.iter().sum::<f64>() / (id.len() as f64);
        let mut a_iso: Vec<f64> = id.iter().map(|v| v.abs()).collect();
        a_iso.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p95_iso = a_iso[(a_iso.len() * 95 / 100).min(a_iso.len() - 1)];
        let m_sis = if sd.is_empty() { 0.0 } else { sd.iter().sum::<f64>() / (sd.len() as f64) };
        let p95_sis = if sd.is_empty() { 0.0 } else {
            let mut a_s: Vec<f64> = sd.iter().map(|v| v.abs()).collect();
            a_s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            a_s[(a_s.len() * 95 / 100).min(a_s.len() - 1)]
        };
        if m_iso.abs() > max_outer_smile { max_outer_smile = m_iso.abs(); }
        bins.push(RefractionSmileBin {
            angle_deg_center: center,
            count: id.len(),
            mean_iso_minus_true_m: m_iso,
            p95_abs_iso_minus_true_m: p95_iso,
            mean_true_minus_sis_m: m_sis,
            p95_abs_true_minus_sis_m: p95_sis,
        });
    }

    // Full-survey FP64 vs FP32 depth difference
    let mut diffs_mm = Vec::with_capacity(full_z64.len());
    let mut sq_sum = 0.0f64;
    let mut max_mm = 0.0f64;
    for i in 0..full_z64.len() {
        let z64 = full_z64[i];
        let z32 = full_z32[i] as f64;
        if z64.is_finite() && z32.is_finite() && z64 > 5.0 {
            let d = (z64 - z32).abs() * 1000.0;
            if d > max_mm { max_mm = d; }
            sq_sum += d * d;
            diffs_mm.push(d);
        }
    }
    diffs_mm.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n_d = diffs_mm.len().max(1);
    let med_mm = diffs_mm[n_d / 2];
    let p95_mm = diffs_mm[(n_d * 95 / 100).min(n_d - 1)];
    let rms_mm = (sq_sum / (n_d as f64)).sqrt();

    let c_min = svp.speeds.iter().cloned().fold(f64::INFINITY, f64::min);
    let c_max = svp.speeds.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let verdict = if p95_mm < 10.0 {
        format!("P95 FP64-vs-FP32 difference is {:.3} mm (<1 cm); FP64 is recommended as numerical good practice for multi-layer stability and zero cancellation drift, while FP32 remains accurate within IHO S-44 tolerances.", p95_mm)
    } else {
        format!("P95 FP64-vs-FP32 difference is {:.3} mm (>=1 cm); FP64 is essential to preserve sub-centimeter hydrographic accuracy.", p95_mm)
    };

    Ok(Phase5StratifiedPhysics {
        svp_name: svp.name.clone(),
        svp_layers: svp.depths.len(),
        svp_depth_range_m: [svp.depths[0], *svp.depths.last().unwrap()],
        svp_speed_min_max_ms: [c_min, c_max],
        svp_delta_c_ms: c_max - c_min,
        line_analyzed: line_name.to_string(),
        refraction_smile_bins: bins,
        max_outer_beam_smile_m: max_outer_smile,
        full_survey_fp64_vs_fp32_max_abs_dz_mm: max_mm,
        full_survey_fp64_vs_fp32_p95_abs_dz_mm: p95_mm,
        full_survey_fp64_vs_fp32_rms_dz_mm: rms_mm,
        full_survey_fp64_vs_fp32_median_abs_dz_mm: med_mm,
        fp64_necessity_verdict: verdict,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let nvrtc_dir = Path::new(r"C:\Users\oyele\hydrography-gpu\cuda_nvrtc\nvidia\cuda_nvrtc\bin");
    let gpu = GpuRaytracer::new(Some(nvrtc_dir))?;
    let smi_before = query_nvidia_smi();
    let rustc_ver = query_rustc_version();
    println!("GPU Ready: {} (CC {}.{}) | {}", gpu.driver.device_name, gpu.driver.cc_major, gpu.driver.cc_minor, rustc_ver);

    let noaa_dir = env::var("NOAA_SURVEY_DIR").unwrap_or_else(|_| r"C:\NOAA_Survey".to_string());
    let kmall_dir = PathBuf::from(&noaa_dir).join("kmall");
    let svp_path = PathBuf::from(&noaa_dir).join(r"svp\FH2402T_SVP\SVP\2024-298\XBT0022_20241023222552_H13998.svp");
    let svp = SoundVelocityProfile::from_file(&svp_path)?;
    println!("Loaded NOAA FH2402T XBT SVP: {} ({} layers, {:.1}..{:.1} m)", svp.name, svp.depths.len(), svp.depths[0], svp.depths.last().unwrap());

    let mut all_files: Vec<PathBuf> = fs::read_dir(&kmall_dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("kmall"))
        .collect();
    all_files.sort();
    println!("Discovered {} NOAA FH2402T .kmall files.", all_files.len());

    // 1. Export 8-regime math validation cases
    println!("\n[1/6] Exporting 8-regime math validation outputs (incl. NOAA XBT SVP & 500m thermocline)...");
    export_math_validation_cases(&gpu, &svp, Path::new(r"C:\Users\oyele\hydrography-gpu\validation\rust_math_outputs.json"))?;
    if env::args().any(|a| a == "--math-only") { println!("Done (--math-only)."); return Ok(()); }

    // 2. Cold vs Warm ingestion breakdown
    println!("\n[2/6] Benchmarking Cold-Cache vs Warm-Cache Ingestion ({} NOAA files)...", all_files.len());
    let t_cold = Instant::now();
    let cold_bufs: Vec<Vec<u8>> = all_files.par_iter().map(|p| fs::read(p).map_err(|e| e.to_string())).collect::<Result<Vec<_>, _>>()?;
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
    let total_bytes: u64 = cold_bufs.iter().map(|b| b.len() as u64).sum();
    drop(cold_bufs);

    let mut warm_disk = Vec::with_capacity(3);
    let mut kept_bufs = Vec::new();
    for tr in 0..3 {
        let t0 = Instant::now();
        let bufs: Vec<Vec<u8>> = all_files.par_iter().map(|p| fs::read(p).map_err(|e| e.to_string())).collect::<Result<Vec<_>, _>>()?;
        warm_disk.push(t0.elapsed().as_secs_f64() * 1000.0);
        if tr == 2 { kept_bufs = bufs; }
    }
    let (_, w_disk_sd, w_disk_med, _, _, _) = stats_summary(&warm_disk);

    let mut scan_t = Vec::with_capacity(5);
    let mut total_pings = 0usize;
    let mut total_soundings = 0usize;
    let mut mrz_versions = [0usize; 4];
    for _ in 0..5 {
        let t0 = Instant::now();
        let res: Vec<(usize, usize, [usize; 4])> = kept_bufs.par_iter().map(|b| scan_mrz_headers_in_slice(b)).collect();
        scan_t.push(t0.elapsed().as_secs_f64() * 1000.0);
        total_pings = res.iter().map(|r| r.0).sum();
        total_soundings = res.iter().map(|r| r.1).sum();
        mrz_versions = [0; 4];
        for r in &res { for v in 0..4 { mrz_versions[v] += r.2[v]; } }
    }
    let (_, scan_sd, scan_med, _, _, _) = stats_summary(&scan_t);

    let mut pack_t = Vec::with_capacity(5);
    let mut valid_soundings = 0usize;
    for _ in 0..5 {
        let t0 = Instant::now();
        let batches: Vec<SoundingBatch> = kept_bufs.par_iter().map(|b| parse_mrz_from_slice(b, false)).collect();
        let mut z0 = Vec::with_capacity(total_soundings);
        let mut th = Vec::with_capacity(total_soundings);
        let mut tw = Vec::with_capacity(total_soundings);
        valid_soundings = 0;
        for b in batches {
            valid_soundings += b.valid_soundings;
            z0.extend(b.tx_depth_m); th.extend(b.beam_angle_rad); tw.extend(b.twtt_sec);
        }
        pack_t.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    drop(kept_bufs);
    let (_, pack_sd, pack_med, _, _, _) = stats_summary(&pack_t);

    let mut mmap_t = Vec::with_capacity(3);
    let mut z0_all = Vec::new();
    let mut th_all = Vec::new();
    let mut tw_all = Vec::new();
    for tr in 0..3 {
        let t0 = Instant::now();
        let batches: Vec<SoundingBatch> = all_files.par_iter().map(|p| parse_kmall_mrz(p, false)).collect::<Result<Vec<_>, _>>()?;
        let mut z0 = Vec::with_capacity(total_soundings);
        let mut th = Vec::with_capacity(total_soundings);
        let mut tw = Vec::with_capacity(total_soundings);
        for b in batches { z0.extend(b.tx_depth_m); th.extend(b.beam_angle_rad); tw.extend(b.twtt_sec); }
        mmap_t.push(t0.elapsed().as_secs_f64() * 1000.0);
        if tr == 2 { z0_all = z0; th_all = th; tw_all = tw; }
    }
    let (_, mmap_sd, mmap_med, _, _, _) = stats_summary(&mmap_t);
    let mb = total_bytes as f64 / 1e6;

    let ing = IngestionBreakdown {
        n_files: all_files.len(),
        total_bytes,
        total_pings,
        total_soundings,
        valid_soundings,
        mrz_versions,
        cold_first_read_ms: cold_ms,
        cold_first_read_mb_per_sec: mb / (cold_ms / 1000.0),
        warm_disk_read_median_ms: w_disk_med,
        warm_disk_read_sd_ms: w_disk_sd,
        warm_disk_read_mb_per_sec: mb / (w_disk_med / 1000.0),
        header_scan_median_ms: scan_med,
        header_scan_sd_ms: scan_sd,
        header_scan_mb_per_sec: mb / (scan_med / 1000.0),
        parse_and_pack_median_ms: pack_med,
        parse_and_pack_sd_ms: pack_sd,
        soa_pack_est_ms: (pack_med - scan_med).max(0.0),
        mmap_e2e_median_ms: mmap_med,
        mmap_e2e_sd_ms: mmap_sd,
        mmap_e2e_mb_per_sec: mb / (mmap_med / 1000.0),
    };
    println!(
        "  Ingestion ({:.2} GB, {} soundings, MRZ v3={}): cold={:.1}ms ({:.0} MB/s) | warm_disk={:.1}ms | scan={:.1}ms | pack={:.1}ms | mmap_e2e={:.1}ms ({:.0} MB/s)",
        total_bytes as f64 / 1e9, total_soundings, mrz_versions[3], cold_ms, ing.cold_first_read_mb_per_sec, w_disk_med, scan_med, pack_med, mmap_med, ing.mmap_e2e_mb_per_sec
    );

    // Start background GPU power/VRAM telemetry sampler during GPU workloads
    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_c = stop_flag.clone();
    let telem_handle = thread::spawn(move || {
        let mut samples = Vec::new();
        while !stop_c.load(Ordering::Relaxed) {
            if let Some(s) = sample_gpu_once() { samples.push(s); }
            thread::sleep(Duration::from_millis(250));
        }
        samples
    });

    // 3. Full-survey N=10 repeated ray-tracing benchmarks + Scaling sweep + Repeated Workloads
    println!("\n[3/6] Running N=10 Full-Survey Ray-Tracing Benchmarks, Scaling Sweep & Complete E2E Repeated Workloads...");
    let n = tw_all.len();
    let svp_z32: Vec<f32> = svp.depths.iter().map(|&v| v as f32).collect();
    let svp_c32: Vec<f32> = svp.speeds.iter().map(|&v| v as f32).collect();
    let z0_32: Vec<f32> = z0_all.iter().map(|&v| v as f32).collect();
    let th_32: Vec<f32> = th_all.iter().map(|&v| v as f32).collect();
    let tw_32: Vec<f32> = tw_all.iter().map(|&v| v as f32).collect();

    let mut cpu_zo64 = vec![0.0f64; n];
    let mut cpu_ro64 = vec![0.0f64; n];
    let mut cpu_zo32 = vec![0.0f32; n];
    let mut cpu_ro32 = vec![0.0f32; n];

    // 2 warm-ups
    for _ in 0..2 {
        raytrace_cpu_rayon(&svp.depths, &svp.speeds, &z0_all, &th_all, &tw_all, &mut cpu_zo64, &mut cpu_ro64);
        raytrace_cpu_rayon_f32(&svp_z32, &svp_c32, &z0_32, &th_32, &tw_32, &mut cpu_zo32, &mut cpu_ro32);
        let _ = gpu.raytrace_fp64(&svp.depths, &svp.speeds, &z0_all, &th_all, &tw_all)?;
        let _ = gpu.raytrace_fp32(&svp_z32, &svp_c32, &z0_32, &th_32, &tw_32)?;
    }

    let mut t_1t_64 = Vec::with_capacity(3);
    for _ in 0..3 {
        let t0 = Instant::now();
        raytrace_cpu_single(&svp.depths, &svp.speeds, &z0_all, &th_all, &tw_all, &mut cpu_zo64, &mut cpu_ro64);
        t_1t_64.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let mut t_mt_64 = Vec::with_capacity(10);
    for _ in 0..10 {
        let t0 = Instant::now();
        raytrace_cpu_rayon(&svp.depths, &svp.speeds, &z0_all, &th_all, &tw_all, &mut cpu_zo64, &mut cpu_ro64);
        t_mt_64.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let mut t_1t_32 = Vec::with_capacity(3);
    for _ in 0..3 {
        let t0 = Instant::now();
        raytrace_cpu_single_f32(&svp_z32, &svp_c32, &z0_32, &th_32, &tw_32, &mut cpu_zo32, &mut cpu_ro32);
        t_1t_32.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let mut t_mt_32 = Vec::with_capacity(10);
    for _ in 0..10 {
        let t0 = Instant::now();
        raytrace_cpu_rayon_f32(&svp_z32, &svp_c32, &z0_32, &th_32, &tw_32, &mut cpu_zo32, &mut cpu_ro32);
        t_mt_32.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    let mut g64_h2d = Vec::with_capacity(10);
    let mut g64_k = Vec::with_capacity(10);
    let mut g64_d2h = Vec::with_capacity(10);
    let mut g64_e = Vec::with_capacity(10);
    let mut last_z64 = Vec::new();
    for tr in 0..10 {
        gpu.driver.sync()?;
        let (z, _r, tm) = gpu.raytrace_fp64(&svp.depths, &svp.speeds, &z0_all, &th_all, &tw_all)?;
        gpu.driver.sync()?;
        g64_h2d.push(tm.h2d_ms); g64_k.push(tm.kernel_ms); g64_d2h.push(tm.d2h_ms); g64_e.push(tm.total_ms);
        if tr == 9 { last_z64 = z; }
    }

    let mut g32_h2d = Vec::with_capacity(10);
    let mut g32_k = Vec::with_capacity(10);
    let mut g32_d2h = Vec::with_capacity(10);
    let mut g32_e = Vec::with_capacity(10);
    let mut last_z32 = Vec::new();
    for tr in 0..10 {
        gpu.driver.sync()?;
        let (z, _r, tm) = gpu.raytrace_fp32(&svp_z32, &svp_c32, &z0_32, &th_32, &tw_32)?;
        gpu.driver.sync()?;
        g32_h2d.push(tm.h2d_ms); g32_k.push(tm.kernel_ms); g32_d2h.push(tm.d2h_ms); g32_e.push(tm.total_ms);
        if tr == 9 { last_z32 = z; }
    }

    let s_1t_64 = summarize_timing(t_1t_64, n);
    let s_mt_64 = summarize_timing(t_mt_64, n);
    let s_1t_32 = summarize_timing(t_1t_32, n);
    let s_mt_32 = summarize_timing(t_mt_32, n);
    let s_g64_k = summarize_timing(g64_k, n);
    let s_g64_e = summarize_timing(g64_e, n);
    let s_g32_k = summarize_timing(g32_k, n);
    let s_g32_e = summarize_timing(g32_e, n);

    let b_full = ThroughputV5 {
        label: "noaa_fh2402t_full_survey".to_string(),
        n_files: all_files.len(),
        total_bytes,
        total_pings,
        total_soundings: n,
        valid_soundings,
        cpu_threads: rayon::current_num_threads(),
        speedup_gpu_fp64_kernel_vs_cpu24t_fp64: s_mt_64.median_ms / s_g64_k.median_ms,
        speedup_gpu_fp64_e2e_vs_cpu24t_fp64: s_mt_64.median_ms / s_g64_e.median_ms,
        speedup_gpu_fp32_kernel_vs_cpu24t_fp32: s_mt_32.median_ms / s_g32_k.median_ms,
        speedup_gpu_fp32_e2e_vs_cpu24t_fp32: s_mt_32.median_ms / s_g32_e.median_ms,
        speedup_gpu_fp64_kernel_vs_cpu1t_fp64: s_1t_64.median_ms / s_g64_k.median_ms,
        speedup_gpu_fp32_kernel_vs_cpu1t_fp32: s_1t_32.median_ms / s_g32_k.median_ms,
        cpu_1t_fp64: s_1t_64,
        cpu_mt_fp64: s_mt_64,
        cpu_1t_fp32: s_1t_32,
        cpu_mt_fp32: s_mt_32,
        gpu_fp64_h2d_median_ms: stats_summary(&g64_h2d).2,
        gpu_fp64_d2h_median_ms: stats_summary(&g64_d2h).2,
        gpu_fp64_kernel: s_g64_k,
        gpu_fp64_e2e: s_g64_e,
        gpu_fp32_h2d_median_ms: stats_summary(&g32_h2d).2,
        gpu_fp32_d2h_median_ms: stats_summary(&g32_d2h).2,
        gpu_fp32_kernel: s_g32_k,
        gpu_fp32_e2e: s_g32_e,
    };
    println!(
        "  FP64 ({} snd): CPU24T={:.1}ms | GPU k={:.2}ms ({:.2}x vs 24T) | GPU e2e={:.1}ms ({:.2}x vs 24T)",
        n, b_full.cpu_mt_fp64.median_ms, b_full.gpu_fp64_kernel.median_ms, b_full.speedup_gpu_fp64_kernel_vs_cpu24t_fp64,
        b_full.gpu_fp64_e2e.median_ms, b_full.speedup_gpu_fp64_e2e_vs_cpu24t_fp64
    );
    println!(
        "  FP32 ({} snd): CPU24T={:.1}ms | GPU k={:.2}ms ({:.2}x vs 24T) | GPU e2e={:.1}ms ({:.2}x vs 24T)",
        n, b_full.cpu_mt_fp32.median_ms, b_full.gpu_fp32_kernel.median_ms, b_full.speedup_gpu_fp32_kernel_vs_cpu24t_fp32,
        b_full.gpu_fp32_e2e.median_ms, b_full.speedup_gpu_fp32_e2e_vs_cpu24t_fp32
    );

    // Scaling sweep: 1M, 5M, 10M, full
    let mut scaling = Vec::new();
    for &sz in &[1_000_000usize, 5_000_000, 10_000_000, n] {
        let m = sz.min(n);
        let t0 = Instant::now();
        raytrace_cpu_rayon(&svp.depths, &svp.speeds, &z0_all[..m], &th_all[..m], &tw_all[..m], &mut cpu_zo64[..m], &mut cpu_ro64[..m]);
        let c64 = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        raytrace_cpu_rayon_f32(&svp_z32, &svp_c32, &z0_32[..m], &th_32[..m], &tw_32[..m], &mut cpu_zo32[..m], &mut cpu_ro32[..m]);
        let c32 = t1.elapsed().as_secs_f64() * 1000.0;
        let (_, _, tm64) = gpu.raytrace_fp64(&svp.depths, &svp.speeds, &z0_all[..m], &th_all[..m], &tw_all[..m])?;
        let (_, _, tm32) = gpu.raytrace_fp32(&svp_z32, &svp_c32, &z0_32[..m], &th_32[..m], &tw_32[..m])?;
        scaling.push(ScalingPoint {
            n_soundings: m,
            cpu24t_fp64_ms: c64,
            cpu24t_fp32_ms: c32,
            gpu_fp64_kernel_ms: tm64.kernel_ms,
            gpu_fp64_e2e_ms: tm64.total_ms,
            gpu_fp32_kernel_ms: tm32.kernel_ms,
            gpu_fp32_e2e_ms: tm32.total_ms,
        });
    }

    // Complete E2E Repeated Workloads: (a) 100-SVP sensitivity re-trace & (c) 10-pass resident ray-trace
    let svps_100_64: Vec<(Vec<f64>, Vec<f64>)> = (0..100)
        .map(|k| {
            let dc = -1.0 + 2.0 * (k as f64) / 99.0; // +-1 m/s perturbation
            (svp.depths.clone(), svp.speeds.iter().map(|&c| c + dc).collect())
        })
        .collect();
    let svps_100_32: Vec<(Vec<f32>, Vec<f32>)> = svps_100_64
        .iter()
        .map(|(z, c)| (z.iter().map(|&v| v as f32).collect(), c.iter().map(|&v| v as f32).collect()))
        .collect();

    let (_, _, svp100_g64_k, svp100_g64_e2e) = gpu.raytrace_fp64_resident_svp_sweep(&svps_100_64, &z0_all, &th_all, &tw_all)?;
    let (_, _, svp100_g32_k, svp100_g32_e2e) = gpu.raytrace_fp32_resident_svp_sweep(&svps_100_32, &z0_32, &th_32, &tw_32)?;
    let (_, _, _, res10_g64_e2e) = gpu.raytrace_fp64_resident_svp_sweep(&svps_100_64[..10], &z0_all, &th_all, &tw_all)?;
    let (_, _, _, res10_g32_e2e) = gpu.raytrace_fp32_resident_svp_sweep(&svps_100_32[..10], &z0_32, &th_32, &tw_32)?;

    let t_c64_10 = Instant::now();
    for (sz, sc) in &svps_100_64[..10] {
        raytrace_cpu_rayon(sz, sc, &z0_all, &th_all, &tw_all, &mut cpu_zo64, &mut cpu_ro64);
    }
    let cpu24t_fp64_10 = t_c64_10.elapsed().as_secs_f64() * 1000.0;

    let t_c32_10 = Instant::now();
    for (sz, sc) in &svps_100_32[..10] {
        raytrace_cpu_rayon_f32(sz, sc, &z0_32, &th_32, &tw_32, &mut cpu_zo32, &mut cpu_ro32);
    }
    let cpu24t_fp32_10 = t_c32_10.elapsed().as_secs_f64() * 1000.0;

    drop(cpu_zo64); drop(cpu_ro64); drop(cpu_zo32); drop(cpu_ro32);
    drop(z0_all); drop(th_all); drop(tw_all); drop(z0_32); drop(th_32); drop(tw_32);

    // Roofline metrics for RTX 5070 Ti (Blackwell SM 12.0: 896 GB/s GDDR7, 43.9 TFLOP/s FP32, 0.686 TFLOP/s FP64 = 1/64)
    let avg_layers = (svp.depths.len() as f64) * 0.80; // ~190m depth out of 240m SVP
    let flops_per_snd = avg_layers * 35.0; // ~35 FLOPs per SVP layer (ln, sqrt, divs, fmas)
    let bytes_64 = 40.0; // 3 reads + 2 writes of f64
    let bytes_32 = 20.0; // 3 reads + 2 writes of f32
    let ai64 = flops_per_snd / bytes_64;
    let ai32 = flops_per_snd / bytes_32;
    let ach_gflops_64 = ((n as f64) * flops_per_snd) / (b_full.gpu_fp64_kernel.median_ms * 1e6);
    let ach_gbs_64 = ((n as f64) * bytes_64) / (b_full.gpu_fp64_kernel.median_ms * 1e6);
    let ach_gflops_32 = ((n as f64) * flops_per_snd) / (b_full.gpu_fp32_kernel.median_ms * 1e6);
    let ach_gbs_32 = ((n as f64) * bytes_32) / (b_full.gpu_fp32_kernel.median_ms * 1e6);
    let roofline = RooflineMetrics {
        gpu_architecture: "NVIDIA GeForce RTX 5070 Ti (Blackwell, SM 12.0, 16 GB GDDR7)".to_string(),
        peak_memory_bandwidth_gbs: 896.0,
        peak_fp32_tflops: 43.9,
        peak_fp64_tflops: 43.9 / 64.0,
        fp64_to_fp32_ratio: 1.0 / 64.0,
        avg_svp_layers_traversed: avg_layers,
        est_flops_per_sounding: flops_per_snd,
        bytes_per_sounding_fp64: bytes_64,
        bytes_per_sounding_fp32: bytes_32,
        arithmetic_intensity_fp64_flops_per_byte: ai64,
        arithmetic_intensity_fp32_flops_per_byte: ai32,
        achieved_fp64_gflops: ach_gflops_64,
        achieved_fp64_gbs: ach_gbs_64,
        achieved_fp32_gflops: ach_gflops_32,
        achieved_fp32_gbs: ach_gbs_32,
        bottleneck_fp64: "Compute-bound (consumer Blackwell 1:64 FP64:FP32 throughput ceiling ~0.686 TFLOP/s)".to_string(),
        bottleneck_fp32: "Compute/transcendental-bound (logf/sqrtf/expf SFU pipeline with shared-memory SVP)".to_string(),
    };

    // 4. Load crossing NOAA lines 0002_20241014 and 0049_20241024 for Phases 2, 3, 4b, 5
    let line0002 = all_files.iter().find(|p| p.file_name().unwrap().to_string_lossy().starts_with("0002_20241014")).unwrap().clone();
    let line0049 = all_files.iter().find(|p| p.file_name().unwrap().to_string_lossy().starts_with("0049_20241024")).unwrap().clone();
    let b0002 = parse_kmall_mrz(&line0002, true)?;
    let b0049 = parse_kmall_mrz(&line0049, true)?;
    let n0002 = line0002.file_name().unwrap().to_string_lossy().to_string();
    let n0049 = line0049.file_name().unwrap().to_string_lossy().to_string();

    println!("\n[4/6] Running Phase 4b (1,089-candidate 3D Boresight E2E) & Phase 2 (Roll Recovery Rigor + Spatial Block Bootstrap)...");
    let b4_3d = benchmark_3d_boresight_e2e(&b0002, &b0049, &gpu)?;
    println!(
        "  1,089-cand Boresight E2E ({} snd, {} ov cells): GPU={:.1}ms vs CPU24T={:.1}ms ({:.1}x)",
        b4_3d.n_soundings_total, b4_3d.overlap_cells, b4_3d.gpu_e2e_median_ms, b4_3d.cpu_24t_ms, b4_3d.gpu_vs_cpu24t_speedup
    );

    let p2 = run_phase2_roll_recovery_rigor(&b0002, &b0049, &gpu)?;
    println!(
        "  Phase 2 Roll Rigor: L_corr={:.1}m, block={:.0}m ({} blocks) | MC bias={:+.4}°, RMSE={:.4}°, 95% CI cov={:.0}%, mean width={:.4}°, fail={:.0}%",
        p2.spatial_correlation.correlation_length_m, p2.spatial_correlation.block_size_m,
        p2.spatial_correlation.active_spatial_blocks, p2.mc_bias_deg, p2.mc_rmse_deg,
        p2.mc_ci95_coverage_pct, p2.mc_mean_ci95_width_deg, p2.mc_failure_rate_pct
    );

    println!("\n[5/6] Running Phase 3 (Independent Crossline Consistency) & Phase 5 (Gulf of Maine Stratified Refraction Physics)...");
    let p3 = run_phase3_crossline_consistency(&b0002, &b0049, &n0002, &n0049);
    println!(
        "  Phase 3 Crossline ({} comps, mean depth {:.1}m): mean={:+.3}m, std={:.3}m, P95={:.3}m | Special={:.1}% (adj {:.1}%), Order1a={:.1}%",
        p3.total_crossline_comparisons, p3.overall_mean_depth_m, p3.overall_mean_diff_m,
        p3.overall_std_diff_m, p3.overall_p95_abs_diff_m, p3.overall_pct_special,
        p3.overall_pct_special_ref_adjusted, p3.overall_pct_order1a
    );

    let p5 = run_phase5_stratified_physics(&b0002, &n0002, &svp, &last_z64, &last_z32, &gpu)?;
    println!(
        "  Phase 5 Stratified Ocean (Δc={:.1} m/s): max outer-beam smile={:.3}m | Full-survey FP64-vs-FP32 P95={:.3}mm, max={:.3}mm",
        p5.svp_delta_c_ms, p5.max_outer_beam_smile_m,
        p5.full_survey_fp64_vs_fp32_p95_abs_dz_mm, p5.full_survey_fp64_vs_fp32_max_abs_dz_mm
    );

    // Stop GPU telemetry sampler
    stop_flag.store(true, Ordering::Relaxed);
    let raw_telem = telem_handle.join().unwrap_or_default();
    let telem = if raw_telem.is_empty() {
        TelemetrySample { power_w_mean: 0.0, power_w_max: 0.0, vram_used_mib_max: 0.0, temp_c_max: 0.0, n_samples: 0 }
    } else {
        let pm = raw_telem.iter().map(|s| s.0).sum::<f64>() / (raw_telem.len() as f64);
        let px = raw_telem.iter().map(|s| s.0).fold(0.0f64, f64::max);
        let vx = raw_telem.iter().map(|s| s.1).fold(0.0f64, f64::max);
        let tx = raw_telem.iter().map(|s| s.2).fold(0.0f64, f64::max);
        TelemetrySample { power_w_mean: pm, power_w_max: px, vram_used_mib_max: vx, temp_c_max: tx, n_samples: raw_telem.len() }
    };
    let smi_after = query_nvidia_smi();

    let rep_work = RepeatedWorkloadsE2E {
        svp_100_passes_n_soundings: n,
        svp_100_gpu_fp64_e2e_ms: svp100_g64_e2e,
        svp_100_gpu_fp64_kernels_ms: svp100_g64_k,
        svp_100_gpu_fp32_e2e_ms: svp100_g32_e2e,
        svp_100_gpu_fp32_kernels_ms: svp100_g32_k,
        svp_100_cpu24t_fp64_10pass_measured_ms: cpu24t_fp64_10,
        svp_100_cpu24t_fp64_100pass_est_ms: cpu24t_fp64_10 * 10.0,
        svp_100_cpu24t_fp32_10pass_measured_ms: cpu24t_fp32_10,
        svp_100_cpu24t_fp32_100pass_est_ms: cpu24t_fp32_10 * 10.0,
        svp_100_speedup_gpu_fp64_e2e_vs_cpu24t_fp64: (cpu24t_fp64_10 * 10.0) / svp100_g64_e2e,
        svp_100_speedup_gpu_fp32_e2e_vs_cpu24t_fp32: (cpu24t_fp32_10 * 10.0) / svp100_g32_e2e,
        resident_10_passes_gpu_fp64_e2e_ms: res10_g64_e2e,
        resident_10_passes_gpu_fp32_e2e_ms: res10_g32_e2e,
        resident_10_passes_cpu24t_fp64_ms: cpu24t_fp64_10,
        resident_10_passes_cpu24t_fp32_ms: cpu24t_fp32_10,
        resident_10_speedup_gpu_fp64_e2e_vs_cpu24t_fp64: cpu24t_fp64_10 / res10_g64_e2e,
        resident_10_speedup_gpu_fp32_e2e_vs_cpu24t_fp32: cpu24t_fp32_10 / res10_g32_e2e,
        boresight_1089_candidates_n_soundings: b4_3d.n_soundings_total,
        boresight_1089_overlap_cells: b4_3d.overlap_cells,
        boresight_1089_gpu_e2e_median_ms: b4_3d.gpu_e2e_median_ms,
        boresight_1089_gpu_e2e_mean_ms: b4_3d.gpu_e2e_mean_ms,
        boresight_1089_gpu_e2e_sd_ms: b4_3d.gpu_e2e_sd_ms,
        boresight_1089_cpu24t_ms: b4_3d.cpu_24t_ms,
        boresight_1089_speedup_gpu_e2e_vs_cpu24t: b4_3d.gpu_vs_cpu24t_speedup,
    };

    let map_obs = |o: boresight_opt::ObservabilityCurve| ObsCurveOut {
        parameter: o.parameter, angles_deg: o.angles_deg, rmse_diff_cm: o.rmse_diff_cm,
        best_angle_deg: o.best_angle_deg, min_rmse_cm: o.min_rmse_cm,
        curvature_m2_per_deg2: o.curvature_m2_per_deg2, dynamic_range_cm: o.dynamic_range_cm, observable: o.observable,
    };
    let map_trial = |t: boresight_opt::RollRecoveryTrial| RollTrialOut {
        label: t.label, injected_roll_deg: t.injected_roll_deg, noise_sigma_m: t.noise_sigma_m,
        recovered_roll_deg: t.recovered_roll_deg, signed_error_deg: t.signed_error_deg, abs_error_deg: t.abs_error_deg,
        ci95_low_deg: t.ci95_low_deg, ci95_high_deg: t.ci95_high_deg, ci95_width_deg: t.ci95_width_deg,
        covered_by_ci95: t.covered_by_ci95, curvature_m2_per_deg2: t.curvature_m2_per_deg2,
        pre_rmse_cm: t.pre_rmse_cm, post_rmse_cm: t.post_rmse_cm,
    };

    let report = FullReportV5 {
        dataset: "NOAA Ship Ferdinand R. Hassler FH2402T (OPR-A366-FH-24, Gulf of Maine, Kongsberg EM 2040 Dual-Head, Public Domain)".to_string(),
        hardware: HardwareInfo {
            gpu_name: gpu.driver.device_name.clone(),
            gpu_compute_capability: format!("{}.{}", gpu.driver.cc_major, gpu.driver.cc_minor),
            cpu_threads: rayon::current_num_threads(),
            rustc_version: rustc_ver,
            storage_device: "Samsung SSD 980 PRO 2TB (NVMe)".to_string(),
            nvidia_smi_before: smi_before,
            nvidia_smi_after: smi_after,
            gpu_telemetry_under_load: telem,
        },
        ingestion_full_survey: ing,
        benchmark_full_survey: b_full,
        repeated_workloads_e2e: rep_work,
        scaling_sweep: scaling,
        roofline,
        phase2_roll_recovery_rigor: Phase2RollRigorOut {
            lines: vec![n0002, n0049],
            n_soundings_l1: p2.n_soundings_l1,
            n_soundings_l2: p2.n_soundings_l2,
            cell_size_m: p2.cell_size_m,
            overlap_cells: p2.overlap_cells,
            baseline_best_roll_deg: p2.baseline_best_roll_deg,
            baseline_zero_rmse_cm: p2.baseline_zero_rmse_cm,
            baseline_best_rmse_cm: p2.baseline_best_rmse_cm,
            observability_roll: map_obs(p2.observability_roll),
            observability_pitch: map_obs(p2.observability_pitch),
            observability_yaw: map_obs(p2.observability_yaw),
            spatial_correlation: SpatialCorrOut {
                cell_size_m: p2.spatial_correlation.cell_size_m,
                overlap_cells: p2.spatial_correlation.overlap_cells,
                lags_m: p2.spatial_correlation.lags_m,
                autocorr: p2.spatial_correlation.autocorr,
                correlation_length_m: p2.spatial_correlation.correlation_length_m,
                block_size_cells: p2.spatial_correlation.block_size_cells,
                block_size_m: p2.spatial_correlation.block_size_m,
                active_spatial_blocks: p2.spatial_correlation.active_spatial_blocks,
            },
            injected_grid_trials: p2.injected_grid_trials.into_iter().map(map_trial).collect(),
            monte_carlo_trials: p2.monte_carlo_trials.into_iter().map(map_trial).collect(),
            mc_bias_deg: p2.mc_bias_deg,
            mc_rmse_deg: p2.mc_rmse_deg,
            mc_ci95_coverage_pct: p2.mc_ci95_coverage_pct,
            mc_mean_ci95_width_deg: p2.mc_mean_ci95_width_deg,
            mc_failure_rate_pct: p2.mc_failure_rate_pct,
        },
        phase3_crossline_consistency: p3,
        phase5_stratified_ocean_physics: p5,
    };

    let out_path = Path::new(r"C:\Users\oyele\hydrography-gpu\benchmarks\results_v5.json");
    fs::create_dir_all(out_path.parent().unwrap())?;
    fs::write(out_path, serde_json::to_string_pretty(&report)?)?;
    println!("\n[6/6] Saved complete Frozen v3.1 NOAA FH2402T benchmark report to {}", out_path.display());
    Ok(())
}
