pub mod cuda_ffi;

use cuda_ffi::{CUfunction, CUmodule, CudaDriver};
use std::ffi::c_void;
use std::path::Path;

const RAYTRACE_CU_SRC: &str = include_str!("../kernels/raytrace.cu");

#[derive(Debug, Clone, Copy)]
pub struct GpuTimingMs {
    pub h2d_ms: f64,
    pub kernel_ms: f64,
    pub d2h_ms: f64,
    pub total_ms: f64,
}

pub struct GpuRaytracer {
    pub driver: CudaDriver,
    _module: CUmodule,
    fn_fp64: CUfunction,
    fn_fp32: CUfunction,
    pub fn_boresight: CUfunction,
    pub fn_boresight_3d: CUfunction,
    pub fn_zero_grid: CUfunction,
    pub fn_reduce_overlap: CUfunction,
}

impl GpuRaytracer {
    pub fn new(nvrtc_dir: Option<&Path>) -> Result<Self, String> {
        let driver = CudaDriver::init(nvrtc_dir)?;
        let ptx = driver.compile_cu_to_ptx(RAYTRACE_CU_SRC, "raytrace.cu")?;
        let module = driver.load_module(&ptx)?;
        let fn_fp64 = driver.get_function(module, "raytrace_fp64")?;
        let fn_fp32 = driver.get_function(module, "raytrace_fp32")?;
        let fn_boresight = driver.get_function(module, "boresight_accumulate")?;
        let fn_boresight_3d = driver.get_function(module, "boresight_accumulate_3d")?;
        let fn_zero_grid = driver.get_function(module, "zero_grid_buffers")?;
        let fn_reduce_overlap = driver.get_function(module, "boresight_reduce_overlap")?;
        Ok(Self {
            driver,
            _module: module,
            fn_fp64,
            fn_fp32,
            fn_boresight,
            fn_boresight_3d,
            fn_zero_grid,
            fn_reduce_overlap,
        })
    }

    pub fn raytrace_fp64(
        &self,
        svp_z: &[f64],
        svp_c: &[f64],
        z0: &[f64],
        theta0: &[f64],
        twtt: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>, GpuTimingMs), String> {
        let n = twtt.len();
        let n_svp = svp_z.len().min(256);
        let d_svp_z = self.driver.alloc(n_svp * 8)?;
        let d_svp_c = self.driver.alloc(n_svp * 8)?;
        let d_z0 = self.driver.alloc(n * 8)?;
        let d_th = self.driver.alloc(n * 8)?;
        let d_tw = self.driver.alloc(n * 8)?;
        let d_zo = self.driver.alloc(n * 8)?;
        let d_ro = self.driver.alloc(n * 8)?;

        let e0 = self.driver.event_create()?;
        let e1 = self.driver.event_create()?;
        let e2 = self.driver.event_create()?;
        let e3 = self.driver.event_create()?;

        self.driver.event_record(e0)?;
        self.driver.htod(d_svp_z, &svp_z[..n_svp])?;
        self.driver.htod(d_svp_c, &svp_c[..n_svp])?;
        self.driver.htod(d_z0, z0)?;
        self.driver.htod(d_th, theta0)?;
        self.driver.htod(d_tw, twtt)?;
        self.driver.event_record(e1)?;

        let mut d_svp_z_p = d_svp_z;
        let mut d_svp_c_p = d_svp_c;
        let mut n_svp_i = n_svp as i32;
        let mut d_z0_p = d_z0;
        let mut d_th_p = d_th;
        let mut d_tw_p = d_tw;
        let mut d_zo_p = d_zo;
        let mut d_ro_p = d_ro;
        let mut n_i = n as i32;

        let mut params: [*mut c_void; 9] = [
            &mut d_svp_z_p as *mut _ as *mut c_void,
            &mut d_svp_c_p as *mut _ as *mut c_void,
            &mut n_svp_i as *mut _ as *mut c_void,
            &mut d_z0_p as *mut _ as *mut c_void,
            &mut d_th_p as *mut _ as *mut c_void,
            &mut d_tw_p as *mut _ as *mut c_void,
            &mut d_zo_p as *mut _ as *mut c_void,
            &mut d_ro_p as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
        ];

        let block_x = 256u32;
        let grid_x = ((n as u32) + block_x - 1) / block_x;
        self.driver.launch_1d(self.fn_fp64, grid_x, block_x, &mut params)?;
        self.driver.event_record(e2)?;

        let mut z_out = vec![0.0f64; n];
        let mut r_out = vec![0.0f64; n];
        self.driver.dtoh(&mut z_out, d_zo)?;
        self.driver.dtoh(&mut r_out, d_ro)?;
        self.driver.event_record(e3)?;

        let h2d_ms = self.driver.event_elapsed_ms(e0, e1)?;
        let kernel_ms = self.driver.event_elapsed_ms(e1, e2)?;
        let d2h_ms = self.driver.event_elapsed_ms(e2, e3)?;
        let total_ms = self.driver.event_elapsed_ms(e0, e3)?;

        self.driver.event_destroy(e0);
        self.driver.event_destroy(e1);
        self.driver.event_destroy(e2);
        self.driver.event_destroy(e3);
        self.driver.free(d_svp_z);
        self.driver.free(d_svp_c);
        self.driver.free(d_z0);
        self.driver.free(d_th);
        self.driver.free(d_tw);
        self.driver.free(d_zo);
        self.driver.free(d_ro);

        Ok((
            z_out,
            r_out,
            GpuTimingMs {
                h2d_ms,
                kernel_ms,
                d2h_ms,
                total_ms,
            },
        ))
    }

    pub fn raytrace_fp32(
        &self,
        svp_z: &[f32],
        svp_c: &[f32],
        z0: &[f32],
        theta0: &[f32],
        twtt: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>, GpuTimingMs), String> {
        let n = twtt.len();
        let n_svp = svp_z.len().min(256);
        let d_svp_z = self.driver.alloc(n_svp * 4)?;
        let d_svp_c = self.driver.alloc(n_svp * 4)?;
        let d_z0 = self.driver.alloc(n * 4)?;
        let d_th = self.driver.alloc(n * 4)?;
        let d_tw = self.driver.alloc(n * 4)?;
        let d_zo = self.driver.alloc(n * 4)?;
        let d_ro = self.driver.alloc(n * 4)?;

        let e0 = self.driver.event_create()?;
        let e1 = self.driver.event_create()?;
        let e2 = self.driver.event_create()?;
        let e3 = self.driver.event_create()?;

        self.driver.event_record(e0)?;
        self.driver.htod(d_svp_z, &svp_z[..n_svp])?;
        self.driver.htod(d_svp_c, &svp_c[..n_svp])?;
        self.driver.htod(d_z0, z0)?;
        self.driver.htod(d_th, theta0)?;
        self.driver.htod(d_tw, twtt)?;
        self.driver.event_record(e1)?;

        let mut d_svp_z_p = d_svp_z;
        let mut d_svp_c_p = d_svp_c;
        let mut n_svp_i = n_svp as i32;
        let mut d_z0_p = d_z0;
        let mut d_th_p = d_th;
        let mut d_tw_p = d_tw;
        let mut d_zo_p = d_zo;
        let mut d_ro_p = d_ro;
        let mut n_i = n as i32;

        let mut params: [*mut c_void; 9] = [
            &mut d_svp_z_p as *mut _ as *mut c_void,
            &mut d_svp_c_p as *mut _ as *mut c_void,
            &mut n_svp_i as *mut _ as *mut c_void,
            &mut d_z0_p as *mut _ as *mut c_void,
            &mut d_th_p as *mut _ as *mut c_void,
            &mut d_tw_p as *mut _ as *mut c_void,
            &mut d_zo_p as *mut _ as *mut c_void,
            &mut d_ro_p as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
        ];

        let block_x = 256u32;
        let grid_x = ((n as u32) + block_x - 1) / block_x;
        self.driver.launch_1d(self.fn_fp32, grid_x, block_x, &mut params)?;
        self.driver.event_record(e2)?;

        let mut z_out = vec![0.0f32; n];
        let mut r_out = vec![0.0f32; n];
        self.driver.dtoh(&mut z_out, d_zo)?;
        self.driver.dtoh(&mut r_out, d_ro)?;
        self.driver.event_record(e3)?;

        let h2d_ms = self.driver.event_elapsed_ms(e0, e1)?;
        let kernel_ms = self.driver.event_elapsed_ms(e1, e2)?;
        let d2h_ms = self.driver.event_elapsed_ms(e2, e3)?;
        let total_ms = self.driver.event_elapsed_ms(e0, e3)?;

        self.driver.event_destroy(e0);
        self.driver.event_destroy(e1);
        self.driver.event_destroy(e2);
        self.driver.event_destroy(e3);
        self.driver.free(d_svp_z);
        self.driver.free(d_svp_c);
        self.driver.free(d_z0);
        self.driver.free(d_th);
        self.driver.free(d_tw);
        self.driver.free(d_zo);
        self.driver.free(d_ro);

        Ok((
            z_out,
            r_out,
            GpuTimingMs {
                h2d_ms,
                kernel_ms,
                d2h_ms,
                total_ms,
            },
        ))
    }

    /// Complete end-to-end GPU-resident repeated ray-tracing (H2D once + n_passes kernels with
    /// distinct SVPs + D2H once), measuring total wall-clock time including all transfers and setup.
    pub fn raytrace_fp64_resident_svp_sweep(
        &self,
        svps: &[(Vec<f64>, Vec<f64>)],
        z0: &[f64],
        theta0: &[f64],
        twtt: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>, f64, f64), String> {
        let t_total = std::time::Instant::now();
        let n = twtt.len();
        let max_svp = svps.iter().map(|(z, _)| z.len().min(256)).max().unwrap_or(2);
        let d_svp_z = self.driver.alloc(max_svp * 8)?;
        let d_svp_c = self.driver.alloc(max_svp * 8)?;
        let d_z0 = self.driver.alloc(n * 8)?;
        let d_th = self.driver.alloc(n * 8)?;
        let d_tw = self.driver.alloc(n * 8)?;
        let d_zo = self.driver.alloc(n * 8)?;
        let d_ro = self.driver.alloc(n * 8)?;

        self.driver.htod(d_z0, z0)?;
        self.driver.htod(d_th, theta0)?;
        self.driver.htod(d_tw, twtt)?;
        self.driver.sync()?;

        let t_kernels = std::time::Instant::now();
        let block_x = 256u32;
        let grid_x = ((n as u32) + block_x - 1) / block_x;
        let mut d_svp_z_p = d_svp_z;
        let mut d_svp_c_p = d_svp_c;
        let mut d_z0_p = d_z0;
        let mut d_th_p = d_th;
        let mut d_tw_p = d_tw;
        let mut d_zo_p = d_zo;
        let mut d_ro_p = d_ro;
        let mut n_i = n as i32;

        for (sz, sc) in svps {
            let ns = sz.len().min(256);
            self.driver.htod(d_svp_z, &sz[..ns])?;
            self.driver.htod(d_svp_c, &sc[..ns])?;
            let mut n_svp_i = ns as i32;
            let mut params: [*mut c_void; 9] = [
                &mut d_svp_z_p as *mut _ as *mut c_void,
                &mut d_svp_c_p as *mut _ as *mut c_void,
                &mut n_svp_i as *mut _ as *mut c_void,
                &mut d_z0_p as *mut _ as *mut c_void,
                &mut d_th_p as *mut _ as *mut c_void,
                &mut d_tw_p as *mut _ as *mut c_void,
                &mut d_zo_p as *mut _ as *mut c_void,
                &mut d_ro_p as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
            ];
            self.driver.launch_1d(self.fn_fp64, grid_x, block_x, &mut params)?;
        }
        self.driver.sync()?;
        let kernels_ms = t_kernels.elapsed().as_secs_f64() * 1000.0;

        let mut z_out = vec![0.0f64; n];
        let mut r_out = vec![0.0f64; n];
        self.driver.dtoh(&mut z_out, d_zo)?;
        self.driver.dtoh(&mut r_out, d_ro)?;
        self.driver.sync()?;

        for ptr in [d_svp_z, d_svp_c, d_z0, d_th, d_tw, d_zo, d_ro] {
            self.driver.free(ptr);
        }
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        Ok((z_out, r_out, kernels_ms, total_ms))
    }

    /// Complete end-to-end GPU-resident FP32 repeated ray-tracing (H2D once + n_passes kernels + D2H once).
    pub fn raytrace_fp32_resident_svp_sweep(
        &self,
        svps: &[(Vec<f32>, Vec<f32>)],
        z0: &[f32],
        theta0: &[f32],
        twtt: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>, f64, f64), String> {
        let t_total = std::time::Instant::now();
        let n = twtt.len();
        let max_svp = svps.iter().map(|(z, _)| z.len().min(256)).max().unwrap_or(2);
        let d_svp_z = self.driver.alloc(max_svp * 4)?;
        let d_svp_c = self.driver.alloc(max_svp * 4)?;
        let d_z0 = self.driver.alloc(n * 4)?;
        let d_th = self.driver.alloc(n * 4)?;
        let d_tw = self.driver.alloc(n * 4)?;
        let d_zo = self.driver.alloc(n * 4)?;
        let d_ro = self.driver.alloc(n * 4)?;

        self.driver.htod(d_z0, z0)?;
        self.driver.htod(d_th, theta0)?;
        self.driver.htod(d_tw, twtt)?;
        self.driver.sync()?;

        let t_kernels = std::time::Instant::now();
        let block_x = 256u32;
        let grid_x = ((n as u32) + block_x - 1) / block_x;
        let mut d_svp_z_p = d_svp_z;
        let mut d_svp_c_p = d_svp_c;
        let mut d_z0_p = d_z0;
        let mut d_th_p = d_th;
        let mut d_tw_p = d_tw;
        let mut d_zo_p = d_zo;
        let mut d_ro_p = d_ro;
        let mut n_i = n as i32;

        for (sz, sc) in svps {
            let ns = sz.len().min(256);
            self.driver.htod(d_svp_z, &sz[..ns])?;
            self.driver.htod(d_svp_c, &sc[..ns])?;
            let mut n_svp_i = ns as i32;
            let mut params: [*mut c_void; 9] = [
                &mut d_svp_z_p as *mut _ as *mut c_void,
                &mut d_svp_c_p as *mut _ as *mut c_void,
                &mut n_svp_i as *mut _ as *mut c_void,
                &mut d_z0_p as *mut _ as *mut c_void,
                &mut d_th_p as *mut _ as *mut c_void,
                &mut d_tw_p as *mut _ as *mut c_void,
                &mut d_zo_p as *mut _ as *mut c_void,
                &mut d_ro_p as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
            ];
            self.driver.launch_1d(self.fn_fp32, grid_x, block_x, &mut params)?;
        }
        self.driver.sync()?;
        let kernels_ms = t_kernels.elapsed().as_secs_f64() * 1000.0;

        let mut z_out = vec![0.0f32; n];
        let mut r_out = vec![0.0f32; n];
        self.driver.dtoh(&mut z_out, d_zo)?;
        self.driver.dtoh(&mut r_out, d_ro)?;
        self.driver.sync()?;

        for ptr in [d_svp_z, d_svp_c, d_z0, d_th, d_tw, d_zo, d_ro] {
            self.driver.free(ptr);
        }
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        Ok((z_out, r_out, kernels_ms, total_ms))
    }

}
