use libloading::{Library, Symbol};
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::path::Path;

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUdeviceptr = u64;

pub type NvrtcResult = c_int;
pub type NvrtcProgram = *mut c_void;

pub const CUDA_SUCCESS: CUresult = 0;
pub const NVRTC_SUCCESS: NvrtcResult = 0;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

pub struct CudaDriver {
    _nvcuda: Library,
    _nvrtc: Library,
    pub device_name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    _ctx: CUcontext,
    cu_module_load_data: unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult,
    cu_module_get_function: unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    cu_mem_alloc: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    cu_mem_free: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    cu_memset_d8: unsafe extern "C" fn(CUdeviceptr, u8, usize) -> CUresult,
    cu_memcpy_htod: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    cu_launch_kernel: unsafe extern "C" fn(
        CUfunction,
        c_uint, c_uint, c_uint,
        c_uint, c_uint, c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
    cu_ctx_synchronize: unsafe extern "C" fn() -> CUresult,
    cu_event_create: unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult,
    cu_event_record: unsafe extern "C" fn(CUevent, CUstream) -> CUresult,
    cu_event_synchronize: unsafe extern "C" fn(CUevent) -> CUresult,
    cu_event_elapsed_time: unsafe extern "C" fn(*mut f32, CUevent, CUevent) -> CUresult,
    cu_event_destroy: unsafe extern "C" fn(CUevent) -> CUresult,
    nvrtc_create_program: unsafe extern "C" fn(*mut NvrtcProgram, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> NvrtcResult,
    nvrtc_compile_program: unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> NvrtcResult,
    nvrtc_get_ptx_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult,
    nvrtc_get_ptx: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult,
    nvrtc_get_program_log_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult,
    nvrtc_get_program_log: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult,
    nvrtc_destroy_program: unsafe extern "C" fn(*mut NvrtcProgram) -> NvrtcResult,
}

impl CudaDriver {
    pub fn init(nvrtc_dir: Option<&Path>) -> Result<Self, String> {
        unsafe {
            let nvcuda = Library::new("nvcuda.dll")
                .map_err(|e| format!("Failed to load nvcuda.dll: {}", e))?;

            let nvrtc_path = if let Some(dir) = nvrtc_dir {
                dir.join("nvrtc64_120_0.dll")
            } else {
                Path::new("nvrtc64_120_0.dll").to_path_buf()
            };
            let nvrtc = Library::new(&nvrtc_path)
                .or_else(|_| Library::new("nvrtc64_120_0.dll"))
                .map_err(|e| format!("Failed to load nvrtc64_120_0.dll ({}): {}", nvrtc_path.display(), e))?;

            let cu_init: Symbol<unsafe extern "C" fn(c_uint) -> CUresult> =
                nvcuda.get(b"cuInit\0").map_err(|e| e.to_string())?;
            let cu_device_get: Symbol<unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult> =
                nvcuda.get(b"cuDeviceGet\0").map_err(|e| e.to_string())?;
            let cu_device_get_name: Symbol<unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult> =
                nvcuda.get(b"cuDeviceGetName\0").map_err(|e| e.to_string())?;
            let cu_device_get_attr: Symbol<unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult> =
                nvcuda.get(b"cuDeviceGetAttribute\0").map_err(|e| e.to_string())?;
            let cu_ctx_create: Symbol<unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> CUresult> =
                nvcuda.get(b"cuCtxCreate_v2\0").map_err(|e| e.to_string())?;

            let r = cu_init(0);
            if r != CUDA_SUCCESS {
                return Err(format!("cuInit failed with code {}", r));
            }
            let mut dev: CUdevice = 0;
            let r = cu_device_get(&mut dev, 0);
            if r != CUDA_SUCCESS {
                return Err(format!("cuDeviceGet(0) failed with code {}", r));
            }
            let mut name_buf = [0u8; 256];
            let _ = cu_device_get_name(name_buf.as_mut_ptr() as *mut c_char, 256, dev);
            let device_name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                .to_string_lossy()
                .to_string();

            let mut cc_major: c_int = 0;
            let mut cc_minor: c_int = 0;
            let _ = cu_device_get_attr(&mut cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
            let _ = cu_device_get_attr(&mut cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);

            let mut ctx: CUcontext = std::ptr::null_mut();
            let r = cu_ctx_create(&mut ctx, 0, dev);
            if r != CUDA_SUCCESS {
                return Err(format!("cuCtxCreate_v2 failed with code {}", r));
            }

            let cu_module_load_data = *nvcuda.get::<unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult>(b"cuModuleLoadData\0").map_err(|e| e.to_string())?;
            let cu_module_get_function = *nvcuda.get::<unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult>(b"cuModuleGetFunction\0").map_err(|e| e.to_string())?;
            let cu_mem_alloc = *nvcuda.get::<unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult>(b"cuMemAlloc_v2\0").map_err(|e| e.to_string())?;
            let cu_mem_free = *nvcuda.get::<unsafe extern "C" fn(CUdeviceptr) -> CUresult>(b"cuMemFree_v2\0").map_err(|e| e.to_string())?;
            let cu_memset_d8 = *nvcuda.get::<unsafe extern "C" fn(CUdeviceptr, u8, usize) -> CUresult>(b"cuMemsetD8_v2\0").map_err(|e| e.to_string())?;
            let cu_memcpy_htod = *nvcuda.get::<unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult>(b"cuMemcpyHtoD_v2\0").map_err(|e| e.to_string())?;
            let cu_memcpy_dtoh = *nvcuda.get::<unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult>(b"cuMemcpyDtoH_v2\0").map_err(|e| e.to_string())?;
            let cu_launch_kernel = *nvcuda.get::<unsafe extern "C" fn(CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, *mut *mut c_void, *mut *mut c_void) -> CUresult>(b"cuLaunchKernel\0").map_err(|e| e.to_string())?;
            let cu_ctx_synchronize = *nvcuda.get::<unsafe extern "C" fn() -> CUresult>(b"cuCtxSynchronize\0").map_err(|e| e.to_string())?;
            let cu_event_create = *nvcuda.get::<unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult>(b"cuEventCreate\0").map_err(|e| e.to_string())?;
            let cu_event_record = *nvcuda.get::<unsafe extern "C" fn(CUevent, CUstream) -> CUresult>(b"cuEventRecord\0").map_err(|e| e.to_string())?;
            let cu_event_synchronize = *nvcuda.get::<unsafe extern "C" fn(CUevent) -> CUresult>(b"cuEventSynchronize\0").map_err(|e| e.to_string())?;
            let cu_event_elapsed_time = *nvcuda.get::<unsafe extern "C" fn(*mut f32, CUevent, CUevent) -> CUresult>(b"cuEventElapsedTime\0").map_err(|e| e.to_string())?;
            let cu_event_destroy = *nvcuda.get::<unsafe extern "C" fn(CUevent) -> CUresult>(b"cuEventDestroy_v2\0").map_err(|e| e.to_string())?;

            let nvrtc_create_program = *nvrtc.get::<unsafe extern "C" fn(*mut NvrtcProgram, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> NvrtcResult>(b"nvrtcCreateProgram\0").map_err(|e| e.to_string())?;
            let nvrtc_compile_program = *nvrtc.get::<unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> NvrtcResult>(b"nvrtcCompileProgram\0").map_err(|e| e.to_string())?;
            let nvrtc_get_ptx_size = *nvrtc.get::<unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult>(b"nvrtcGetPTXSize\0").map_err(|e| e.to_string())?;
            let nvrtc_get_ptx = *nvrtc.get::<unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult>(b"nvrtcGetPTX\0").map_err(|e| e.to_string())?;
            let nvrtc_get_program_log_size = *nvrtc.get::<unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult>(b"nvrtcGetProgramLogSize\0").map_err(|e| e.to_string())?;
            let nvrtc_get_program_log = *nvrtc.get::<unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult>(b"nvrtcGetProgramLog\0").map_err(|e| e.to_string())?;
            let nvrtc_destroy_program = *nvrtc.get::<unsafe extern "C" fn(*mut NvrtcProgram) -> NvrtcResult>(b"nvrtcDestroyProgram\0").map_err(|e| e.to_string())?;

            Ok(Self {
                _nvcuda: nvcuda,
                _nvrtc: nvrtc,
                device_name,
                cc_major,
                cc_minor,
                _ctx: ctx,
                cu_module_load_data,
                cu_module_get_function,
                cu_mem_alloc,
                cu_mem_free,
                cu_memset_d8,
                cu_memcpy_htod,
                cu_memcpy_dtoh,
                cu_launch_kernel,
                cu_ctx_synchronize,
                cu_event_create,
                cu_event_record,
                cu_event_synchronize,
                cu_event_elapsed_time,
                cu_event_destroy,
                nvrtc_create_program,
                nvrtc_compile_program,
                nvrtc_get_ptx_size,
                nvrtc_get_ptx,
                nvrtc_get_program_log_size,
                nvrtc_get_program_log,
                nvrtc_destroy_program,
            })
        }
    }

    pub fn compile_cu_to_ptx(&self, src: &str, name: &str) -> Result<Vec<u8>, String> {
        unsafe {
            let c_src = CString::new(src).map_err(|e| e.to_string())?;
            let c_name = CString::new(name).map_err(|e| e.to_string())?;
            let mut prog: NvrtcProgram = std::ptr::null_mut();
            let r = (self.nvrtc_create_program)(
                &mut prog,
                c_src.as_ptr(),
                c_name.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            );
            if r != NVRTC_SUCCESS {
                return Err(format!("nvrtcCreateProgram failed: {}", r));
            }

            let arch_opt = CString::new(format!(
                "--gpu-architecture=compute_{}{}",
                self.cc_major.min(12),
                self.cc_minor
            ))
            .unwrap();
            let opts = [arch_opt.as_ptr()];
            let mut comp_r = (self.nvrtc_compile_program)(prog, opts.len() as c_int, opts.as_ptr());
            if comp_r != NVRTC_SUCCESS {
                let fallback = CString::new("--gpu-architecture=compute_90").unwrap();
                let opts2 = [fallback.as_ptr()];
                comp_r = (self.nvrtc_compile_program)(prog, opts2.len() as c_int, opts2.as_ptr());
            }

            if comp_r != NVRTC_SUCCESS {
                let mut log_sz: usize = 0;
                (self.nvrtc_get_program_log_size)(prog, &mut log_sz);
                let mut log_buf = vec![0u8; log_sz.max(1)];
                (self.nvrtc_get_program_log)(prog, log_buf.as_mut_ptr() as *mut c_char);
                (self.nvrtc_destroy_program)(&mut prog);
                let log_str = String::from_utf8_lossy(&log_buf).to_string();
                return Err(format!("nvrtcCompileProgram failed ({}):\n{}", comp_r, log_str));
            }

            let mut ptx_sz: usize = 0;
            (self.nvrtc_get_ptx_size)(prog, &mut ptx_sz);
            let mut ptx = vec![0u8; ptx_sz];
            (self.nvrtc_get_ptx)(prog, ptx.as_mut_ptr() as *mut c_char);
            (self.nvrtc_destroy_program)(&mut prog);
            Ok(ptx)
        }
    }

    pub fn load_module(&self, ptx: &[u8]) -> Result<CUmodule, String> {
        unsafe {
            let mut module: CUmodule = std::ptr::null_mut();
            let r = (self.cu_module_load_data)(&mut module, ptx.as_ptr() as *const c_void);
            if r != CUDA_SUCCESS {
                return Err(format!("cuModuleLoadData failed with code {}", r));
            }
            Ok(module)
        }
    }

    pub fn get_function(&self, module: CUmodule, name: &str) -> Result<CUfunction, String> {
        unsafe {
            let c_name = CString::new(name).unwrap();
            let mut func: CUfunction = std::ptr::null_mut();
            let r = (self.cu_module_get_function)(&mut func, module, c_name.as_ptr());
            if r != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction({}) failed with code {}", name, r));
            }
            Ok(func)
        }
    }

    pub fn alloc(&self, bytes: usize) -> Result<CUdeviceptr, String> {
        unsafe {
            let mut dptr: CUdeviceptr = 0;
            let r = (self.cu_mem_alloc)(&mut dptr, bytes.max(1));
            if r != CUDA_SUCCESS {
                return Err(format!("cuMemAlloc_v2({} bytes) failed: {}", bytes, r));
            }
            Ok(dptr)
        }
    }

    pub fn free(&self, dptr: CUdeviceptr) {
        unsafe {
            let _ = (self.cu_mem_free)(dptr);
        }
    }

    pub fn memset_zero(&self, dptr: CUdeviceptr, bytes: usize) -> Result<(), String> {
        unsafe {
            let r = (self.cu_memset_d8)(dptr, 0, bytes);
            if r != CUDA_SUCCESS {
                return Err(format!("cuMemsetD8_v2 failed: {}", r));
            }
            Ok(())
        }
    }

    pub fn htod<T>(&self, dst: CUdeviceptr, src: &[T]) -> Result<(), String> {
        unsafe {
            let bytes = std::mem::size_of_val(src);
            let r = (self.cu_memcpy_htod)(dst, src.as_ptr() as *const c_void, bytes);
            if r != CUDA_SUCCESS {
                return Err(format!("cuMemcpyHtoD_v2({} B) failed: {}", bytes, r));
            }
            Ok(())
        }
    }

    pub fn dtoh<T>(&self, dst: &mut [T], src: CUdeviceptr) -> Result<(), String> {
        unsafe {
            let bytes = std::mem::size_of_val(dst);
            let r = (self.cu_memcpy_dtoh)(dst.as_mut_ptr() as *mut c_void, src, bytes);
            if r != CUDA_SUCCESS {
                return Err(format!("cuMemcpyDtoH_v2({} B) failed: {}", bytes, r));
            }
            Ok(())
        }
    }

    pub fn launch_1d(
        &self,
        func: CUfunction,
        grid_x: u32,
        block_x: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        unsafe {
            let r = (self.cu_launch_kernel)(
                func,
                grid_x, 1, 1,
                block_x, 1, 1,
                0,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            if r != CUDA_SUCCESS {
                return Err(format!("cuLaunchKernel failed: {}", r));
            }
            Ok(())
        }
    }

    pub fn sync(&self) -> Result<(), String> {
        unsafe {
            let r = (self.cu_ctx_synchronize)();
            if r != CUDA_SUCCESS {
                return Err(format!("cuCtxSynchronize failed: {}", r));
            }
            Ok(())
        }
    }

    pub fn event_create(&self) -> Result<CUevent, String> {
        unsafe {
            let mut ev: CUevent = std::ptr::null_mut();
            let r = (self.cu_event_create)(&mut ev, 0);
            if r != CUDA_SUCCESS {
                return Err(format!("cuEventCreate failed: {}", r));
            }
            Ok(ev)
        }
    }

    pub fn event_record(&self, ev: CUevent) -> Result<(), String> {
        unsafe {
            let r = (self.cu_event_record)(ev, std::ptr::null_mut());
            if r != CUDA_SUCCESS {
                return Err(format!("cuEventRecord failed: {}", r));
            }
            Ok(())
        }
    }

    pub fn event_elapsed_ms(&self, start: CUevent, stop: CUevent) -> Result<f64, String> {
        unsafe {
            let r = (self.cu_event_synchronize)(stop);
            if r != CUDA_SUCCESS {
                return Err(format!("cuEventSynchronize failed: {}", r));
            }
            let mut ms: f32 = 0.0;
            let r = (self.cu_event_elapsed_time)(&mut ms, start, stop);
            if r != CUDA_SUCCESS {
                return Err(format!("cuEventElapsedTime failed: {}", r));
            }
            Ok(ms as f64)
        }
    }

    pub fn event_destroy(&self, ev: CUevent) {
        unsafe {
            let _ = (self.cu_event_destroy)(ev);
        }
    }
}
