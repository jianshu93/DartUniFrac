//! Small, synchronous HIP module backend for the shared distance kernels.
//! Each GPU worker selects one device and owns its module and allocations.
//! The HIP default stream is used for all copies and launches on that worker.
use anyhow::{Context, Result, bail, ensure};
use std::{
    cell::Cell,
    ffi::{CStr, CString, c_char, c_int, c_void},
    marker::PhantomData,
    mem::{size_of, size_of_val},
    ptr::{self, null_mut},
};

type Handle = *mut c_void;
const HOST_TO_DEVICE: c_int = 1;
const DEVICE_TO_HOST: c_int = 2;

// Stable C ABI from hip/hip_runtime_api.h. All handles are opaque.
// hipModuleLaunchKernel takes grid dimensions in blocks, not work items.
unsafe extern "C" {
    fn hipGetErrorString(status: c_int) -> *const c_char;
    fn hipGetDeviceCount(count: *mut c_int) -> c_int;
    fn hipSetDevice(device: c_int) -> c_int;
    fn hipMalloc(ptr: *mut Handle, bytes: usize) -> c_int;
    fn hipFree(ptr: Handle) -> c_int;
    fn hipMemset(ptr: Handle, value: c_int, bytes: usize) -> c_int;
    fn hipMemcpy(dst: Handle, src: *const c_void, bytes: usize, kind: c_int) -> c_int;
    fn hipModuleLoadData(module: *mut Handle, image: *const c_void) -> c_int;
    fn hipModuleUnload(module: Handle) -> c_int;
    fn hipModuleGetFunction(func: *mut Handle, module: Handle, name: *const c_char) -> c_int;
    fn hipModuleLaunchKernel(
        func: Handle,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        by: u32,
        bz: u32,
        shared_bytes: u32,
        stream: Handle,
        args: *mut Handle,
        extra: *mut Handle,
    ) -> c_int;
    fn hipStreamSynchronize(stream: Handle) -> c_int;
}

fn check(code: c_int, operation: &'static str) -> Result<()> {
    if code != 0 {
        // HIP returns a static, null-terminated description for each status.
        let msg = unsafe { hipGetErrorString(code) };
        let detail = if msg.is_null() {
            "unknown error".into()
        } else {
            unsafe { CStr::from_ptr(msg) }.to_string_lossy()
        };
        bail!("{operation} failed (HIP error {code}): {detail}");
    }
    Ok(())
}

pub fn require_devices() -> Result<usize> {
    let n = GpuContext::device_count().context(
        "AMD GPU discovery failed. Check your ROCm installation and access to /dev/kfd and /dev/dri"
    )?;
    ensure!(
        n > 0,
        "No AMD GPU visible to HIP. Check the GPU allocation and ROCR_VISIBLE_DEVICES, or select --cpu."
    );
    Ok(n as usize)
}

// No Send/Sync: HIP device selection is local to the calling host thread.
pub struct GpuContext {
    device: usize,
    _local: PhantomData<Handle>,
}

impl GpuContext {
    pub fn device_count() -> Result<i32> {
        let mut count = 0;
        check(
            unsafe { hipGetDeviceCount(&mut count) },
            "hipGetDeviceCount",
        )?;
        Ok(count)
    }

    pub fn new(device: usize) -> Result<Self> {
        let id = i32::try_from(device)?;
        check(unsafe { hipSetDevice(id) }, "hipSetDevice")
            .with_context(|| format!("selecting AMD GPU {device}"))?;
        Ok(Self {
            device,
            _local: PhantomData,
        })
    }

    pub fn default_stream(&self) -> &Self {
        self
    }

    pub fn load_module(&self, image: &'static [u8]) -> Result<Module> {
        let mut raw = null_mut();
        check(
            unsafe { hipModuleLoadData(&mut raw, image.as_ptr().cast()) },
            "hipModuleLoadData",
        )
        .with_context(|| {
            format!(
                "loading code for {} on device {}. Check rocminfo and DARTUNIFRAC_GPU_ARCH",
                env!("DARTUNIFRAC_GPU_ARCH"),
                self.device
            )
        })?;
        Ok(Module(raw))
    }

    fn alloc<T: DeviceRepr>(&self, len: usize) -> Result<DeviceSlice<T>> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .context("HIP buffer size overflow")?;
        ensure!(bytes > 0, "zero-length HIP buffer");
        let mut raw = null_mut();
        check(unsafe { hipMalloc(&mut raw, bytes) }, "hipMalloc")
            .with_context(|| format!("allocating {bytes} bytes on GPU {}", self.device))?;
        Ok(DeviceSlice {
            raw,
            len,
            _type: PhantomData,
        })
    }

    pub fn alloc_zeros<T: DeviceRepr>(&self, len: usize) -> Result<DeviceSlice<T>> {
        let buf = self.alloc(len)?;
        check(
            unsafe { hipMemset(buf.raw, 0, len * size_of::<T>()) },
            "hipMemset",
        )?;
        Ok(buf)
    }

    pub fn clone_htod<T: DeviceRepr>(&self, data: &[T]) -> Result<DeviceSlice<T>> {
        let buf = self.alloc(data.len())?;
        check(
            unsafe {
                hipMemcpy(
                    buf.raw,
                    data.as_ptr().cast(),
                    size_of_val(data),
                    HOST_TO_DEVICE,
                )
            },
            "hipMemcpy H2D",
        )?;
        Ok(buf)
    }

    pub fn memcpy_dtoh<T: DeviceRepr>(&self, src: &DeviceSlice<T>, dst: &mut [T]) -> Result<()> {
        ensure!(dst.len() == src.len, "HIP copy length mismatch");
        self.memcpy_prefix_dtoh(src, dst)
    }

    /// Edge tiles use a packed row stride equal to the actual column count.
    /// Skip the unused tail of the reusable device buffer.
    pub fn memcpy_prefix_dtoh<T: DeviceRepr>(
        &self,
        src: &DeviceSlice<T>,
        dst: &mut [T],
    ) -> Result<()> {
        ensure!(dst.len() <= src.len, "HIP copy exceeds the device buffer");
        check(
            unsafe {
                hipMemcpy(
                    dst.as_mut_ptr().cast(),
                    src.raw,
                    size_of_val(dst),
                    DEVICE_TO_HOST,
                )
            },
            "hipMemcpy D2H",
        )
    }

    pub fn launch_builder<'a>(&'a self, function: &'a Function<'a>) -> Launch<'a> {
        Launch {
            function,
            device: self.device,
            args: Vec::with_capacity(13),
        }
    }
}

/// # Safety
/// All bits, including zero, must be valid. Layout must match the kernel's element type.
pub unsafe trait DeviceRepr: Copy {}
unsafe impl DeviceRepr for u16 {}
unsafe impl DeviceRepr for u32 {}
unsafe impl DeviceRepr for u64 {}
unsafe impl DeviceRepr for f32 {}

pub struct DeviceSlice<T> {
    raw: Handle,
    len: usize,
    _type: PhantomData<T>,
}

impl<T> Drop for DeviceSlice<T> {
    fn drop(&mut self) {
        if let Err(e) = check(unsafe { hipFree(self.raw) }, "hipFree") {
            log::warn!("{e}");
        }
    }
}

pub struct Module(Handle);
impl Module {
    pub fn load_function(&self, name: &'static str) -> Result<Function<'_>> {
        let mut raw = null_mut();
        let symbol = CString::new(name)?;
        check(
            unsafe { hipModuleGetFunction(&mut raw, self.0, symbol.as_ptr()) },
            "hipModuleGetFunction",
        )
        .with_context(|| format!("loading {name}"))?;
        Ok(Function {
            raw,
            name,
            reported: Cell::new(false),
            _module: self,
        })
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        if let Err(e) = check(unsafe { hipModuleUnload(self.0) }, "hipModuleUnload") {
            log::warn!("{e}");
        }
    }
}

pub struct Function<'a> {
    raw: Handle,
    name: &'static str,
    reported: Cell<bool>,
    _module: &'a Module,
}

pub struct LaunchConfig {
    pub grid_dim: (u32, u32, u32),
    pub block_dim: (u32, u32, u32),
    pub shared_mem_bytes: u32,
}

// HIP needs the address of the argument value, including for a device pointer.
// The builder borrows each value until the synchronous dispatch has completed.
pub trait KernelArg {
    fn address(&self) -> Handle;
}

impl KernelArg for i32 {
    fn address(&self) -> Handle {
        ptr::from_ref(self).cast_mut().cast()
    }
}
impl<T> KernelArg for DeviceSlice<T> {
    fn address(&self) -> Handle {
        ptr::from_ref(&self.raw).cast_mut().cast()
    }
}

pub struct Launch<'a> {
    function: &'a Function<'a>,
    device: usize,
    args: Vec<Handle>,
}
impl<'a> Launch<'a> {
    pub fn arg(&mut self, value: &'a impl KernelArg) {
        self.args.push(value.address());
    }

    /// # Safety
    /// Argument order, types, buffer bounds and geometry must match the kernel.
    pub unsafe fn launch(mut self, cfg: LaunchConfig) -> Result<()> {
        let (gx, gy, gz) = cfg.grid_dim;
        let (bx, by, bz) = cfg.block_dim;
        let func = self.function;
        let status = unsafe {
            hipModuleLaunchKernel(
                func.raw,
                gx,
                gy,
                gz,
                bx,
                by,
                bz,
                cfg.shared_mem_bytes,
                null_mut(),
                self.args.as_mut_ptr(),
                null_mut(),
            )
        };
        check(status, "hipModuleLaunchKernel")
            .with_context(|| format!("launching {} on GPU {}", func.name, self.device))?;
        check(
            unsafe { hipStreamSynchronize(null_mut()) },
            "hipStreamSynchronize",
        )
        .with_context(|| format!("running {} on GPU {}", func.name, self.device))?;
        if !func.reported.replace(true) {
            log::info!(
                "ROCm HIP completed {} on device {} (target {}, block {}x{}, LDS {} bytes)",
                func.name,
                self.device,
                env!("DARTUNIFRAC_GPU_ARCH"),
                bx,
                by,
                cfg.shared_mem_bytes
            );
        }
        Ok(())
    }
}
