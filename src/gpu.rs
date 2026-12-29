//! Device discovery shared by DartUniFrac and Striped UniFrac.

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub fn device_count() -> anyhow::Result<usize> {
    #[cfg(feature = "rocm")]
    use crate::rocm::GpuContext;
    #[cfg(feature = "cuda")]
    use cudarc::driver::CudaContext as GpuContext;

    Ok(usize::try_from(GpuContext::device_count()?)?)
}

/// Only the initial probe may select the CPU. Propagate errors from GPU work.
pub fn available_devices() -> usize {
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    {
        // cudarc's dynamic loader panics if the driver library is missing.
        // SAFETY: Probe the same driver libraries cudarc loads for device_count.
        #[cfg(feature = "cuda")]
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            return 0;
        }
        device_count().unwrap_or_else(|err| {
            log::warn!("GPU discovery failed ({err}). Falling back to CPU.");
            0
        })
    }
    #[cfg(all(
        not(any(feature = "cuda", feature = "rocm")),
        feature = "metal",
        target_os = "macos"
    ))]
    {
        usize::from(metal::Device::system_default().is_some())
    }
    #[cfg(not(any(
        feature = "cuda",
        feature = "rocm",
        all(feature = "metal", target_os = "macos")
    )))]
    {
        0
    }
}
