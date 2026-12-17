//! CUDA and ROCm: in-memory pairwise (single/multi GPU) hamming & automatic streaming writer.
//! Distances are stored as `f32` (float) to halve memory vs f64.
//

#[cfg(feature = "rocm")]
use crate::rocm::{DeviceRepr, DeviceSlice, GpuContext, LaunchConfig};
use anyhow::{Context, Result, bail};
#[cfg(feature = "cuda")]
use cudarc::driver::{
    CudaContext as GpuContext, CudaSlice as DeviceSlice, DeviceRepr, LaunchConfig, PushKernelArg,
};
use log::info;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::io::Write;
use std::sync::Arc;
use std::sync::mpsc;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
pub enum SketchDType {
    U16,
    U32,
    U64,
}

#[cfg(feature = "cuda")]
fn kernel_image(dtype: SketchDType) -> Result<cudarc::nvrtc::Ptx> {
    let c_ty = match dtype {
        SketchDType::U16 => "unsigned short",
        SketchDType::U32 => "unsigned int",
        SketchDType::U64 => "unsigned long long",
    };
    // ELEM_T is used by the generic kernel. The u16-packed kernel uses u16 input explicitly.
    Ok(cudarc::nvrtc::compile_ptx(&format!(
        "#define ELEM_T {}\n{}",
        c_ty, KERNEL_SRC
    ))?)
}

// Packed entry points have fixed input types. The generic kernel uses
// the default unsigned long long, so one code object covers all three widths.
#[cfg(feature = "rocm")]
fn kernel_image(_: SketchDType) -> Result<&'static [u8]> {
    Ok(include_bytes!(concat!(env!("OUT_DIR"), "/hamming.hsaco")))
}

fn kernel_name_for(dtype: SketchDType) -> &'static str {
    match dtype {
        SketchDType::U16 => "hamming_tile_u16_packed",
        SketchDType::U32 => "hamming_tile_u32_packed",
        SketchDType::U64 => "hamming_tile",
    }
}

trait SketchElem: DeviceRepr + Copy + Send + Sync + 'static {
    const DTYPE: SketchDType;
}
impl SketchElem for u16 {
    const DTYPE: SketchDType = SketchDType::U16;
}
impl SketchElem for u32 {
    const DTYPE: SketchDType = SketchDType::U32;
}
impl SketchElem for u64 {
    const DTYPE: SketchDType = SketchDType::U64;
}

/// Kernel(s): compute a (bw×bh) tile of normalized Hamming distances.
/// sketches: [n*k] row-major IDs (u16/u32/u64 depending on dtype)
/// out: [bw*bh] row-major, leading dim = bh
///
/// Notes:
/// - `hamming_tile` is the generic kernel (used for u64; also works for u16/u32 but is slower).
/// - `hamming_tile_u16_packed` packs 4×u16 into one u64 lane and counts mismatching u16 lanes
///   via bit tricks + popcount.
/// - `hamming_tile_u32_packed` packs 2×u32 into one u64 lane and counts mismatching u32 lanes
///   via simple 32-bit half checks.
/// - Packed kernels use u64 shared memory to reduce bandwidth pressure.
/// NOTE: distances are `float` (f32) here.

#[cfg(feature = "cuda")]
const KERNEL_SRC: &str = include_str!("kernels/hamming.hip");

/// How many GPU devices are visible.
pub fn device_count() -> Result<usize> {
    Ok(GpuContext::device_count()? as usize)
}

/// A register tile changes the number of outputs per workgroup independently
/// of its thread count. Keep kernel selection, LDS and grid geometry together.
#[derive(Clone, Copy)]
struct HammingPlan {
    name: &'static str,
    threads: (usize, usize),
    outputs: (usize, usize),
    shared_bytes: u32,
}

impl HammingPlan {
    fn select(dtype: SketchDType, k: usize) -> Result<Self> {
        #[cfg(feature = "rocm")]
        let x = {
            let auto = match std::env::var_os("DARTUNIFRAC_ROCM_KERNEL").as_deref() {
                None => true,
                Some(v) if v == "auto" => true,
                Some(v) if v == "legacy" => false,
                _ => bail!("DARTUNIFRAC_ROCM_KERNEL must be auto or legacy"),
            };
            if auto && matches!(dtype, SketchDType::U16) && k == 2048 {
                return Ok(Self {
                    name: "hamming_tile_u16_4x4_2048",
                    threads: (16, 16),
                    outputs: (64, 64),
                    // Two panels of 64 sketches, 16 u64 words + one pad.
                    shared_bytes: 2 * 64 * 17 * 8,
                });
            }
            match std::env::var_os("DARTUNIFRAC_ROCM_BLOCK_X").as_deref() {
                None if matches!(dtype, SketchDType::U16) => 32,
                None => 64,
                Some(v) if v == "32" => 32,
                Some(v) if v == "64" => 64,
                _ => bail!("DARTUNIFRAC_ROCM_BLOCK_X must be 32 or 64"),
            }
        };
        #[cfg(feature = "cuda")]
        let x = {
            let _ = k;
            64
        };
        Ok(Self {
            name: kernel_name_for(dtype),
            threads: (x, 8),
            outputs: (x, 8),
            shared_bytes: ((x + 8) * 65 * 8) as u32,
        })
    }

    fn config(self, rows: usize, cols: usize) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (
                cols.div_ceil(self.outputs.0) as u32,
                rows.div_ceil(self.outputs.1) as u32,
                1,
            ),
            block_dim: (self.threads.0 as u32, self.threads.1 as u32, 1),
            shared_mem_bytes: self.shared_bytes,
        }
    }
}

// Each launch packs its output with no gap between rows. Copy just that
// prefix, even when the reusable scratch buffer is sized for a much bigger tile.
#[cfg(feature = "rocm")]
fn download_tile(
    stream: &GpuContext,
    device: &DeviceSlice<f32>,
    host: &mut [f32],
    len: usize,
) -> Result<()> {
    if len == host.len() {
        stream.memcpy_dtoh(device, host)
    } else {
        stream.memcpy_prefix_dtoh(device, &mut host[..len])
    }
}

#[cfg(feature = "cuda")]
fn download_tile(
    stream: &Arc<cudarc::driver::CudaStream>,
    device: &DeviceSlice<f32>,
    host: &mut [f32],
    len: usize,
) -> Result<()> {
    stream.memcpy_dtoh(&device.slice(..len), &mut host[..len])?;
    stream.synchronize()?;
    Ok(())
}

/// A GPU job owns the row segments for its upper tile and its transpose.
/// On the diagonal both halves live in `upper`. All splits are safe Rust,
/// so neither GPU workers nor Rayon tasks can alias another worker's writes.
struct MatrixTile<'a> {
    i0: usize,
    j0: usize,
    upper: Vec<&'a mut [f32]>,
    lower: Vec<&'a mut [f32]>,
}

fn matrix_tiles(out: &mut [f32], n: usize, side: usize) -> Vec<MatrixTile<'_>> {
    let nb = n.div_ceil(side);
    let mut cells: Vec<Vec<&mut [f32]>> = (0..nb * nb)
        .map(|idx| Vec::with_capacity(side.min(n - (idx / nb) * side)))
        .collect();
    for (i, row) in out.chunks_exact_mut(n).enumerate() {
        let base = (i / side) * nb;
        for (bj, part) in row.chunks_mut(side).enumerate() {
            cells[base + bj].push(part);
        }
    }
    let mut jobs = Vec::with_capacity(nb * (nb + 1) / 2);
    for bi in 0..nb {
        for bj in bi..nb {
            jobs.push(MatrixTile {
                i0: bi * side,
                j0: bj * side,
                upper: std::mem::take(&mut cells[bi * nb + bj]),
                lower: if bi == bj {
                    Vec::new()
                } else {
                    std::mem::take(&mut cells[bj * nb + bi])
                },
            });
        }
    }
    // Pop large rectangles first, leaving short edge tiles to balance the tail.
    jobs.sort_unstable_by_key(|job| {
        let rows = job.upper.len();
        let cols = job.upper[0].len();
        if job.i0 == job.j0 {
            rows * (rows - 1) / 2
        } else {
            rows * cols
        }
    });
    jobs
}

#[inline]
fn normalize(d: f32) -> f32 {
    if d < 2.0 { d / (2.0 - d) } else { 1.0 }
}

impl MatrixTile<'_> {
    fn store(&mut self, data: &mut [f32], weighted: bool) {
        let rows = self.upper.len();
        let cols = self.upper[0].len();
        let diagonal = self.i0 == self.j0;
        assert_eq!(data.len(), rows * cols);

        // Only the strict upper half is defined on diagonal launches. Keep
        // normalized values in the scratch tile to reuse in the transpose.
        self.upper
            .par_iter_mut()
            .zip(data.par_chunks_exact_mut(cols))
            .enumerate()
            .for_each(|(i, (dst, src))| {
                let start = if diagonal {
                    dst[i] = 0.0;
                    i + 1
                } else {
                    0
                };
                if weighted {
                    for value in &mut src[start..] {
                        *value = normalize(*value);
                    }
                }
                dst[start..].copy_from_slice(&src[start..]);
            });

        // Each task owns 32 consecutive destination rows. Read short contiguous
        // segments from the source and flush contiguous runs to the mirror.
        const B: usize = 32;
        let mirror = if diagonal {
            &mut self.upper
        } else {
            &mut self.lower
        };
        mirror
            .par_chunks_mut(B)
            .enumerate()
            .for_each(|(band, dst)| {
                let j = band * B;
                let width = dst.len();
                let stop = if diagonal { j + width - 1 } else { rows };
                let mut buf = [[0.0f32; B]; B];
                for i in (0..stop).step_by(B) {
                    let height = B.min(stop - i);
                    for r in 0..height {
                        let offset = (i + r) * cols + j;
                        let start = if diagonal {
                            (i + r + 1).saturating_sub(j)
                        } else {
                            0
                        };
                        for c in start..width {
                            buf[c][r] = data[offset + c];
                        }
                    }
                    for (c, row) in dst.iter_mut().enumerate() {
                        let count = if diagonal {
                            height.min(j + c - i)
                        } else {
                            height
                        };
                        row[i..i + count].copy_from_slice(&buf[c][..count]);
                    }
                }
            });
    }
}

/// Full in-memory matrix. Scoped workers borrow the sketches directly and
/// reuse one device buffer and one host buffer each for all their tiles.
fn pairwise_hamming_multi_gpu<T: SketchElem>(
    sketches_flat: &[T],
    n: usize,
    k: usize,
    out: &mut [f32],
    block_rows: usize,
    weighted: bool,
) -> Result<()> {
    if n == 0 || k == 0 || block_rows == 0 || n > i32::MAX as usize || k > i32::MAX as usize {
        bail!("Invalid GPU dimensions n={n} k={k} block_rows={block_rows}");
    }
    if n.checked_mul(k) != Some(sketches_flat.len()) || n.checked_mul(n) != Some(out.len()) {
        bail!("GPU matrix or sketch buffer length mismatch (n={n}, k={k})");
    }
    let ng = device_count()?;
    if ng == 0 {
        bail!("No GPU devices available");
    }
    let side = block_rows.min(n).min(if ng == 1 { 4096 } else { 8192 });
    #[cfg(feature = "rocm")]
    let side = if let Some(value) = std::env::var_os("DARTUNIFRAC_ROCM_TILE_ROWS") {
        let requested = value
            .to_str()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|v| (1..=8192).contains(v))
            .context("DARTUNIFRAC_ROCM_TILE_ROWS must be between 1 and 8192")?;
        requested.min(side)
    } else {
        side
    };

    let plan = HammingPlan::select(T::DTYPE, k)?;
    let image = kernel_image(T::DTYPE)?;
    let jobs = matrix_tiles(out, n, side);
    let workers = ng.min(jobs.len());
    info!(
        "GPU matrix n={n} k={k} kernel={} tile_rows={side} tiles={} workers={workers}",
        plan.name,
        jobs.len()
    );
    let queue = std::sync::Mutex::new(jobs);
    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::new();
        for dev_id in 0..workers {
            let image = Clone::clone(&image);
            let queue = &queue;
            handles.push(scope.spawn(move || {
                let inner = || -> Result<()> {
                    let start = Instant::now();
                    let ctx = GpuContext::new(dev_id)?;
                    let stream = ctx.default_stream();
                    let module = ctx.load_module(image)?;
                    let func = module.load_function(plan.name)?;
                    let d_sketches = stream.clone_htod(sketches_flat)?;
                    let mut d_tile: DeviceSlice<f32> = stream.alloc_zeros(side * side)?;
                    let mut h_tile = vec![0.0f32; side * side];
                    let setup = start.elapsed();
                    let mut launched = Duration::ZERO;
                    let mut downloaded = Duration::ZERO;
                    let mut assembled = Duration::ZERO;
                    let mut tiles = 0;
                    let n_i32 = n as i32;
                    let k_i32 = k as i32;
                    let only_upper = 1i32;
                    loop {
                        // Drop the queue lock before launching or waiting on Rayon.
                        let job = queue.lock().unwrap().pop();
                        let Some(mut job) = job else { break };
                        let bw = job.upper.len();
                        let bh = job.upper[0].len();
                        let i0 = job.i0 as i32;
                        let j0 = job.j0 as i32;
                        let rows = bw as i32;
                        let cols = bh as i32;

                        let t = Instant::now();
                        let mut launch = stream.launch_builder(&func);
                        launch.arg(&d_sketches);
                        launch.arg(&n_i32);
                        launch.arg(&k_i32);
                        launch.arg(&i0);
                        launch.arg(&j0);
                        launch.arg(&rows);
                        launch.arg(&cols);
                        launch.arg(&mut d_tile);
                        launch.arg(&only_upper);
                        // SAFETY: all kernel variants have the same argument ABI.
                        // Each job fits in both buffers and is inside the n-by-n matrix.
                        unsafe { launch.launch(plan.config(bw, bh)) }?;
                        launched += t.elapsed();

                        let t = Instant::now();
                        download_tile(&stream, &d_tile, &mut h_tile, bw * bh)?;
                        downloaded += t.elapsed();

                        let t = Instant::now();
                        job.store(&mut h_tile[..bw * bh], weighted);
                        assembled += t.elapsed();
                        tiles += 1;
                    }
                    info!("GPU worker {dev_id} tiles={tiles} setup={} ms launch={} ms download={} ms assembly={} ms",
                        setup.as_millis(), launched.as_millis(), downloaded.as_millis(), assembled.as_millis());
                    Ok(())
                };
                inner().with_context(|| format!("GPU worker on device {dev_id} failed"))
            }));
        }
        for handle in handles {
            handle
                .join()
                .map_err(|_| anyhow::anyhow!("GPU worker panicked"))??;
        }
        Ok(())
    })
}

fn write_matrix_streaming_gpu_single<T: SketchElem>(
    names: &[String],
    sketches_flat: &[T], // [n*k], row-major
    n: usize,
    k: usize,
    path: &str,
    compress: bool,
    weighted_normalized: bool,
    tile_cols: usize,
    tile_rows: usize,
    gpu_id: usize,
) -> Result<()> {
    let ctx = GpuContext::new(gpu_id)?;
    let stream = ctx.default_stream();

    let plan = HammingPlan::select(T::DTYPE, k)?;
    let image = kernel_image(T::DTYPE)?;
    let module = ctx.load_module(image)?;
    let func_name = plan.name;
    let func = module.load_function(func_name)?;

    // Upload sketches once
    let d_sketches: DeviceSlice<T> = stream.clone_htod(sketches_flat)?;

    // Writer (optional zstd)
    let mut writer: Box<dyn std::io::Write> = if compress {
        let file = std::fs::File::create(path)?;
        let mut enc = zstd::Encoder::new(file, 0)?;
        let zstd_threads = rayon::current_num_threads() as u32;
        if zstd_threads > 1 {
            enc.multithread(zstd_threads)?;
        }
        Box::new(std::io::BufWriter::with_capacity(
            16 << 20,
            enc.auto_finish(),
        ))
    } else {
        Box::new(std::io::BufWriter::with_capacity(
            16 << 20,
            std::fs::File::create(path)?,
        ))
    };

    // Header
    writer.write_all(b"")?;
    for name in names {
        writer.write_all(b"\t")?;
        writer.write_all(name.as_bytes())?;
    }
    writer.write_all(b"\n")?;

    let n_i32 = n as i32;
    let k_i32 = k as i32;
    let only_upper_i32 = 0i32;

    let mut tile_rows = tile_rows.min(n);
    if tile_rows == 0 {
        tile_rows = 1;
    }
    let bh_max = tile_cols.min(n);

    let mut d_tile: DeviceSlice<f32> = stream.alloc_zeros(tile_rows * bh_max)?;
    let mut h_tile = vec![0.0f32; tile_rows * bh_max];

    info!(
        "gpu-streaming(single): n={} k={} tile_rows={} tile_cols={} (scratch≈{:.2} MiB) dtype={:?} kernel={}",
        n,
        k,
        tile_rows,
        tile_cols,
        (tile_rows * bh_max * std::mem::size_of::<f32>()) as f64 / (1024.0 * 1024.0),
        T::DTYPE,
        func_name
    );

    let mut fmt = ryu::Buffer::new();

    let mut i0 = 0usize;
    while i0 < n {
        let bw = (n - i0).min(tile_rows);

        let block_start = Instant::now();
        info!(
            "gpu-streaming(single): row-block i0={}..{} (bw={}) compute start",
            i0,
            i0 + bw,
            bw
        );

        let mut lines: Vec<String> = (0..bw)
            .map(|ii| {
                let mut s = String::with_capacity(64);
                s.push_str(&names[i0 + ii]);
                s
            })
            .collect();

        let mut j0 = 0usize;
        while j0 < n {
            let bh = (n - j0).min(tile_cols);

            let cfg = plan.config(bw, bh);

            let i0_i32 = i0 as i32;
            let j0_i32 = j0 as i32;
            let bw_i32 = bw as i32;
            let bh_i32 = bh as i32;

            let mut launch = stream.launch_builder(&func);
            launch.arg(&d_sketches);
            launch.arg(&n_i32);
            launch.arg(&k_i32);
            launch.arg(&i0_i32);
            launch.arg(&j0_i32);
            launch.arg(&bw_i32);
            launch.arg(&bh_i32);
            launch.arg(&mut d_tile);
            launch.arg(&only_upper_i32);

            unsafe { launch.launch(cfg) }?;
            download_tile(&stream, &d_tile, &mut h_tile, bw * bh)?;

            // reserve once per tile append to reduce realloc churn
            let reserve_hint = bh.saturating_mul(12);

            for ii in 0..bw {
                let line = &mut lines[ii];
                line.reserve(reserve_hint);

                let row_off = ii * bh;
                let gi = i0 + ii;

                for jj in 0..bh {
                    let gj = j0 + jj;
                    let mut d = if gi == gj {
                        0.0f32
                    } else {
                        h_tile[row_off + jj]
                    };

                    if weighted_normalized {
                        d = normalize(d);
                    }

                    line.push('\t');
                    line.push_str(fmt.format_finite(d));
                }
            }

            j0 += bh;
        }

        let compute_ms = block_start.elapsed().as_millis();
        info!(
            "gpu-streaming(single): row-block i0={}..{} compute+gather done in {} ms",
            i0,
            i0 + bw,
            compute_ms
        );

        let io_start = Instant::now();
        for s in lines {
            writer.write_all(s.as_bytes())?;
            writer.write_all(b"\n")?;
        }
        let io_ms = io_start.elapsed().as_millis();
        info!(
            "gpu-streaming(single): row-block i0={}..{} IO(write) done in {} ms",
            i0,
            i0 + bw,
            io_ms
        );

        i0 += bw;
    }

    writer.flush()?;
    Ok(())
}

/// Multi-GPU compute & streaming writer:
/// Each GPU processes blocks of rows in a block-strided fashion
/// and sends completed lines to a single writer thread that writes in-order.
fn write_matrix_streaming_gpu_multi<T: SketchElem>(
    names: &[String],
    sketches_flat: &[T], // [n*k], row-major
    n: usize,
    k: usize,
    path: &str,
    compress: bool,
    weighted_normalized: bool,
    tile_cols: usize,
    tile_rows: usize,
    devices: &[usize],
) -> Result<()> {
    let ng = devices.len().max(1);

    let names_arc = Arc::new(names.to_vec());

    // Prepare the device image once, shared across worker threads
    let plan = HammingPlan::select(T::DTYPE, k)?;
    let image = Arc::new(kernel_image(T::DTYPE)?);

    let (tx, rx) = mpsc::sync_channel::<(usize, String)>(ng * 2);

    let names_for_writer = Arc::clone(&names_arc);
    let path_str = path.to_string();
    let writer_handle = std::thread::spawn(move || -> Result<()> {
        let mut writer: Box<dyn std::io::Write> = if compress {
            let file = std::fs::File::create(&path_str)?;
            let mut enc = zstd::Encoder::new(file, 0)?;
            let zstd_threads = rayon::current_num_threads() as u32;
            if zstd_threads > 1 {
                enc.multithread(zstd_threads)?;
            }
            Box::new(std::io::BufWriter::with_capacity(
                16 << 20,
                enc.auto_finish(),
            ))
        } else {
            Box::new(std::io::BufWriter::with_capacity(
                16 << 20,
                std::fs::File::create(&path_str)?,
            ))
        };

        let t_writer_start = Instant::now();

        writer.write_all(b"")?;
        for name in &*names_for_writer {
            writer.write_all(b"\t")?;
            writer.write_all(name.as_bytes())?;
        }
        writer.write_all(b"\n")?;

        let mut next = 0usize;
        let mut stash: BTreeMap<usize, String> = BTreeMap::new();
        while next < names_for_writer.len() {
            let (i, line) = rx
                .recv()
                .context("GPU workers stopped before all rows were written")?;
            stash.insert(i, line);
            while let Some(line) = stash.remove(&next) {
                writer.write_all(line.as_bytes())?;
                next += 1;
            }
        }
        writer.flush()?;

        let writer_ms = t_writer_start.elapsed().as_millis();
        info!(
            "gpu-streaming(multi): writer finished all {} rows in {} ms",
            names_for_writer.len(),
            writer_ms
        );
        Ok(())
    });

    let compute = std::thread::scope(|scope| -> Result<()> {
        let mut workers = Vec::new();
        for (widx, &dev_id) in devices.iter().enumerate() {
            let tx = tx.clone();
            let names = Arc::clone(&names_arc);
            let image = Arc::clone(&image);

            workers.push(scope.spawn(move || {
                let inner = || -> Result<()> {
                    let ctx = GpuContext::new(dev_id)?;
                    let stream = ctx.default_stream();

                    let module = ctx.load_module(Clone::clone(image.as_ref()))?;
                    let func_name = plan.name;
                    let func = module.load_function(func_name)?;

                    let d_sketches: DeviceSlice<T> = stream.clone_htod(sketches_flat)?;

                    let n_i32 = n as i32;
                    let k_i32 = k as i32;
                    let only_upper_i32 = 0i32;

                    let mut tile_rows = tile_rows.min(n);
                    if tile_rows == 0 {
                        tile_rows = 1;
                    }
                    let bh_max = tile_cols.min(n);

                    let mut d_tile: DeviceSlice<f32> = stream.alloc_zeros(tile_rows * bh_max)?;
                    let mut h_tile = vec![0.0f32; tile_rows * bh_max];

                    let devs = devices.len().max(1);
                    let mut fmt = ryu::Buffer::new();

                    info!(
                        "gpu-streaming(multi): dev {} starting, n={} k={} tile_rows={} tile_cols={} (scratch≈{:.2} MiB) dtype={:?} kernel={}",
                        dev_id,
                        n,
                        k,
                        tile_rows,
                        tile_cols,
                        (tile_rows * bh_max * std::mem::size_of::<f32>()) as f64 / (1024.0 * 1024.0),
                        T::DTYPE,
                        func_name
                    );

                    let mut i0 = widx * tile_rows;
                    while i0 < n {
                        let bw = (n - i0).min(tile_rows);

                        let block_start = Instant::now();
                        info!(
                            "gpu-streaming(multi): dev {} row-block i0={}..{} (bw={}) compute start",
                            dev_id,
                            i0,
                            i0 + bw,
                            bw
                        );

                        let mut lines: Vec<String> = (0..bw)
                            .map(|ii| {
                                let mut s = String::with_capacity(64);
                                s.push_str(&names[i0 + ii]);
                                s
                            })
                            .collect();

                        let mut j0 = 0usize;
                        while j0 < n {
                            let bh = (n - j0).min(tile_cols);

                            let cfg = plan.config(bw, bh);

                            let i0_i32 = i0 as i32;
                            let j0_i32 = j0 as i32;
                            let bw_i32 = bw as i32;
                            let bh_i32 = bh as i32;

                            let mut launch = stream.launch_builder(&func);
                            launch.arg(&d_sketches);
                            launch.arg(&n_i32);
                            launch.arg(&k_i32);
                            launch.arg(&i0_i32);
                            launch.arg(&j0_i32);
                            launch.arg(&bw_i32);
                            launch.arg(&bh_i32);
                            launch.arg(&mut d_tile);
                            launch.arg(&only_upper_i32);

                            unsafe { launch.launch(cfg) }?;
                            download_tile(&stream, &d_tile, &mut h_tile, bw * bh)?;

                            let reserve_hint = bh.saturating_mul(12);

                            for ii in 0..bw {
                                let line = &mut lines[ii];
                                line.reserve(reserve_hint);

                                let row_off = ii * bh;
                                let gi = i0 + ii;

                                for jj in 0..bh {
                                    let gj = j0 + jj;
                                    let mut d =
                                        if gi == gj { 0.0f32 } else { h_tile[row_off + jj] };

                                    if weighted_normalized {
                                        d = normalize(d);
                                    }

                                    line.push('\t');
                                    line.push_str(fmt.format_finite(d));
                                }
                            }

                            j0 += bh;
                        }

                        let compute_ms = block_start.elapsed().as_millis();
                        info!(
                            "gpu-streaming(multi): dev {} row-block i0={}..{} compute+gather done in {} ms",
                            dev_id,
                            i0,
                            i0 + bw,
                            compute_ms
                        );

                        let send_start = Instant::now();
                        for ii in 0..bw {
                            let i = i0 + ii;
                            let mut s = std::mem::take(&mut lines[ii]); // move String out
                            s.push('\n');
                            tx.send((i, s)).context("GPU streaming writer stopped")?;
                        }
                        let send_ms = send_start.elapsed().as_millis();
                        info!(
                            "gpu-streaming(multi): dev {} row-block i0={}..{} enqueue/send done in {} ms",
                            dev_id,
                            i0,
                            i0 + bw,
                            send_ms
                        );

                        i0 = i0.saturating_add(tile_rows * devs);
                    }

                    Ok(())
                };

                inner().with_context(|| format!("GPU worker on device {dev_id} failed"))
            }));
        }
        for worker in workers {
            worker
                .join()
                .map_err(|_| anyhow::anyhow!("GPU worker panicked"))??;
        }
        Ok(())
    });

    // Close the channel and reap the writer even if HIP rejected a launch.
    drop(tx);
    let written = writer_handle
        .join()
        .map_err(|_| anyhow::anyhow!("writer thread panicked"))?;
    compute?;
    written
}

/// GPU compute and streaming write:
/// - if >=2 GPUs detected: multi-GPU streaming across all devices
/// - if 1 GPU: single-GPU streaming on device 0
fn write_matrix_streaming_gpu_auto<T: SketchElem>(
    names: &[String],
    sketches_flat: &[T],
    n: usize,
    k: usize,
    path: &str,
    compress: bool,
    weighted_normalized: bool,
    tile_cols: usize,
    tile_rows: usize,
) -> Result<()> {
    if n == 0
        || k == 0
        || n > i32::MAX as usize
        || k > i32::MAX as usize
        || names.len() != n
        || n.checked_mul(k) != Some(sketches_flat.len())
    {
        bail!("Invalid GPU streaming dimensions or sketch buffer (n={n}, k={k})");
    }
    if tile_cols == 0 || tile_rows == 0 {
        bail!("GPU streaming tile dimensions must be positive");
    }
    let ng = device_count()?;
    if ng == 0 {
        bail!("GPU streaming requested but no GPU devices are available");
    } else if ng == 1 {
        write_matrix_streaming_gpu_single(
            names,
            sketches_flat,
            n,
            k,
            path,
            compress,
            weighted_normalized,
            tile_cols,
            tile_rows,
            0,
        )
    } else {
        let devices: Vec<usize> = (0..ng).collect();
        write_matrix_streaming_gpu_multi(
            names,
            sketches_flat,
            n,
            k,
            path,
            compress,
            weighted_normalized,
            tile_cols,
            tile_rows,
            &devices,
        )
    }
}

pub fn pairwise_hamming_multi_gpu_u16(
    sketches: &[u16],
    n: usize,
    k: usize,
    out: &mut [f32],
    block_rows: usize,
    weighted: bool,
) -> Result<()> {
    pairwise_hamming_multi_gpu::<u16>(sketches, n, k, out, block_rows, weighted)
}

pub fn pairwise_hamming_multi_gpu_u32(
    sketches: &[u32],
    n: usize,
    k: usize,
    out: &mut [f32],
    block_rows: usize,
    weighted: bool,
) -> Result<()> {
    pairwise_hamming_multi_gpu::<u32>(sketches, n, k, out, block_rows, weighted)
}

pub fn pairwise_hamming_multi_gpu_u64(
    sketches: &[u64],
    n: usize,
    k: usize,
    out: &mut [f32],
    block_rows: usize,
    weighted: bool,
) -> Result<()> {
    pairwise_hamming_multi_gpu::<u64>(sketches, n, k, out, block_rows, weighted)
}

pub fn write_matrix_streaming_gpu_auto_u16(
    names: &[String],
    sketches: &[u16],
    n: usize,
    k: usize,
    path: &str,
    compress: bool,
    weighted: bool,
    tile_cols: usize,
    tile_rows: usize,
) -> Result<()> {
    write_matrix_streaming_gpu_auto::<u16>(
        names, sketches, n, k, path, compress, weighted, tile_cols, tile_rows,
    )
}

pub fn write_matrix_streaming_gpu_auto_u32(
    names: &[String],
    sketches: &[u32],
    n: usize,
    k: usize,
    path: &str,
    compress: bool,
    weighted: bool,
    tile_cols: usize,
    tile_rows: usize,
) -> Result<()> {
    write_matrix_streaming_gpu_auto::<u32>(
        names, sketches, n, k, path, compress, weighted, tile_cols, tile_rows,
    )
}

pub fn write_matrix_streaming_gpu_auto_u64(
    names: &[String],
    sketches: &[u64],
    n: usize,
    k: usize,
    path: &str,
    compress: bool,
    weighted: bool,
    tile_cols: usize,
    tile_rows: usize,
) -> Result<()> {
    write_matrix_streaming_gpu_auto::<u64>(
        names, sketches, n, k, path, compress, weighted, tile_cols, tile_rows,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assemble_partial_and_diagonal_tiles() {
        // The launch may leave the diagonal and lower half stale. NaNs in
        // those slots catch accidental reads even when the buffer is reused.
        let value = |i: usize, j: usize| ((i * 37 + j * 13) % 2049) as f32 / 2048.0;
        for (n, side) in [
            (1, 1),
            (31, 16),
            (32, 32),
            (33, 32),
            (64, 64),
            (67, 65),
            (129, 64),
            (133, 65),
            (257, 97),
            (1025, 512),
        ] {
            for weighted in [false, true] {
                let mut out = vec![f32::NAN; n * n];
                let jobs = matrix_tiles(&mut out, n, side);
                jobs.into_par_iter().for_each(|mut job| {
                    let rows = job.upper.len();
                    let cols = job.upper[0].len();
                    let mut data = vec![f32::NAN; rows * cols];
                    for i in 0..rows {
                        for j in 0..cols {
                            if job.i0 + i < job.j0 + j {
                                data[i * cols + j] = value(job.i0 + i, job.j0 + j);
                            }
                        }
                    }
                    job.store(&mut data, weighted);
                });
                for (idx, &actual) in out.iter().enumerate() {
                    let (i, j) = (idx / n, idx % n);
                    let d = if i == j {
                        0.0
                    } else {
                        value(i.min(j), i.max(j))
                    };
                    let expected = if weighted { d / (2.0 - d) } else { d };
                    assert_eq!(actual.to_bits(), expected.to_bits(), "n={n} i={i} j={j}");
                }
            }
        }
    }
}
