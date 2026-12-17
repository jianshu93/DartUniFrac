//! stripe_cu.rs
//! CUDA and ROCm offload for Striped UniFrac (unweighted + weighted normalized only).
//!
//! This version:
//! - Keeps the existing unweighted tile kernel.
//! - Uses a weighted normalized GPU path based on diagonal distance stripes and branch batches.
//! - Avoids sparse atomics and avoids per-rectangular-tile row-map rebuild/copy.
//! - Uses the min-sum identity:
//!     den(i,j) = sample_sum[i] + sample_sum[j]
//!     d(i,j) = 1 - 2 * sum_v(len[v] * min(p[v,i], p[v,j])) / den(i,j)
//!
//! NOTE:
//! - Requires the cuda or rocm feature.
//! - Weighted GPU assumes normalized weighted UniFrac (alpha=1).

#[cfg(feature = "cuda")]
use cudarc::driver::{CudaContext as GpuContext, CudaSlice as DeviceSlice, LaunchConfig, PushKernelArg};
#[cfg(feature = "rocm")]
use crate::rocm::{GpuContext, DeviceSlice, LaunchConfig};
use anyhow::{bail, Context, Result};
use bitvec::{order::Lsb0, vec::BitVec};
use log::info;
use rayon::prelude::*;
use std::ptr::NonNull;
use crate::stripe_common::{
    InputTable, Stripe, build_stripe_csr_compact, build_stripe_dense_compact,
    scatter_upper_matrix_to_host,
    DistPtr, build_unweighted_node_bits_and_active, extract_words_into,
    merge_union_sorted_usize, see_scatter_tile_to_host,
};
use std::sync::Arc;
use std::thread;
use std::time::Instant;


// Options / Inputs 

#[derive(Clone, Debug)]
pub struct GpuOptions {
    pub devices: Vec<usize>,
    pub block_rows: usize,
    pub block_dim_x: u32,
    pub block_dim_y: u32,
}

impl Default for GpuOptions {
    fn default() -> Self {
        Self {
            devices: Vec::new(),
            block_rows: 1024,
            block_dim_x: 16,
            block_dim_y: 16,
        }
    }
}

pub fn device_count() -> Result<usize> {
    Ok(GpuContext::device_count()? as usize)
}


// Public API: Unweighted GPU

pub fn unifrac_striped_unweighted_gpu(
    post: &[usize],
    kids: &[Vec<usize>],
    lens: &[f32],
    leaf_ids: &[usize],
    masks: Vec<BitVec<u8, Lsb0>>,
    opts: GpuOptions,
) -> Result<Vec<f64>> {
    let t_all = Instant::now();
    let nsamp = masks.len();
    if nsamp == 0 {
        return Ok(Vec::new());
    }

    let (node_bits, active_per_strip, blk) =
        build_unweighted_node_bits_and_active(post, kids, lens, leaf_ids, masks)?;

    let nblk = (nsamp + blk - 1) / blk;
    let pairs: Vec<(usize, usize)> = (0..nblk)
        .flat_map(|bi| (bi..nblk).map(move |bj| (bi, bj)))
        .collect();

    let mut dist = vec![0.0f64; nsamp.checked_mul(nsamp).context("matrix size overflow")?];
    let out_ptr: DistPtr = DistPtr(NonNull::new(dist.as_mut_ptr()).unwrap());

    let devices = pick_devices(&opts, pairs.len())?;
    if devices.is_empty() {
        bail!("GPU requested but no GPU devices available");
    }

    info!(
        "GPU(unweighted): nsamp={} blk={} nblk={} tiles={} visible_gpus={} using_gpus={:?}",
        nsamp,
        blk,
        nblk,
        pairs.len(),
        device_count().unwrap_or(0),
        devices
    );

    let image = Arc::new(kernel_image()?);

    let node_bits = Arc::new(node_bits);
    let active_per_strip = Arc::new(active_per_strip);
    let lens_arc = Arc::new(lens.to_vec());
    let pairs = Arc::new(pairs);

    let ng = devices.len();

    thread::scope(|scope| -> Result<()> {
        let mut workers = Vec::new();
        for (widx, &dev_id) in devices.iter().enumerate() {
            let pairs = Arc::clone(&pairs);
            let node_bits = Arc::clone(&node_bits);
            let active_per_strip = Arc::clone(&active_per_strip);
            let lens_arc = Arc::clone(&lens_arc);
            let image = Arc::clone(&image);

            workers.push(scope.spawn(move || {
                let inner = || -> Result<()> {
                    let ctx = GpuContext::new(dev_id)?;
                    let stream = ctx.default_stream();

                    let module = ctx.load_module(Clone::clone(image.as_ref()))?;
                    let f_unw = module
                        .load_function("unifrac_unweighted_tile_u64")
                        .context("load kernel unifrac_unweighted_tile_u64")?;

                    // Output tile buffer: blk*blk (max)
                    let max_elems = blk * blk;
                    let mut d_out: DeviceSlice<f32> = stream.alloc_zeros(max_elems)?;
                    let mut h_out = vec![0.0f32; max_elems];

                    let n_i32 = nsamp as i32;

                    for (tix, &(bi, bj)) in pairs.iter().enumerate() {
                        if tix % ng != widx {
                            continue;
                        }

                        let i0 = bi * blk;
                        let i1 = ((bi + 1) * blk).min(nsamp);
                        let j0 = bj * blk;
                        let j1 = ((bj + 1) * blk).min(nsamp);

                        let bw = i1 - i0;
                        let bh = j1 - j0;
                        if bw == 0 || bh == 0 {
                            continue;
                        }

                        let nodes_u =
                            merge_union_sorted_usize(&active_per_strip[bi], &active_per_strip[bj]);
                        if nodes_u.is_empty() {
                            continue;
                        }

                        let words_a = (bw + 63) >> 6;
                        let words_b = (bh + 63) >> 6;

                        let mut bits_a = vec![0u64; nodes_u.len() * words_a];
                        let mut bits_b = vec![0u64; nodes_u.len() * words_b];
                        let mut lens_v = vec![0f32; nodes_u.len()];

                        for (ni, &v) in nodes_u.iter().enumerate() {
                            lens_v[ni] = lens_arc[v];
                            let raw = node_bits[v].as_raw_slice();
                            extract_words_into(
                                raw,
                                i0,
                                bw,
                                &mut bits_a[ni * words_a..(ni + 1) * words_a],
                            );
                            extract_words_into(
                                raw,
                                j0,
                                bh,
                                &mut bits_b[ni * words_b..(ni + 1) * words_b],
                            );
                        }

                        // Per-tile allocs here are still present (bits_a/b + lens_v),
                        // but these are host-side; device allocs are via clone_htod.
                        // (If you want, we can also reuse d_bits buffers similarly.)
                        let d_bits_a: DeviceSlice<u64> = stream.clone_htod(bits_a.as_slice())?;
                        let d_bits_b: DeviceSlice<u64> = stream.clone_htod(bits_b.as_slice())?;
                        let d_lens: DeviceSlice<f32> = stream.clone_htod(lens_v.as_slice())?;

                        let num_nodes_i32 = nodes_u.len() as i32;
                        let words_a_i32 = words_a as i32;
                        let words_b_i32 = words_b as i32;
                        let i0_i32 = i0 as i32;
                        let j0_i32 = j0 as i32;
                        let bw_i32 = bw as i32;
                        let bh_i32 = bh as i32;
                        let only_upper_i32 = if bi == bj { 1i32 } else { 0i32 };

                        let cfg = LaunchConfig {
                            grid_dim: (
                                ((bh as u32 + opts.block_dim_x - 1) / opts.block_dim_x),
                                ((bw as u32 + opts.block_dim_y - 1) / opts.block_dim_y),
                                1,
                            ),
                            block_dim: (opts.block_dim_x, opts.block_dim_y, 1),
                            shared_mem_bytes: 0,
                        };

                        let mut launch = stream.launch_builder(&f_unw);
                        launch.arg(&d_bits_a);
                        launch.arg(&d_bits_b);
                        launch.arg(&d_lens);
                        launch.arg(&num_nodes_i32);
                        launch.arg(&words_a_i32);
                        launch.arg(&words_b_i32);
                        launch.arg(&n_i32);
                        launch.arg(&i0_i32);
                        launch.arg(&j0_i32);
                        launch.arg(&bw_i32);
                        launch.arg(&bh_i32);
                        launch.arg(&only_upper_i32);
                        launch.arg(&mut d_out);

                        unsafe { launch.launch(cfg) }?;
                        stream.memcpy_dtoh(&d_out, &mut h_out)?;

                        unsafe {
                            see_scatter_tile_to_host(out_ptr, &h_out, nsamp, i0, j0, bw, bh);
                        }
                    }

                    Ok(())
                };

                inner().with_context(|| format!("GPU worker on device {dev_id} failed"))
            }));
        }
        for worker in workers {
            worker.join().map_err(|_| anyhow::anyhow!("GPU worker panicked"))??;
        }
        Ok(())
    })?;

    info!(
        "GPU(unweighted): total wall time {} ms",
        t_all.elapsed().as_millis()
    );

    Ok(dist)
}

// Public API: Weighted GPU (normalized only)
//
// This version keeps the diagonal-distance-stripe structure, but fixes the
// previous dense branch-batch scan.  For each branch batch it builds a compact
// per-sample bitset over the branch rows in that batch.  A GPU thread assigned
// to sample pair (k,l) first intersects the two bitsets and only visits branch
// rows present in BOTH samples.  This preserves the normalized weighted UniFrac
// min-sum identity while avoiding a dense scan over every branch in every batch.
//
//   den(i,j) = sample_sum[i] + sample_sum[j]
//   d(i,j)   = 1 - 2 * Σ_v len[v] * min(p[v,i], p[v,j]) / den(i,j)
//
// Branches active in fewer than two samples are excluded from the shared-min
// accumulation, because min(p[v,i], p[v,j]) is always zero for those branches;
// they still contribute correctly to sample_sum and therefore to the denominator.

pub fn unifrac_striped_weighted_gpu(
    kids: &[Vec<usize>],
    lens: &[f32],
    leaf_ids: &[usize],
    row2leaf: &[Option<usize>],
    table: InputTable<'_>,
    nsamp: usize,
    col_sums: &[f64],
    opts: GpuOptions,
) -> Result<Vec<f64>> {
    let t_all = Instant::now();
    if nsamp == 0 {
        return Ok(Vec::new());
    }
    if col_sums.len() != nsamp {
        bail!(
            "col_sums length mismatch: got {}, expected {}",
            col_sums.len(),
            nsamp
        );
    }

    if nsamp == 1 {
        return Ok(vec![0.0]); // No off-diagonal work to dispatch.
    }
    let total = lens.len();

    // parent[]
    let parent: Vec<usize> = {
        let mut p = vec![usize::MAX; total];
        for v in 0..total {
            for &c in &kids[v] {
                p[c] = v;
            }
        }
        p
    };

    // Used only for one-time branch embedding construction.
    let blk = opts
        .block_rows
        .max(1)
        .min(nsamp)
        .next_power_of_two()
        .clamp(64, 4096);
    let nblk = (nsamp + blk - 1) / blk;

    let devices = pick_devices(&opts, nsamp.saturating_sub(1))?;
    if devices.is_empty() {
        bail!("GPU requested but no GPU devices available");
    }

    info!(
        "GPU(weighted diagonal-bitset): nsamp={} embed_blk={} nblk={} diag_stripes={} visible_gpus={} using_gpus={:?}",
        nsamp,
        blk,
        nblk,
        nsamp.saturating_sub(1),
        device_count().unwrap_or(0),
        devices
    );

    let image = kernel_image()?;

    let dense_counts: Option<Arc<Vec<Vec<f64>>>> = match table {
        InputTable::DenseCounts(c) => Some(Arc::new(c.to_vec())),
        _ => None,
    };
    let csr_pack: Option<(Arc<Vec<u32>>, Arc<Vec<u32>>, Arc<Vec<f64>>)> = match table {
        InputTable::Csr {
            indptr,
            indices,
            data,
        } => Some((
            Arc::new(indptr.to_vec()),
            Arc::new(indices.to_vec()),
            Arc::new(data.to_vec()),
        )),
        _ => None,
    };
    if dense_counts.is_none() && csr_pack.is_none() {
        bail!("invalid table mode");
    }

    let parent = Arc::new(parent);
    let leaf_ids = Arc::new(leaf_ids.to_vec());
    let row2leaf = Arc::new(row2leaf.to_vec());
    let col_sums = Arc::new(col_sums.to_vec());
    let lens_f32 = Arc::new(lens.to_vec());

    let t_stripes = Instant::now();
    let stripes: Vec<Stripe> = (0..nblk)
        .into_par_iter()
        .map(|bi| {
            let s0 = bi * blk;
            let s1 = ((bi + 1) * blk).min(nsamp);

            match (&dense_counts, &csr_pack) {
                (Some(c), _) => build_stripe_dense_compact(
                    c,
                    &row2leaf,
                    &leaf_ids,
                    &parent,
                    &col_sums,
                    s0,
                    s1,
                    total,
                ),
                (_, Some((ip, idx, dat))) => build_stripe_csr_compact(
                    ip,
                    idx,
                    dat,
                    &row2leaf,
                    &leaf_ids,
                    &parent,
                    &col_sums,
                    s0,
                    s1,
                    total,
                ),
                _ => unreachable!(),
            }
        })
        .collect();

    info!(
        "GPU(weighted diagonal-bitset): precomputed {} embedding stripes in {} ms",
        nblk,
        t_stripes.elapsed().as_millis()
    );

    // sample_sums[s] = Σ_v len[v] * p[v,s]
    // active_counts[v] = number of samples where branch v has p[v,s] > 0.
    let mut active_counts = vec![0u32; total];
    let mut sample_sums = vec![0.0f32; nsamp];
    for (bi, stripe) in stripes.iter().enumerate() {
        let s0 = bi * blk;
        let width = stripe.width;
        for (ri, &nid) in stripe.nodes.iter().enumerate() {
            let v = nid as usize;
            let len = lens_f32[v];
            if len <= 0.0 {
                continue;
            }
            let row0 = ri * width;
            for c in 0..width {
                let x = stripe.rows[row0 + c];
                if x > 0.0 {
                    active_counts[v] += 1;
                    sample_sums[s0 + c] += len * x;
                }
            }
        }
    }

    // Safe shared-min pruning: branches in only one sample can never have min>0
    // for any pair.  Their denominator contribution is already in sample_sums.
    let active_nodes: Vec<u32> = active_counts
        .iter()
        .enumerate()
        .filter_map(|(v, &cnt)| {
            if cnt >= 2 && lens_f32[v] > 0.0 {
                Some(v as u32)
            } else {
                None
            }
        })
        .collect();

    let skipped_singletons = active_counts
        .iter()
        .enumerate()
        .filter(|&(v, &cnt)| cnt == 1 && lens_f32[v] > 0.0)
        .count();

    let batch_var = if cfg!(feature = "rocm") {
        "UNIFRAC_ROCM_BRANCH_BATCH"
    } else {
        "UNIFRAC_CUDA_BRANCH_BATCH"
    };
    let branch_batch: usize = std::env::var(batch_var)
        .ok()
        .and_then(|x| x.parse::<usize>().ok())
        .unwrap_or(2048)
        .clamp(64, 16384);

    info!(
        "GPU(weighted diagonal-bitset): shared-min branches={} skipped_single_sample_branches={} branch_batch={}",
        active_nodes.len(),
        skipped_singletons,
        branch_batch
    );

    let stripes = Arc::new(stripes);
    let active_nodes = Arc::new(active_nodes);
    let sample_sums = Arc::new(sample_sums);
    let lens_f32 = Arc::clone(&lens_f32);

    let mut dist = vec![0.0f64; nsamp.checked_mul(nsamp).context("matrix size overflow")?];
    let out_ptr = DistPtr(NonNull::new(dist.as_mut_ptr()).unwrap());

    // Single-GPU resident output matrix.  Multiple GPUs would require splitting
    // diagonal ranges or reducing shared-min matrices, which is intentionally not
    // done here.
    let dev_id = devices[0];
    let ctx = GpuContext::new(dev_id)?;
    let stream = ctx.default_stream();
    let module = ctx.load_module(image)?;
    let f_accum = module
        .load_function("unifrac_weighted_diag_accum_minsum_bitset_f32")
        .context("load kernel unifrac_weighted_diag_accum_minsum_bitset_f32")?;
    let f_norm = module
        .load_function("unifrac_weighted_diag_normalize_f32")
        .context("load kernel unifrac_weighted_diag_normalize_f32")?;

    let matrix_elems = nsamp
        .checked_mul(nsamp)
        .context("nsamp*nsamp overflow for weighted GPU matrix")?;
    let mut d_shared: DeviceSlice<f32> = stream.alloc_zeros(matrix_elems)?;
    let d_sample_sums: DeviceSlice<f32> = stream.clone_htod(sample_sums.as_slice())?;

    let n_i32 = nsamp as i32;
    let block_x = opts.block_dim_x.max(1);
    let block_y = opts.block_dim_y.max(1);
    let diag_count = nsamp.saturating_sub(1) as u32;

    let t_batches = Instant::now();
    let nbatches = (active_nodes.len() + branch_batch - 1) / branch_batch;

    for b0 in (0..active_nodes.len()).step_by(branch_batch) {
        let b1 = (b0 + branch_batch).min(active_nodes.len());
        let cur = b1 - b0;
        let batch_id = b0 / branch_batch + 1;
        let words_per_sample = (cur + 63) >> 6;

        let mut h_emb = vec![0.0f32; cur * nsamp];
        let mut h_masks = vec![0u64; nsamp * words_per_sample];
        let mut h_lens = vec![0.0f32; cur];

        let mut local_of = vec![u32::MAX; total];
        for (local, &nid) in active_nodes[b0..b1].iter().enumerate() {
            let v = nid as usize;
            local_of[v] = local as u32;
            h_lens[local] = lens_f32[v];
        }

        // Dense values are still branch-major for coalesced-ish pair reads, but
        // the kernel uses h_masks to visit only common nonzero branch rows.
        for (bi, stripe) in stripes.iter().enumerate() {
            let s0 = bi * blk;
            let width = stripe.width;
            for (ri, &nid) in stripe.nodes.iter().enumerate() {
                let local = local_of[nid as usize];
                if local == u32::MAX {
                    continue;
                }
                let local = local as usize;
                let word = local >> 6;
                let bit = local & 63;
                let bit_mask = 1u64 << bit;
                let src0 = ri * width;
                let dst0 = local * nsamp + s0;
                h_emb[dst0..dst0 + width].copy_from_slice(&stripe.rows[src0..src0 + width]);
                for c in 0..width {
                    if stripe.rows[src0 + c] > 0.0 {
                        h_masks[(s0 + c) * words_per_sample + word] |= bit_mask;
                    }
                }
            }
        }

        let d_emb: DeviceSlice<f32> = stream.clone_htod(h_emb.as_slice())?;
        let d_lens_batch: DeviceSlice<f32> = stream.clone_htod(h_lens.as_slice())?;
        let d_masks: DeviceSlice<u64> = stream.clone_htod(h_masks.as_slice())?;

        let cur_i32 = cur as i32;
        let words_i32 = words_per_sample as i32;
        let cfg = LaunchConfig {
            grid_dim: (
                ((nsamp as u32 + block_x - 1) / block_x),
                ((diag_count + block_y - 1) / block_y),
                1,
            ),
            block_dim: (block_x, block_y, 1),
            shared_mem_bytes: 0,
        };

        let mut launch = stream.launch_builder(&f_accum);
        launch.arg(&d_emb);
        launch.arg(&d_lens_batch);
        launch.arg(&d_masks);
        launch.arg(&cur_i32);
        launch.arg(&words_i32);
        launch.arg(&n_i32);
        launch.arg(&mut d_shared);
        unsafe { launch.launch(cfg) }?;

        if batch_id == 1 || batch_id == nbatches || (batch_id & 7) == 0 {
            info!(
                "GPU(weighted diagonal-bitset): processed branch batch {}/{} ({} branches, {} bitset words/sample)",
                batch_id,
                nbatches,
                cur,
                words_per_sample
            );
        }
    }

    info!(
        "GPU(weighted diagonal-bitset): accumulated branch batches in {} ms",
        t_batches.elapsed().as_millis()
    );

    let cfg_norm = LaunchConfig {
        grid_dim: (
            ((nsamp as u32 + block_x - 1) / block_x),
            ((diag_count + block_y - 1) / block_y),
            1,
        ),
        block_dim: (block_x, block_y, 1),
        shared_mem_bytes: 0,
    };
    let mut launch = stream.launch_builder(&f_norm);
    launch.arg(&d_sample_sums);
    launch.arg(&n_i32);
    launch.arg(&mut d_shared);
    unsafe { launch.launch(cfg_norm) }?;

    let t_copy = Instant::now();
    let mut h_mat = vec![0.0f32; matrix_elems];
    stream.memcpy_dtoh(&d_shared, &mut h_mat)?;
    unsafe {
        scatter_upper_matrix_to_host(out_ptr, &h_mat, nsamp);
    }
    drop(h_mat);

    info!(
        "GPU(weighted diagonal-bitset): copied/scattered output in {} ms",
        t_copy.elapsed().as_millis()
    );
    info!(
        "GPU(weighted diagonal-bitset): total wall time {} ms",
        t_all.elapsed().as_millis()
    );

    Ok(dist)
}

#[cfg(feature = "cuda")]
fn kernel_image() -> Result<cudarc::nvrtc::Ptx> {
    cudarc::nvrtc::compile_ptx(KERNEL_SRC).context("nvrtc compile PTX")
}

#[cfg(feature = "rocm")]
fn kernel_image() -> Result<&'static [u8]> {
    Ok(include_bytes!(concat!(env!("OUT_DIR"), "/striped.hsaco")))
}


#[cfg(feature = "cuda")]
const KERNEL_SRC: &str = include_str!("kernels/striped.hip");

// GPU selection

fn auto_gpu_count(visible: usize, tiles: usize) -> usize {
    if visible == 0 {
        return 0;
    }
    if tiles <= 1 {
        return 1;
    }
    const MIN_TILES_PER_GPU: usize = 64;
    let mut want = (tiles + MIN_TILES_PER_GPU - 1) / MIN_TILES_PER_GPU;
    want = want.max(1).min(tiles).min(visible);
    want
}

fn pick_devices(opts: &GpuOptions, tiles: usize) -> Result<Vec<usize>> {
    let visible = device_count()?;
    if visible == 0 {
        return Ok(Vec::new());
    }

    if !opts.devices.is_empty() {
        for &d in &opts.devices {
            if d >= visible {
                bail!(
                    "requested GPU device {} but only {} devices available",
                    d,
                    visible
                );
            }
        }
        return Ok(opts.devices.clone());
    }

    let use_n = auto_gpu_count(visible, tiles);
    Ok((0..use_n).collect())
}

