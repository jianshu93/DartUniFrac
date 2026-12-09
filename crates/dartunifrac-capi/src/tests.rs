//! The C ABI, exercised from Rust through the exported functions themselves.
//! In-crate so a test can look inside a handle (which pool a context holds,
//! what tree a handle carries) without the ABI having to expose it.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::mem::{MaybeUninit, align_of, offset_of, size_of};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};

use arrow_array::ffi::{FFI_ArrowArray, FFI_ArrowSchema, from_ffi};
use arrow_array::ffi_stream::{FFI_ArrowArrayStream, RecordBatchStreamReader};
use arrow_array::{Int64Array, RecordBatch, RecordBatchIterator, RecordBatchReader};
use arrow_schema::{ArrowError, DataType, Field, Schema, SchemaRef};
use dartunifrac_arrow::{Sketches, distances_reader, table_from_stream, trim_to_bbits};
use dartunifrac_core::{
    Method, NO_PARENT, SketchParams, Table, Tree, build_sketches, unifrac_from_sketches,
};

use crate::fingerprint::{
    DARTMINHASH_VERSION, KEY_TAG, Key, SELFTEST_RUNS, hex, libm_digest, libm_digest_with,
    selftest_digest, selftest_digest_with, tree_digest,
};
use crate::guard::{ApiError, THREAD_LAST_ERROR, guard, guard_cstr, guard_void, record_error};
use crate::stream::PoolReader;
use crate::*;

// The fixtures dartunifrac-arrow's tests use, so both crates test against one
// tree instead of two copies that could drift. The path leaves this package, so
// these tests build only inside the workspace, not from a packaged tarball.
#[path = "../../dartunifrac-arrow/tests/common/mod.rs"]
mod common;

/// The fixture tree as a C caller passes it, with -1 for a root.
fn fixture_arrays() -> (Vec<i64>, Vec<f64>) {
    let t = common::test_tree();
    let parent = t
        .parent
        .iter()
        .map(|&p| if p == NO_PARENT { -1 } else { p as i64 })
        .collect();
    (parent, t.lens)
}

fn text(p: *const c_char) -> Option<String> {
    (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_str().unwrap().to_owned())
}

fn ctx_error(ctx: *const df_ctx_t) -> Option<String> {
    text(unsafe { df_ctx_last_error(ctx) })
}

fn thread_error() -> Option<String> {
    text(df_thread_last_error())
}

/// Forget any error an earlier test left on this thread, so an assertion about
/// the thread's slot reads what this test put there.
fn clear_thread_error() {
    THREAD_LAST_ERROR.with(|e| *e.borrow_mut() = None);
}

/// A non-NULL pointer no test dereferences. Written into an out-param before a
/// call, it tells "reset to NULL" apart from "never touched".
fn sentinel<T>() -> *mut T {
    ptr::NonNull::dangling().as_ptr()
}

/// A context with default settings, for tests about something else.
fn new_ctx() -> *mut df_ctx_t {
    let mut ctx = ptr::null_mut();
    assert_eq!(unsafe { df_ctx_new(ptr::null(), &mut ctx) }, DF_OK);
    ctx
}

fn ctx_with(n_threads: i32, batch_rows: u64) -> (df_status_t, *mut df_ctx_t) {
    let cfg = df_config_t {
        n_threads,
        batch_rows,
    };
    let mut ctx = sentinel();
    let status = unsafe { df_ctx_new(&cfg, &mut ctx) };
    (status, ctx)
}

fn tree_new(ctx: *mut df_ctx_t, parent: &[i64], lens: &[f64]) -> (df_status_t, *mut df_tree_t) {
    assert_eq!(parent.len(), lens.len());
    let mut tree = sentinel();
    let n = parent.len() as i64;
    let status = unsafe { df_tree_new(ctx, parent.as_ptr(), lens.as_ptr(), n, &mut tree) };
    (status, tree)
}

// ---------------------------------------------------------------------------
// Version and configuration
// ---------------------------------------------------------------------------

/// The header's DF_VERSION and the library's df_version() come from the same
/// Cargo version, so a caller can detect a header built against one library and
/// linked against another. The C harness checks the header's side.
#[test]
fn version_matches_the_crate_version() {
    assert_eq!(
        text(df_version()).as_deref(),
        Some(env!("CARGO_PKG_VERSION"))
    );
}

/// A NULL config and an all-zero one both mean no dedicated pool: the wasm
/// mode, and the one where the host's own rayon setup governs. Work then runs
/// on the calling thread, not on some pool's worker. On wasm the two cannot be
/// told apart: once anything has used rayon's global pool there, rayon makes
/// the calling thread that pool's only worker, so it has an index too.
#[test]
fn null_config_means_no_dedicated_pool_and_default_batch_rows() {
    let null = new_ctx();
    let (status, zero) = ctx_with(0, 0);
    assert_eq!(status, DF_OK);
    for ctx in [null, zero] {
        let c = unsafe { &*ctx };
        assert!(c.pool.is_none());
        assert_eq!(c.batch_rows, DF_DEFAULT_BATCH_ROWS as usize);
        if cfg!(not(target_family = "wasm")) {
            assert_eq!(
                run_in_pool(c.pool.as_deref(), rayon::current_thread_index),
                None
            );
        }
        unsafe { df_ctx_free(ctx) };
    }
}

/// The thread count is a promise to the host, which budgets its own threads
/// around it. So the pool must have exactly that many, and work handed to
/// run_in_pool must run on it. One more than the global pool's size makes the
/// two pools impossible to confuse; 1 is the smallest count accepted.
#[test]
#[cfg_attr(target_family = "wasm", ignore = "rayon cannot spawn threads on wasm")]
fn dedicated_pool_has_exactly_the_requested_threads() {
    for n in [1, rayon::current_num_threads() + 1] {
        let (status, ctx) = ctx_with(n as i32, 0);
        assert_eq!(status, DF_OK, "n_threads = {n}: {:?}", thread_error());
        let pool = unsafe { &*ctx }.pool.clone();
        let (threads, index) = run_in_pool(pool.as_deref(), || {
            (rayon::current_num_threads(), rayon::current_thread_index())
        });
        assert_eq!(threads, n);
        assert!(
            index.is_some(),
            "ran on the calling thread, not on a pool worker"
        );
        unsafe { df_ctx_free(ctx) };
    }
}

/// A negative count means nothing, and rayon silently caps one above its limit,
/// which would quietly break the promise above. Both are refused, and named.
#[test]
fn negative_or_excessive_n_threads_is_rejected_and_named() {
    let too_many = i32::try_from(rayon::max_num_threads() + 1).unwrap();
    for n in [-1, i32::MIN, too_many] {
        clear_thread_error();
        let (status, ctx) = ctx_with(n, 0);
        assert_eq!(status, DF_ERR_INVALID_INPUT, "n_threads = {n}");
        assert!(ctx.is_null());
        let msg = thread_error().unwrap();
        assert!(
            msg.contains("n_threads") && msg.contains(&n.to_string()),
            "{msg}"
        );
    }
}

/// A wasm build without threads cannot have a dedicated pool. rayon's own
/// error there says only "Not supported", so the request is refused first,
/// with a message that names the cause and the fix.
#[test]
#[cfg(all(target_family = "wasm", not(target_feature = "atomics")))]
fn a_dedicated_pool_on_wasm_without_threads_is_rejected_and_named() {
    clear_thread_error();
    let (status, ctx) = ctx_with(1, 0);
    assert_eq!(status, DF_ERR_INVALID_INPUT);
    assert!(ctx.is_null());
    assert!(thread_error().unwrap().contains("wasm"));
}

/// batch_rows sizes an allocation, and a failed allocation aborts instead of
/// returning, so the bound is checked up front. 2^32 + 1 proves the check comes
/// before any narrowing: on a 32-bit target it would otherwise become 1.
#[test]
fn batch_rows_above_the_maximum_is_rejected_and_the_maximum_is_accepted() {
    for b in [DF_MAX_BATCH_ROWS + 1, (1 << 32) + 1, u64::MAX] {
        clear_thread_error();
        let (status, ctx) = ctx_with(0, b);
        assert_eq!(status, DF_ERR_INVALID_INPUT, "batch_rows = {b}");
        assert!(ctx.is_null());
        let msg = thread_error().unwrap();
        assert!(
            msg.contains("batch_rows") && msg.contains(&b.to_string()),
            "{msg}"
        );
    }
    let (status, ctx) = ctx_with(0, DF_MAX_BATCH_ROWS);
    assert_eq!(status, DF_OK);
    assert_eq!(unsafe { &*ctx }.batch_rows, DF_MAX_BATCH_ROWS as usize);
    unsafe { df_ctx_free(ctx) };
}

// ---------------------------------------------------------------------------
// Errors and the panic barrier
// ---------------------------------------------------------------------------

/// With no context to hold it, an error must still be readable, so it goes to
/// the calling thread. With a context, it goes there and only there.
#[test]
fn a_null_out_is_a_null_pointer_error_recorded_thread_locally() {
    clear_thread_error();
    assert_eq!(
        unsafe { df_ctx_new(ptr::null(), ptr::null_mut()) },
        DF_ERR_NULL_POINTER
    );
    assert!(thread_error().unwrap().contains("out"));

    // A call that takes a context but is given NULL has the same problem.
    clear_thread_error();
    let (parent, lens) = fixture_arrays();
    let (status, tree) = tree_new(ptr::null_mut(), &parent, &lens);
    assert_eq!(status, DF_ERR_NULL_POINTER);
    assert!(tree.is_null());
    assert!(thread_error().unwrap().contains("ctx"));

    clear_thread_error();
    let ctx = new_ctx();
    let n = parent.len() as i64;
    let status = unsafe { df_tree_new(ctx, parent.as_ptr(), lens.as_ptr(), n, ptr::null_mut()) };
    assert_eq!(status, DF_ERR_NULL_POINTER);
    assert!(ctx_error(ctx).unwrap().contains("out"));
    assert_eq!(thread_error(), None);
    unsafe { df_ctx_free(ctx) };
}

/// Two contexts are independent, so one's error never shows on the other. The
/// message outlives later successful calls, because a C caller typically reads
/// it only after checking a status, and a later error replaces it.
#[test]
fn error_text_is_per_context_and_survives_until_the_next_error() {
    clear_thread_error();
    let (a, b) = (new_ctx(), new_ctx());
    let (parent, lens) = fixture_arrays();
    let mut bad = parent.clone();

    bad[5] = 99;
    assert_eq!(tree_new(a, &bad, &lens).0, DF_ERR_INVALID_INPUT);
    assert!(ctx_error(a).unwrap().contains("99"));
    assert_eq!(ctx_error(b), None);

    let (status, tree) = tree_new(a, &parent, &lens);
    assert_eq!(status, DF_OK);
    assert!(
        ctx_error(a).unwrap().contains("99"),
        "a success cleared the error"
    );

    bad[5] = 77;
    assert_eq!(tree_new(a, &bad, &lens).0, DF_ERR_INVALID_INPUT);
    let msg = ctx_error(a).unwrap();
    assert!(msg.contains("77") && !msg.contains("99"), "{msg}");

    assert_eq!(
        thread_error(),
        None,
        "an error with a context also reached the thread"
    );
    unsafe {
        df_tree_free(tree);
        df_ctx_free(a);
        df_ctx_free(b);
    }
}

/// A C string ends at its first NUL, so an embedded one would silently cut a
/// message short, and CString::new refuses one outright. Messages carry
/// caller-supplied text, so a NUL is replaced visibly instead, in both places
/// a message can be stored.
#[test]
fn nul_bytes_in_messages_are_sanitised() {
    let ctx = new_ctx();
    record_error(ctx, "before\0after");
    assert_eq!(ctx_error(ctx).as_deref(), Some("before\\0after"));

    clear_thread_error();
    record_error(ptr::null(), "before\0after");
    assert_eq!(thread_error().as_deref(), Some("before\\0after"));

    // And through the guard, which is how every entry point reports.
    let status = guard(ctx, || Err(ApiError::new(DF_ERR_INVALID_INPUT, "x\0y")));
    assert_eq!(status, DF_ERR_INVALID_INPUT);
    assert_eq!(ctx_error(ctx).as_deref(), Some("x\\0y"));
    unsafe { df_ctx_free(ctx) };
}

/// A panic unwinding into C aborts the host (Rust 1.81 and later), so every
/// entry point turns one into a status. The payload becomes the message,
/// because it is the only clue to the bug.
#[test]
#[cfg_attr(
    not(panic = "unwind"),
    ignore = "panic=abort: catch_unwind cannot catch"
)]
fn guard_turns_a_panic_into_the_panic_status_with_its_payload() {
    let ctx = new_ctx();
    assert_eq!(guard(ctx, || panic!("formatted {}", 42)), DF_ERR_PANIC);
    assert_eq!(ctx_error(ctx).as_deref(), Some("panic: formatted 42"));
    assert_eq!(guard(ctx, || panic!("static")), DF_ERR_PANIC);
    assert_eq!(ctx_error(ctx).as_deref(), Some("panic: static"));

    // The void and string barriers have no status to return, so they swallow it.
    let mut ran = false;
    guard_void(|| {
        ran = true;
        panic!("in a free function");
    });
    assert!(ran);
    assert!(guard_cstr(|| panic!("in a last_error function")).is_null());
    unsafe { df_ctx_free(ctx) };
}

/// C cleanup code frees unconditionally on its error paths, often with handles
/// still NULL. That must be a no-op, as free(NULL) is.
#[test]
fn free_functions_accept_null() {
    unsafe {
        df_ctx_free(ptr::null_mut());
        df_tree_free(ptr::null_mut());
        assert!(df_ctx_last_error(ptr::null()).is_null());
    }
}

// ---------------------------------------------------------------------------
// Trees
// ---------------------------------------------------------------------------

/// The fixture is the tree dartunifrac-arrow's and core's golden tests use, so
/// a handle that carries it unchanged can be held to their numbers.
#[test]
fn tree_new_accepts_the_fixture() {
    let ctx = new_ctx();
    let (parent, lens) = fixture_arrays();
    let (status, tree) = tree_new(ctx, &parent, &lens);
    assert_eq!(status, DF_OK, "{:?}", ctx_error(ctx));
    let expected = common::test_tree();
    let got = &unsafe { &*tree }.tree;
    assert_eq!(got.parent, expected.parent);
    assert_eq!(got.lens, expected.lens);
    unsafe {
        df_tree_free(tree);
        df_ctx_free(ctx);
    }
}

/// A parent outside the tree would index out of bounds in core. It is refused
/// and named, and the out-param is left NULL rather than half-built.
#[test]
fn tree_new_rejects_an_out_of_range_parent_naming_it() {
    let ctx = new_ctx();
    let (mut parent, lens) = fixture_arrays();
    parent[5] = 99;
    let (status, tree) = tree_new(ctx, &parent, &lens);
    assert_eq!(status, DF_ERR_INVALID_INPUT);
    assert!(tree.is_null());
    assert!(ctx_error(ctx).unwrap().contains("99"));
    unsafe { df_ctx_free(ctx) };
}

/// n_nodes sizes two slices over the caller's memory. A negative one means
/// nothing, and one too large for the address space would make the slice itself
/// undefined behaviour. Both are refused before either pointer is read.
#[test]
fn tree_new_rejects_negative_or_huge_n_nodes() {
    let ctx = new_ctx();
    let (parent, lens) = fixture_arrays();
    for n in [-1, i64::MIN, i64::MAX] {
        let mut tree = sentinel();
        let status = unsafe { df_tree_new(ctx, parent.as_ptr(), lens.as_ptr(), n, &mut tree) };
        assert_eq!(status, DF_ERR_INVALID_INPUT, "n_nodes = {n}");
        assert!(tree.is_null());
        let msg = ctx_error(ctx).unwrap();
        assert!(msg.contains(&n.to_string()), "{msg}");
    }
    unsafe { df_ctx_free(ctx) };
}

/// An empty tree has no branches, so nothing could ever be sketched against it.
/// The pointers, which C may legitimately leave NULL for an empty array, are
/// never read: the answer is the tree's emptiness, not a NULL-pointer error.
#[test]
fn tree_new_with_zero_nodes_is_rejected_without_reading_pointers() {
    let ctx = new_ctx();
    let mut tree = sentinel();
    let status = unsafe { df_tree_new(ctx, ptr::null(), ptr::null(), 0, &mut tree) };
    assert_eq!(status, DF_ERR_INVALID_INPUT, "{:?}", ctx_error(ctx));
    assert!(tree.is_null());
    assert!(ctx_error(ctx).unwrap().contains("positive"));
    unsafe { df_ctx_free(ctx) };
}

/// Core sketches only branches of positive length. With none, every sample's
/// sketch would be empty, and core would fail later with less to go on. Zero and
/// negative lengths are both "not positive", matching core's own `> 0.0` filter;
/// one positive branch is enough.
#[test]
fn tree_new_rejects_a_tree_with_no_positive_branch() {
    let ctx = new_ctx();
    let (status, tree) = tree_new(ctx, &[-1, 0, 0], &[0.0, 0.0, -1.0]);
    assert_eq!(status, DF_ERR_INVALID_INPUT);
    assert!(tree.is_null());
    assert!(ctx_error(ctx).unwrap().contains("positive"));

    let (status, tree) = tree_new(ctx, &[-1, 0, 0], &[0.0, 0.5, -1.0]);
    assert_eq!(status, DF_OK, "{:?}", ctx_error(ctx));
    unsafe {
        df_tree_free(tree);
        df_ctx_free(ctx);
    }
}

/// A NULL array with a nonzero length is a caller bug that would otherwise be a
/// NULL dereference. It is reported with the argument's name.
#[test]
fn tree_new_null_parent_with_nonzero_n_is_a_null_pointer_error() {
    let ctx = new_ctx();
    let (parent, lens) = fixture_arrays();
    let n = parent.len() as i64;
    let cases = [
        (ptr::null(), lens.as_ptr(), "parent"),
        (parent.as_ptr(), ptr::null(), "branch_length"),
    ];
    for (p, l, name) in cases {
        let mut tree = sentinel();
        let status = unsafe { df_tree_new(ctx, p, l, n, &mut tree) };
        assert_eq!(status, DF_ERR_NULL_POINTER, "{name}");
        assert!(tree.is_null());
        assert!(ctx_error(ctx).unwrap().contains(name));
    }
    unsafe { df_ctx_free(ctx) };
}

/// Reading through a misaligned pointer is undefined behaviour, and debug builds
/// abort on it. Refusing it turns a crash into a status.
#[test]
fn tree_new_rejects_a_misaligned_array() {
    let ctx = new_ctx();
    let (parent, lens) = fixture_arrays();
    // Off by one byte, and never read: the point is that it is refused first.
    let misaligned = parent.as_ptr().cast::<u8>().wrapping_add(1).cast::<i64>();
    let mut tree = sentinel();
    let n = parent.len() as i64 - 1;
    let status = unsafe { df_tree_new(ctx, misaligned, lens.as_ptr(), n, &mut tree) };
    assert_eq!(status, DF_ERR_INVALID_INPUT);
    assert!(tree.is_null());
    let msg = ctx_error(ctx).unwrap();
    assert!(msg.contains("parent") && msg.contains("aligned"), "{msg}");
    unsafe { df_ctx_free(ctx) };
}

// ---------------------------------------------------------------------------
// ABI
// ---------------------------------------------------------------------------

/// The C harness asserts the same layout with _Static_assert. Between them, a
/// field reordered or retyped on either side fails a build instead of
/// corrupting a call. The numbers hold on every supported target (x86-64,
/// aarch64, wasm32); i686, where u64 aligns to 4, is not one.
#[test]
fn abi_struct_sizes() {
    assert_eq!(
        (size_of::<df_config_t>(), align_of::<df_config_t>()),
        (16, 8)
    );
    assert_eq!(offset_of!(df_config_t, n_threads), 0);
    assert_eq!(offset_of!(df_config_t, batch_rows), 8);

    assert_eq!(
        (size_of::<df_params_t>(), align_of::<df_params_t>()),
        (32, 8)
    );
    assert_eq!(offset_of!(df_params_t, method), 0);
    assert_eq!(offset_of!(df_params_t, k), 4);
    assert_eq!(offset_of!(df_params_t, seed), 8);
    assert_eq!(offset_of!(df_params_t, bbits), 16);
    assert_eq!(offset_of!(df_params_t, weighted), 20);
    assert_eq!(offset_of!(df_params_t, raw_counts), 21);
    assert_eq!(offset_of!(df_params_t, data_version), 24);

    // Four callbacks and a pointer, on 64-bit and 32-bit targets alike.
    assert_eq!(size_of::<FFI_ArrowArrayStream>(), 5 * size_of::<usize>());
    // The test producer below writes this mirror where arrow-rs expects its own.
    assert_eq!(size_of::<CSchema>(), size_of::<FFI_ArrowSchema>());
}

// ===========================================================================
// Sketches and distances (M5b)
// ===========================================================================

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// A context and the fixture tree, freed together.
struct World {
    ctx: *mut df_ctx_t,
    tree: *mut df_tree_t,
}

impl World {
    fn new() -> Self {
        Self::with_threads(0)
    }

    fn with_threads(n_threads: i32) -> Self {
        Self::with(n_threads, 0)
    }

    fn with(n_threads: i32, batch_rows: u64) -> Self {
        let (status, ctx) = ctx_with(n_threads, batch_rows);
        assert_eq!(status, DF_OK, "{:?}", thread_error());
        let (parent, lens) = fixture_arrays();
        let (status, tree) = tree_new(ctx, &parent, &lens);
        assert_eq!(status, DF_OK, "{:?}", ctx_error(ctx));
        World { ctx, tree }
    }

    fn error(&self) -> String {
        ctx_error(self.ctx).unwrap_or_default()
    }
}

impl Drop for World {
    fn drop(&mut self) {
        unsafe {
            df_tree_free(self.tree);
            df_ctx_free(self.ctx);
        }
    }
}

/// One past the global pool's size: a count no other pool in the process has.
fn distinct_thread_count() -> i32 {
    rayon::current_num_threads() as i32 + 1
}

/// Where a reader's `next` ran: rayon's thread count there, and the worker index
/// if it ran on a pool thread.
type Seen = Arc<Mutex<Vec<(usize, Option<usize>)>>>;

/// A reader that records where each `next` ran, and counts its own drops.
/// arrow-rs's exported stream drops its reader in `release`, so the drop count
/// is how many times the producer was released.
struct Probe {
    inner: Box<dyn RecordBatchReader + Send>,
    drops: Arc<AtomicUsize>,
    seen: Seen,
}

impl Iterator for Probe {
    type Item = Result<RecordBatch, ArrowError>;
    fn next(&mut self) -> Option<Self::Item> {
        let here = (rayon::current_num_threads(), rayon::current_thread_index());
        self.seen.lock().unwrap().push(here);
        self.inner.next()
    }
}

impl RecordBatchReader for Probe {
    fn schema(&self) -> SchemaRef {
        self.inner.schema()
    }
}

impl Drop for Probe {
    fn drop(&mut self) {
        self.drops.fetch_add(1, SeqCst);
    }
}

/// A caller's input stream, exported through arrow-rs as a C++ producer would
/// hand it over.
struct Input {
    stream: FFI_ArrowArrayStream,
    drops: Arc<AtomicUsize>,
    seen: Seen,
}

fn input_from(schema: SchemaRef, items: Vec<Result<RecordBatch, ArrowError>>) -> Input {
    let drops = Arc::new(AtomicUsize::new(0));
    let seen = Seen::default();
    let probe = Probe {
        inner: Box::new(RecordBatchIterator::new(items, schema)),
        drops: drops.clone(),
        seen: seen.clone(),
    };
    Input {
        stream: FFI_ArrowArrayStream::new(Box::new(probe)),
        drops,
        seen,
    }
}

/// `rows` as one batch under the input schema.
fn input(rows: &[(i64, i64, f64)], weighted: bool) -> Input {
    input_from(
        common::schema_of(weighted),
        vec![Ok(common::batch(rows, weighted))],
    )
}

fn params(method: u32, weighted: bool, raw_counts: bool, bbits: u32) -> df_params_t {
    df_params_t {
        method,
        k: 16,
        seed: 1337,
        bbits,
        weighted,
        raw_counts,
        data_version: 0,
    }
}

fn dmh(weighted: bool) -> df_params_t {
    params(DF_METHOD_DMH, weighted, false, 16)
}

/// df_sketch with the fixture's col_sums, which only a weighted run reads.
fn sketch(
    w: &World,
    p: &df_params_t,
    inp: &mut Input,
    n_samples: i64,
) -> (df_status_t, *mut df_sketches_t) {
    let col_sums = common::test_table().col_sums;
    let mut out = sentinel();
    let status = unsafe {
        df_sketch(
            w.ctx,
            w.tree,
            p,
            &mut inp.stream,
            n_samples,
            col_sums.as_ptr(),
            &mut out,
        )
    };
    (status, out)
}

/// df_sketch that must succeed.
fn sketch_ok(
    w: &World,
    p: &df_params_t,
    rows: &[(i64, i64, f64)],
    n_samples: i64,
) -> *mut df_sketches_t {
    let (status, s) = sketch(w, p, &mut input(rows, p.weighted), n_samples);
    assert_eq!(status, DF_OK, "{}", w.error());
    s
}

/// The fixture with sample 1 left out. Samples 0 and 2 leave positive branches
/// 5, 10 and 11 untouched, so the portable id space (every positive branch)
/// differs from the run-local one (only the touched ones), and a test that
/// mixed the two up could see it. The full fixture touches every branch.
fn samples_0_and_2() -> Vec<(i64, i64, f64)> {
    common::test_rows()
        .into_iter()
        .filter(|r| r.0 != 1)
        .collect()
}

/// A sketch set's values widened to u64, with its width, so that any two sets
/// compare alike.
fn sketch_values(s: &Sketches) -> (u32, Vec<Vec<u64>>) {
    fn widen<T: Copy + Into<u64>>(rows: &[Vec<T>]) -> Vec<Vec<u64>> {
        rows.iter()
            .map(|r| r.iter().map(|&x| x.into()).collect())
            .collect()
    }
    match s {
        Sketches::U16(r) => (16, widen(r)),
        Sketches::U32(r) => (32, widen(r)),
        Sketches::U64(r) => (64, widen(r)),
    }
}

fn handle(s: *const df_sketches_t) -> &'static df_sketches_t {
    unsafe { &*s }
}

/// Drain a stream through arrow-rs's importer, the way a C++ consumer reads one.
fn drain_stream(stream: FFI_ArrowArrayStream) -> Vec<RecordBatch> {
    let reader = RecordBatchStreamReader::try_new(stream).expect("the stream has a schema");
    reader.map(|b| b.expect("no batch should fail")).collect()
}

fn distances(w: &World, s: *const df_sketches_t) -> Vec<RecordBatch> {
    let mut out = FFI_ArrowArrayStream::empty();
    assert_eq!(
        unsafe { df_distances(w.ctx, s, &mut out) },
        DF_OK,
        "{}",
        w.error()
    );
    drain_stream(out)
}

/// `(i, j, distance)` with the distance as bits, so equality is exact.
fn bits(batches: &[RecordBatch]) -> Vec<(i64, i64, u32)> {
    common::triples(batches)
        .into_iter()
        .map(|(i, j, d)| (i, j, d.to_bits()))
        .collect()
}

fn samples_of(s: *const df_sketches_t) -> Vec<i64> {
    let (mut array, mut schema) = (FFI_ArrowArray::empty(), FFI_ArrowSchema::empty());
    assert_eq!(
        unsafe { df_sketch_samples(s, &mut array, &mut schema) },
        DF_OK,
        "{:?}",
        thread_error()
    );
    let data = unsafe { from_ffi(array, &schema) }.expect("a valid int64 array");
    Int64Array::from(data).values().to_vec()
}

/// What the API produced: the kept sample ids, the sketches and the distances.
type Outcome = (Vec<i64>, (u32, Vec<Vec<u64>>), Vec<(i64, i64, u32)>);

fn through_api(w: &World, p: &df_params_t, rows: &[(i64, i64, f64)]) -> Outcome {
    let s = sketch_ok(w, p, rows, 3);
    let out = (
        handle(s).ids.clone(),
        sketch_values(&handle(s).sketches),
        bits(&distances(w, s)),
    );
    unsafe { df_sketches_free(s) };
    out
}

/// The same run with arrow and core called directly, from parameters written
/// out as literals rather than translated by the code under test.
fn direct(
    w: &World,
    method: Method,
    p: &df_params_t,
    rows: &[(i64, i64, f64)],
    portable: bool,
) -> Outcome {
    let col_sums = common::test_table().col_sums;
    let pool = unsafe { &*w.ctx }.pool.clone();
    run_in_pool(pool.as_deref(), || {
        let reader = common::reader(
            common::schema_of(p.weighted),
            vec![common::batch(rows, p.weighted)],
        );
        let table =
            table_from_stream(reader, 3, p.weighted.then_some(&col_sums[..]), p.weighted).unwrap();
        let sp = SketchParams {
            k: p.k as usize,
            method,
            ers_l: 0,
            seed: p.seed,
            weighted: p.weighted,
            raw_counts: p.raw_counts,
            portable,
        };
        let set = build_sketches(&common::test_tree(), &table, &sp, "").unwrap();
        let ids: Vec<i64> = set.kept.iter().map(|&k| k as i64).collect();
        let sketches = trim_to_bbits(set.sketches, p.bbits as u8).unwrap();
        let values = sketch_values(&sketches);
        let reader = distances_reader(
            sketches,
            ids.clone(),
            p.weighted,
            DF_DEFAULT_BATCH_ROWS as usize,
        )
        .unwrap();
        (ids, values, bits(&common::drain(reader)))
    })
}

const METHODS: [(Method, u32); 2] = [(Method::Dmh, DF_METHOD_DMH), (Method::Tmh, DF_METHOD_TMH)];
/// (weighted, raw_counts): unweighted, weighted, and weighted on raw counts.
const WEIGHTINGS: [(bool, bool); 3] = [(false, false), (true, false), (true, true)];

// ---------------------------------------------------------------------------
// Producers a C caller could write, and arrow-rs's exporter never would
// ---------------------------------------------------------------------------

/// The C layout of `struct ArrowSchema`. arrow-rs keeps its fields private, and
/// a test producer needs to write one arrow-rs would never build.
#[repr(C)]
struct CSchema {
    format: *const c_char,
    name: *const c_char,
    metadata: *const c_char,
    flags: i64,
    n_children: i64,
    children: *mut *mut CSchema,
    dictionary: *mut CSchema,
    release: Option<unsafe extern "C" fn(*mut CSchema)>,
    private_data: *mut c_void,
}

unsafe extern "C" fn release_c_schema(s: *mut CSchema) {
    unsafe { (*s).release = None };
}

/// A schema whose format string is not UTF-8. arrow-rs's importer `expect`s
/// UTF-8 there, so reading this panics.
unsafe extern "C" fn non_utf8_schema(
    _: *mut FFI_ArrowArrayStream,
    out: *mut FFI_ArrowSchema,
) -> c_int {
    let schema = CSchema {
        format: c"\xff".as_ptr(),
        name: ptr::null(),
        metadata: ptr::null(),
        flags: 0,
        n_children: 0,
        children: ptr::null_mut(),
        dictionary: ptr::null_mut(),
        release: Some(release_c_schema),
        private_data: ptr::null_mut(),
    };
    unsafe { out.cast::<CSchema>().write(schema) };
    0
}

unsafe extern "C" fn unweighted_schema(
    _: *mut FFI_ArrowArrayStream,
    out: *mut FFI_ArrowSchema,
) -> c_int {
    let schema = FFI_ArrowSchema::try_from(&dartunifrac_arrow::input_schema(false)).unwrap();
    unsafe { out.write(schema) };
    0
}

/// EIO, with no message: the C Stream Interface lets get_last_error return NULL.
unsafe extern "C" fn fail_next(_: *mut FFI_ArrowArrayStream, _: *mut FFI_ArrowArray) -> c_int {
    5
}

unsafe extern "C" fn no_message(_: *mut FFI_ArrowArrayStream) -> *const c_char {
    ptr::null()
}

/// Counts its calls in the `Arc<AtomicUsize>` that `private_data` holds.
unsafe extern "C" fn count_release(s: *mut FFI_ArrowArrayStream) {
    let s = unsafe { &mut *s };
    let released = unsafe { Arc::from_raw(s.private_data().cast::<AtomicUsize>()) };
    released.fetch_add(1, SeqCst);
    unsafe { s.set_release(None) };
}

fn raw_stream(
    get_schema: unsafe extern "C" fn(*mut FFI_ArrowArrayStream, *mut FFI_ArrowSchema) -> c_int,
) -> (FFI_ArrowArrayStream, Arc<AtomicUsize>) {
    let released = Arc::new(AtomicUsize::new(0));
    let private = Arc::into_raw(released.clone()).cast_mut().cast::<c_void>();
    let stream = unsafe {
        FFI_ArrowArrayStream::new_unchecked(
            Some(get_schema),
            Some(fail_next),
            Some(no_message),
            Some(count_release),
            private,
        )
    };
    (stream, released)
}

// ---------------------------------------------------------------------------
// Parameters and bounds
// ---------------------------------------------------------------------------

/// Every field is validated before anything runs, and the rejection names the
/// field, because the caller has no other way to find which one. bbits 272 is
/// 16 once narrowed to a byte, so it proves the check runs on the full value.
#[test]
fn params_rejections_name_the_field() {
    let w = World::new();
    let rows = common::test_rows();
    let base = dmh(false);
    let cases: [(&str, df_params_t, &[&str]); 6] = [
        (
            "method 2",
            df_params_t { method: 2, ..base },
            &["ERS", "portable"],
        ),
        (
            "method 99",
            df_params_t { method: 99, ..base },
            &["method", "99"],
        ),
        ("k 0", df_params_t { k: 0, ..base }, &["k is 0"]),
        ("bbits 8", df_params_t { bbits: 8, ..base }, &["bbits", "8"]),
        (
            "bbits 272",
            df_params_t { bbits: 272, ..base },
            &["bbits", "272"],
        ),
        (
            "raw unweighted",
            df_params_t {
                raw_counts: true,
                ..base
            },
            &["raw_counts", "weighted"],
        ),
    ];
    for (label, p, needles) in cases {
        let (status, s) = sketch(&w, &p, &mut input(&rows, false), 3);
        assert_eq!(status, DF_ERR_INVALID_INPUT, "{label}");
        assert!(s.is_null(), "{label}");
        let msg = w.error();
        for needle in needles {
            assert!(msg.contains(needle), "{label}: {msg:?} lacks {needle:?}");
        }
    }
}

/// n_samples sizes an allocation before a single row is read. u32::MAX + 1 is
/// past the widest sample index the table stages, so it is refused up front.
#[test]
fn n_samples_negative_or_above_u32_max_is_rejected_and_the_stream_still_consumed() {
    let w = World::new();
    for n in [-1, i64::MIN, u32::MAX as i64 + 1] {
        let mut inp = input(&common::test_rows(), false);
        let (status, s) = sketch(&w, &dmh(false), &mut inp, n);
        assert_eq!(status, DF_ERR_INVALID_INPUT, "n_samples = {n}");
        assert!(s.is_null());
        assert!(w.error().contains(&n.to_string()), "{}", w.error());
        assert_eq!(inp.drops.load(SeqCst), 1, "n_samples = {n}");
    }
}

// ---------------------------------------------------------------------------
// Stream ownership
// ---------------------------------------------------------------------------

/// The caller cannot tell from a status whether its stream was read, so the
/// rule is that it is always consumed: released exactly once, whatever happens.
/// A stream released twice is a double free in the producer; never released,
/// a leak.
#[test]
fn input_stream_is_consumed_exactly_once_on_every_status() {
    let w = World::new();
    let rows = common::test_rows();
    let col_sums = common::test_table().col_sums;
    let one_bad_batch = || {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(vec![1]))])
            .unwrap();
        input_from(schema, vec![Ok(batch)])
    };
    let next_fails = || {
        input_from(
            common::schema_of(false),
            vec![Err(ArrowError::ComputeError("broke".into()))],
        )
    };
    type Call<'a> =
        Box<dyn Fn(*mut FFI_ArrowArrayStream, *mut *mut df_sketches_t) -> df_status_t + 'a>;
    let (good, bad) = (dmh(false), df_params_t { k: 0, ..dmh(false) });
    let weighted = dmh(true);
    let with = |ctx, tree, p: *const df_params_t, cs: *const f64, n| -> Call {
        Box::new(move |inp, out| unsafe { df_sketch(ctx, tree, p, inp, n, cs, out) })
    };
    let ok = || with(w.ctx, w.tree, &good, col_sums.as_ptr(), 3);
    let cases: Vec<(&str, Input, df_status_t, Call)> = vec![
        (
            "out NULL",
            input(&rows, false),
            DF_ERR_NULL_POINTER,
            Box::new(|inp, _| ok()(inp, ptr::null_mut())),
        ),
        (
            "ctx NULL",
            input(&rows, false),
            DF_ERR_NULL_POINTER,
            with(ptr::null_mut(), w.tree, &good, ptr::null(), 3),
        ),
        (
            "tree NULL",
            input(&rows, false),
            DF_ERR_NULL_POINTER,
            with(w.ctx, ptr::null(), &good, ptr::null(), 3),
        ),
        (
            "params NULL",
            input(&rows, false),
            DF_ERR_NULL_POINTER,
            with(w.ctx, w.tree, ptr::null(), ptr::null(), 3),
        ),
        (
            "bad params",
            input(&rows, false),
            DF_ERR_INVALID_INPUT,
            with(w.ctx, w.tree, &bad, ptr::null(), 3),
        ),
        (
            "n_samples < 0",
            input(&rows, false),
            DF_ERR_INVALID_INPUT,
            with(w.ctx, w.tree, &good, ptr::null(), -1),
        ),
        (
            "weighted, col_sums NULL",
            input(&rows, true),
            DF_ERR_NULL_POINTER,
            with(w.ctx, w.tree, &weighted, ptr::null(), 3),
        ),
        (
            "bad schema, one batch",
            one_bad_batch(),
            DF_ERR_INVALID_INPUT,
            ok(),
        ),
        ("get_next fails", next_fails(), DF_ERR_ARROW, ok()),
        ("success", input(&rows, false), DF_OK, ok()),
    ];
    for (label, mut inp, expected, call) in cases {
        let mut out = sentinel();
        let status = call(&mut inp.stream, &mut out);
        assert_eq!(status, expected, "{label}: {}", w.error());
        assert!(
            inp.stream.release().is_none(),
            "{label}: the caller's stream still has a release"
        );
        assert_eq!(
            inp.drops.load(SeqCst),
            1,
            "{label}: released {} times",
            inp.drops.load(SeqCst)
        );
        if status == DF_OK {
            unsafe { df_sketches_free(out) };
        }
    }

    // Already released: refused, and its release is not called a second time.
    let mut inp = input(&rows, false);
    drop(std::mem::replace(
        &mut inp.stream,
        FFI_ArrowArrayStream::empty(),
    ));
    assert_eq!(inp.drops.load(SeqCst), 1);
    let mut out = sentinel();
    assert_eq!(ok()(&mut inp.stream, &mut out), DF_ERR_ARROW);
    assert!(out.is_null());
    assert_eq!(inp.drops.load(SeqCst), 1);
}

/// The C Stream Interface lets a producer fail without saying why. arrow 60
/// reports that as an ordinary error (59 panicked on it), so it is the Arrow
/// status, and the stream is still released exactly once.
#[test]
fn producer_error_without_a_message_is_the_arrow_status_and_released_once() {
    let w = World::new();
    let (mut stream, released) = raw_stream(unweighted_schema);
    let mut out = sentinel();
    let col_sums = common::test_table().col_sums;
    let status = unsafe {
        df_sketch(
            w.ctx,
            w.tree,
            &dmh(false),
            &mut stream,
            3,
            col_sums.as_ptr(),
            &mut out,
        )
    };
    assert_eq!(status, DF_ERR_ARROW, "{}", w.error());
    assert!(out.is_null());
    assert_eq!(released.load(SeqCst), 1);
    assert!(stream.release().is_none());
}

/// A producer can break the C Data Interface badly enough that arrow-rs's
/// importer panics: here, with a schema format that is not UTF-8. That must
/// come back as a status, not abort the host, and the stream must still be
/// released exactly once while the panic unwinds. With a dedicated pool the
/// panic happens on a worker and crosses back through rayon, so both are run.
#[test]
#[cfg_attr(
    not(panic = "unwind"),
    ignore = "panic=abort: catch_unwind cannot catch"
)]
fn a_malformed_producer_schema_is_the_panic_status_and_released_once() {
    let col_sums = common::test_table().col_sums;
    for threads in [0, 2] {
        let w = World::with_threads(threads);
        let (mut stream, released) = raw_stream(non_utf8_schema);
        let mut out = sentinel();
        let status = unsafe {
            df_sketch(
                w.ctx,
                w.tree,
                &dmh(false),
                &mut stream,
                3,
                col_sums.as_ptr(),
                &mut out,
            )
        };
        assert_eq!(status, DF_ERR_PANIC, "threads={threads}: {}", w.error());
        assert!(w.error().starts_with("panic: "), "{}", w.error());
        assert!(out.is_null());
        assert_eq!(released.load(SeqCst), 1, "threads={threads}");
    }
}

/// A failing producer's own message is the most useful thing to hand back, so
/// it reaches the caller intact.
#[test]
fn producer_get_next_error_is_the_arrow_status_with_its_text() {
    let w = World::new();
    let mut inp = input_from(
        common::schema_of(false),
        vec![Err(ArrowError::ComputeError("the producer broke".into()))],
    );
    let (status, s) = sketch(&w, &dmh(false), &mut inp, 3);
    assert_eq!(status, DF_ERR_ARROW);
    assert!(s.is_null());
    assert!(w.error().contains("the producer broke"), "{}", w.error());
}

// ---------------------------------------------------------------------------
// Gate B: the API changes nothing
// ---------------------------------------------------------------------------

/// The C API is packaging, so its sketches and distances must be exactly what
/// core and arrow produce when called directly with the same, portable,
/// parameters: for both methods, all three weightings and every width. Run on
/// samples 0 and 2, where the portable id space differs from the run-local
/// one, and on all three samples, for more than one pair.
#[test]
fn sketches_and_distances_match_core_bit_for_bit() {
    let w = World::new();
    let fixtures = [
        (samples_0_and_2(), vec![0, 2]),
        (common::test_rows(), vec![0, 1, 2]),
    ];
    let mut distinct = std::collections::BTreeSet::new();
    for (rows, kept) in &fixtures {
        for (method, code) in METHODS {
            for (weighted, raw) in WEIGHTINGS {
                for bbits in [16, 32, 64] {
                    let p = params(code, weighted, raw, bbits);
                    let label = format!(
                        "{method:?} weighted={weighted} raw={raw} bbits={bbits} kept={kept:?}"
                    );
                    let api = through_api(&w, &p, rows);
                    assert_eq!(api, direct(&w, method, &p, rows, true), "{label}");
                    // Not vacuous: one sketch of k values per kept sample, at the
                    // asked width, and every pair, each a real distance.
                    let n = kept.len();
                    assert_eq!(&api.0, kept, "{label}");
                    assert_eq!(
                        (api.1.0, api.1.1.len(), api.1.1[0].len()),
                        (bbits, n, 16),
                        "{label}"
                    );
                    assert_eq!(api.2.len(), n * (n - 1) / 2, "{label}");
                    for &(_, _, d) in &api.2 {
                        let d = f32::from_bits(d);
                        assert!((0.0..=1.0).contains(&d), "{label}: distance {d}");
                        distinct.insert(d.to_bits());
                    }
                }
            }
        }
    }
    // Equal constants on both sides would also be "identical".
    assert!(distinct.len() >= 5, "distances barely vary: {distinct:?}");
}

/// Gate B could pass vacuously if the fixture could not see the id space or the
/// weighting. It can: the run-local id space gives different sketches from the
/// API's portable one, and raw counts give different weighted sketches.
#[test]
fn gate_b_controls() {
    let w = World::new();
    let rows = samples_0_and_2();
    for (method, code) in METHODS {
        for (weighted, raw) in WEIGHTINGS {
            let p = params(code, weighted, raw, 64);
            let api = through_api(&w, &p, &rows);
            let run_local = direct(&w, method, &p, &rows, false);
            assert_ne!(
                api.1, run_local.1,
                "{method:?} weighted={weighted} raw={raw}"
            );
        }
        let relative = through_api(&w, &params(code, true, false, 64), &rows);
        let raw = through_api(&w, &params(code, true, true, 64), &rows);
        assert_ne!(relative.1, raw.1, "{method:?}: raw_counts changed nothing");
    }
}

// ---------------------------------------------------------------------------
// Sketch semantics
// ---------------------------------------------------------------------------

/// A query engine streams rows in whatever order and batching it likes, so
/// neither may change a sketch or a distance.
#[test]
fn multi_batch_shuffled_input_sketches_identically() {
    let w = World::new();
    let rows = common::test_rows();
    let shuffled = common::shuffled(&rows);
    common::assert_no_sample_arrives_sorted(&shuffled, 3);
    for weighted in [false, true] {
        let p = dmh(weighted);
        let one = through_api(&w, &p, &rows);
        let batches = common::batched(&shuffled, 2, weighted)
            .into_iter()
            .map(Ok)
            .collect();
        let mut inp = input_from(common::schema_of(weighted), batches);
        let (status, s) = sketch(&w, &p, &mut inp, 3);
        assert_eq!(status, DF_OK, "{}", w.error());
        let many = (
            handle(s).ids.clone(),
            sketch_values(&handle(s).sketches),
            bits(&distances(&w, s)),
        );
        unsafe { df_sketches_free(s) };
        assert_eq!(many, one, "weighted={weighted}");
        assert_eq!(one.2.len(), 3);
    }
}

/// With fewer than two sketched samples there is nothing to compare. For a
/// query over a filtered table that is an ordinary outcome, not a failure: the
/// result is DF_OK, no samples, and a distance stream with a schema and no rows.
#[test]
fn fewer_than_two_nonempty_samples_is_ok_and_empty() {
    let w = World::new();
    let sample_0: Vec<_> = common::test_rows()
        .into_iter()
        .filter(|r| r.0 == 0)
        .collect();
    for weighted in [false, true] {
        let cases = [
            (
                "no samples",
                input_from(common::schema_of(weighted), vec![]),
                0,
            ),
            (
                "no batches",
                input_from(common::schema_of(weighted), vec![]),
                3,
            ),
            ("one sample", input(&sample_0, weighted), 3),
        ];
        for (label, mut inp, n) in cases {
            let (status, s) = sketch(&w, &dmh(weighted), &mut inp, n);
            assert_eq!(status, DF_OK, "{label} weighted={weighted}: {}", w.error());
            assert_eq!(samples_of(s), Vec::<i64>::new(), "{label}");
            assert_eq!(distances(&w, s).len(), 0, "{label}");
            unsafe { df_sketches_free(s) };
        }
    }
}

/// The caller resolves feature names to tree nodes, and a feature is a tip. An
/// entry on an internal node means that resolution went wrong, and sketching it
/// anyway would quietly credit a whole clade, so it is refused and named.
#[test]
fn a_non_tip_node_index_is_rejected_naming_it() {
    let w = World::new();
    let mut rows = common::test_rows();
    rows.push((1, 2, 1.0)); // node 2 is the parent of nodes 3 and 4
    for weighted in [false, true] {
        let (status, s) = sketch(&w, &dmh(weighted), &mut input(&rows, weighted), 3);
        assert_eq!(status, DF_ERR_INVALID_INPUT, "weighted={weighted}");
        assert!(s.is_null());
        let msg = w.error();
        assert!(
            msg.contains("node_idx 2") && msg.contains("sample 1") && msg.contains("tip"),
            "{msg}"
        );
    }
}

/// The tip check reads the tree by node id, so an id past the tree's end must
/// be an error from the range check, not an out-of-bounds panic.
#[test]
fn a_node_index_outside_the_tree_is_rejected_not_a_panic() {
    let w = World::new();
    let mut rows = common::test_rows();
    rows.push((0, 99, 1.0));
    for weighted in [false, true] {
        let (status, s) = sketch(&w, &dmh(weighted), &mut input(&rows, weighted), 3);
        assert_eq!(
            status,
            DF_ERR_INVALID_INPUT,
            "weighted={weighted}: {}",
            w.error()
        );
        assert!(s.is_null());
        assert!(w.error().contains("99"), "{}", w.error());
    }
}

/// A sample with nothing to sketch gets no sketch, so the caller needs the list
/// of who survived. Sample 1 has an entry, but on node 0, a tip with no branch
/// of positive length above it; samples 0 and 2 are kept.
#[test]
fn samples_report_kept_ids_and_skip_a_dropped_sample() {
    let w = World::new();
    let mut rows = samples_0_and_2();
    rows.push((1, 0, 5.0));
    for weighted in [false, true] {
        let s = sketch_ok(&w, &dmh(weighted), &rows, 3);
        assert_eq!(samples_of(s), vec![0, 2], "weighted={weighted}");
        unsafe { df_sketches_free(s) };
    }
}

/// Distances name samples by the caller's own sample_idx, not by position in
/// the sketch set, so the caller needs no second join to read them.
#[test]
fn distances_ids_are_the_callers_sample_idx() {
    let w = World::new();
    let rows: Vec<_> = samples_0_and_2()
        .into_iter()
        .map(|(s, n, v)| (if s == 0 { 1 } else { 4 }, n, v))
        .collect();
    let s = sketch_ok(&w, &dmh(false), &rows, 5);
    let pairs: Vec<_> = bits(&distances(&w, s))
        .into_iter()
        .map(|(i, j, _)| (i, j))
        .collect();
    assert_eq!(pairs, vec![(1, 4)]);
    unsafe { df_sketches_free(s) };
}

/// batch_rows bounds every output batch, which is how the caller bounds memory,
/// and moves only the batch boundaries, never a distance.
#[test]
fn batches_respect_config_batch_rows() {
    let rows = common::test_rows();
    let expected = {
        let w = World::new();
        let s = sketch_ok(&w, &dmh(false), &rows, 3);
        let d = bits(&distances(&w, s));
        unsafe { df_sketches_free(s) };
        d
    };
    assert_eq!(expected.len(), 3);
    for batch_rows in [1u64, 2, 3, 4] {
        let w = World::with(0, batch_rows);
        let s = sketch_ok(&w, &dmh(false), &rows, 3);
        let batches = distances(&w, s);
        assert!(
            batches.iter().all(|b| b.num_rows() as u64 <= batch_rows),
            "batch_rows = {batch_rows}"
        );
        assert_eq!(bits(&batches), expected, "batch_rows = {batch_rows}");
        if batch_rows == 1 {
            assert_eq!(batches.len(), 3);
        }
        unsafe { df_sketches_free(s) };
    }
}

// ---------------------------------------------------------------------------
// Lifetime and threads
// ---------------------------------------------------------------------------

/// df_distances itself must hand its stream the context's pool: every result
/// test would still pass if it ran on rayon's global pool instead, since
/// results do not depend on the pool, but the caller's thread budget would be
/// silently ignored. The stream holds the pool from creation until release.
#[test]
#[cfg_attr(target_family = "wasm", ignore = "rayon cannot spawn threads on wasm")]
fn df_distances_gives_its_stream_the_ctx_pool() {
    let w = World::with_threads(2);
    let s = sketch_ok(&w, &dmh(false), &common::test_rows(), 3);
    let holders = || Arc::strong_count(unsafe { &*w.ctx }.pool.as_ref().unwrap());
    assert_eq!(holders(), 1);
    let mut stream = FFI_ArrowArrayStream::empty();
    assert_eq!(unsafe { df_distances(w.ctx, s, &mut stream) }, DF_OK);
    assert_eq!(holders(), 2, "the stream does not hold the context's pool");
    drop(stream);
    assert_eq!(
        holders(),
        1,
        "releasing the stream did not let go of the pool"
    );
    unsafe { df_sketches_free(s) };
}

/// A query engine releases a result stream long after the call that made it,
/// often after the objects it came from are gone. The stream must not depend
/// on them, including on the context's pool.
#[test]
fn a_stream_outlives_its_ctx_and_sketches() {
    let threads = if cfg!(target_family = "wasm") { 0 } else { 2 };
    let w = World::with_threads(threads);
    let s = sketch_ok(&w, &dmh(true), &common::test_rows(), 3);
    let expected = bits(&distances(&w, s));
    let mut stream = FFI_ArrowArrayStream::empty();
    assert_eq!(unsafe { df_distances(w.ctx, s, &mut stream) }, DF_OK);
    unsafe { df_sketches_free(s) };
    drop(w);
    let got = bits(&drain_stream(stream));
    assert_eq!(got, expected);
    assert_eq!(got.len(), 3);
}

/// The thread count is a resource choice, so it must never show in a result.
#[test]
#[cfg_attr(target_family = "wasm", ignore = "rayon cannot spawn threads on wasm")]
fn output_is_identical_whatever_the_thread_count() {
    let (one, many) = (
        World::with_threads(1),
        World::with_threads(distinct_thread_count()),
    );
    for weighted in [false, true] {
        let p = dmh(weighted);
        let rows = common::test_rows();
        assert_eq!(
            through_api(&one, &p, &rows),
            through_api(&many, &p, &rows),
            "weighted={weighted}"
        );
    }
}

/// Decision 2: the caller's stream is drained inside the context's pool, so its
/// thread budget covers the reading as well as the sketching.
#[test]
#[cfg_attr(target_family = "wasm", ignore = "rayon cannot spawn threads on wasm")]
fn input_get_next_runs_inside_the_ctx_pool() {
    let n = distinct_thread_count();
    let w = World::with_threads(n);
    let mut inp = input(&common::test_rows(), false);
    let (status, s) = sketch(&w, &dmh(false), &mut inp, 3);
    assert_eq!(status, DF_OK, "{}", w.error());
    let seen = inp.seen.lock().unwrap().clone();
    assert!(seen.len() >= 2, "{seen:?}"); // one batch, then the end
    for (threads, index) in seen {
        assert_eq!(threads, n as usize);
        assert!(index.is_some(), "get_next ran on the calling thread");
    }
    unsafe { df_sketches_free(s) };
}

/// A distance stream computes in its context's pool whichever thread calls
/// get_next, and still does after the context is freed, since the stream holds
/// the pool itself. Checked through the exported callback a C consumer calls.
#[test]
#[cfg_attr(target_family = "wasm", ignore = "rayon cannot spawn threads on wasm")]
fn exported_stream_work_runs_inside_the_ctx_pool() {
    let n = distinct_thread_count();
    let w = World::with_threads(n);
    let seen = Seen::default();
    let probe = Probe {
        inner: Box::new(common::reader(
            Arc::new(dartunifrac_arrow::output_schema()),
            vec![],
        )),
        drops: Arc::default(),
        seen: seen.clone(),
    };
    let pool = unsafe { &*w.ctx }.pool.clone();
    let mut stream = FFI_ArrowArrayStream::new(Box::new(PoolReader {
        inner: Box::new(probe),
        pool,
        done: false,
    }));
    drop(w);
    let (rc, array) = c_get_next(&mut stream);
    assert_eq!((rc, array.is_none()), (0, true));
    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].0, n as usize);
    assert!(seen[0].1.is_some(), "get_next ran on the calling thread");
}

// ---------------------------------------------------------------------------
// Failures inside an exported stream
// ---------------------------------------------------------------------------

/// Fails on its first batch: by panicking, or with an error whose text has a NUL.
struct Failing {
    panic: bool,
}

impl Iterator for Failing {
    type Item = Result<RecordBatch, ArrowError>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.panic {
            panic!("boom\0tail");
        }
        Some(Err(ArrowError::ComputeError("bad\0text".into())))
    }
}

impl RecordBatchReader for Failing {
    fn schema(&self) -> SchemaRef {
        Arc::new(dartunifrac_arrow::output_schema())
    }
}

fn exported_failing(panic: bool, pool: Option<Arc<ThreadPool>>) -> FFI_ArrowArrayStream {
    let inner = Box::new(Failing { panic });
    FFI_ArrowArrayStream::new(Box::new(PoolReader {
        inner,
        pool,
        done: false,
    }))
}

/// No pool, and (where threads exist) a dedicated one, where a panic happens on
/// a worker and crosses back through rayon before the barrier sees it.
fn pools() -> Vec<Option<Arc<ThreadPool>>> {
    let mut pools = vec![None];
    if cfg!(not(target_family = "wasm")) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        pools.push(Some(Arc::new(pool)));
    }
    pools
}

/// The stream's own get_next, called the way a C consumer calls it.
fn c_get_next(s: &mut FFI_ArrowArrayStream) -> (c_int, Option<FFI_ArrowArray>) {
    let mut array = FFI_ArrowArray::empty();
    let rc = unsafe { s.get_next().unwrap()(s, &mut array) };
    (rc, (!array.is_released()).then_some(array))
}

fn c_last_error(s: &mut FFI_ArrowArrayStream) -> String {
    let p = unsafe { s.get_last_error().unwrap()(s) };
    text(p).expect("a failed get_next leaves a message")
}

/// arrow-rs's exported get_next is extern "C" with no panic barrier, so a panic
/// in our reader would abort the host. It becomes a stream error instead, with
/// the NUL in its payload spelled out (arrow-rs aborts on a NUL in an error
/// message too), and the stream then ends.
#[test]
#[cfg_attr(
    not(panic = "unwind"),
    ignore = "panic=abort: catch_unwind cannot catch"
)]
fn a_panic_inside_the_exported_stream_becomes_an_error_then_the_end() {
    for pool in pools() {
        let label = if pool.is_some() {
            "dedicated pool"
        } else {
            "no pool"
        };
        let mut stream = exported_failing(true, pool);
        let (rc, array) = c_get_next(&mut stream);
        assert!(rc != 0 && array.is_none(), "{label}");
        let msg = c_last_error(&mut stream);
        assert!(msg.contains("panic: boom\\0tail"), "{label}: {msg}");
        let (rc, array) = c_get_next(&mut stream);
        assert_eq!(
            (rc, array.is_none()),
            (0, true),
            "{label}: the stream did not end"
        );
    }
}

/// The same abort waits for an ordinary error whose text holds a NUL.
#[test]
fn an_error_with_a_nul_inside_the_exported_stream_is_sanitised_not_an_abort() {
    for pool in pools() {
        let mut stream = exported_failing(false, pool);
        let (rc, array) = c_get_next(&mut stream);
        assert!(rc != 0 && array.is_none());
        let msg = c_last_error(&mut stream);
        assert!(msg.contains("bad\\0text"), "{msg}");
    }
}

// ---------------------------------------------------------------------------
// Null pointers and reset outputs
// ---------------------------------------------------------------------------

/// Memory as a C caller hands over an out-param: uninitialised. Filled here
/// with bytes that are not a released struct, so a callee that fails without
/// resetting it is caught.
fn garbage<T>() -> MaybeUninit<T> {
    let mut m = MaybeUninit::uninit();
    unsafe { ptr::write_bytes(m.as_mut_ptr(), 0xAB, 1) };
    m
}

/// Whether an out-param came back released. Never drops one that did not:
/// its release would be a garbage pointer.
fn released_array(m: MaybeUninit<FFI_ArrowArray>) -> bool {
    let a = unsafe { m.assume_init() };
    let released = a.is_released();
    if !released {
        std::mem::forget(a);
    }
    released
}

fn released_schema(m: MaybeUninit<FFI_ArrowSchema>) -> bool {
    let s = unsafe { m.assume_init() };
    let released = s.release().is_none();
    if !released {
        std::mem::forget(s);
    }
    released
}

fn released_stream(m: MaybeUninit<FFI_ArrowArrayStream>) -> bool {
    let s = unsafe { m.assume_init() };
    let released = s.release().is_none();
    if !released {
        std::mem::forget(s);
    }
    released
}

/// A NULL is a status, never a crash, and every Arrow out-param the call was
/// given is left released, so a caller's cleanup path can always release it.
#[test]
fn null_pointers_on_every_new_entry_point_return_a_status_and_reset_outputs() {
    let w = World::new();
    let s = sketch_ok(&w, &dmh(false), &common::test_rows(), 3);
    let col_sums = common::test_table().col_sums;

    let mut out = sentinel();
    let status = unsafe {
        df_sketch(
            w.ctx,
            w.tree,
            &dmh(false),
            ptr::null_mut(),
            3,
            col_sums.as_ptr(),
            &mut out,
        )
    };
    assert_eq!(status, DF_ERR_NULL_POINTER);
    assert!(out.is_null());
    assert_eq!(w.error(), "null pointer: input");

    for (label, sk, with_array, with_schema) in [
        ("sketches", ptr::null(), true, true),
        ("out", s.cast_const(), false, true),
        ("out_schema", s.cast_const(), true, false),
    ] {
        clear_thread_error();
        let (mut array, mut schema) = (garbage::<FFI_ArrowArray>(), garbage::<FFI_ArrowSchema>());
        let a = if with_array {
            array.as_mut_ptr()
        } else {
            ptr::null_mut()
        };
        let sc = if with_schema {
            schema.as_mut_ptr()
        } else {
            ptr::null_mut()
        };
        assert_eq!(
            unsafe { df_sketch_samples(sk, a, sc) },
            DF_ERR_NULL_POINTER,
            "{label}"
        );
        assert_eq!(thread_error(), Some(format!("null pointer: {label}")));
        if with_array {
            assert!(released_array(array), "{label}: array not reset");
        }
        if with_schema {
            assert!(released_schema(schema), "{label}: schema not reset");
        }
    }

    // A NULL ctx reports on the thread; otherwise on the ctx.
    for (label, ctx, sk) in [
        ("ctx", ptr::null_mut(), s.cast_const()),
        ("sketches", w.ctx, ptr::null()),
    ] {
        clear_thread_error();
        let mut stream = garbage::<FFI_ArrowArrayStream>();
        assert_eq!(
            unsafe { df_distances(ctx, sk, stream.as_mut_ptr()) },
            DF_ERR_NULL_POINTER,
            "{label}"
        );
        let msg = if ctx.is_null() {
            thread_error()
        } else {
            ctx_error(ctx)
        };
        assert_eq!(msg, Some(format!("null pointer: {label}")));
        assert!(released_stream(stream), "{label}: stream not reset");
    }
    assert_eq!(
        unsafe { df_distances(w.ctx, s, ptr::null_mut()) },
        DF_ERR_NULL_POINTER
    );
    assert_eq!(w.error(), "null pointer: out");

    unsafe {
        df_sketches_free(s);
        df_sketches_free(ptr::null_mut());
    }
}

// ===========================================================================
// Fingerprints (M6)
// ===========================================================================

// ---------------------------------------------------------------------------
// The tree's term
// ---------------------------------------------------------------------------

/// df_tree_new keeps the digest of the arrays exactly as the caller passed
/// them, -1 roots and all, rather than of its own `usize` copy, which is a
/// different width on wasm32. This is a wiring test: on a 64-bit host the two
/// would hash alike, so only a wasm32 run of the known answers below can tell
/// them apart.
#[test]
fn df_tree_new_keeps_the_digest_of_the_callers_arrays() {
    let ctx = new_ctx();
    let (parent, lens) = fixture_arrays();
    let digest = tree_digest(&parent, &lens);
    for _ in 0..2 {
        let (status, tree) = tree_new(ctx, &parent, &lens);
        assert_eq!(status, DF_OK, "{:?}", ctx_error(ctx));
        assert_eq!(unsafe { &*tree }.digest, digest);
        unsafe { df_tree_free(tree) };
    }
    // Not vacuous: a constant digest would also be "kept".
    assert_ne!(digest, tree_digest(&parent[1..], &lens[1..]));
    unsafe { df_ctx_free(ctx) };
}

/// The tree's term is everything core reads from the tree: each parent and each
/// branch length, at every node. Changing any one element changes the digest.
/// One that skipped an element (the unused node 0, say) would let two different
/// trees share sketches. The smallest change is used: a parent moved to another
/// in-range node, and a branch length one ulp away.
#[test]
fn the_tree_digest_changes_with_every_element_of_either_array() {
    let (parent, lens) = fixture_arrays();
    let base = tree_digest(&parent, &lens);
    assert_eq!(tree_digest(&parent, &lens), base, "not deterministic");
    for i in 0..parent.len() {
        let mut p = parent.clone();
        p[i] = if p[i] == 1 { 2 } else { 1 };
        assert_ne!(tree_digest(&p, &lens), base, "parent[{i}]");
        let mut l = lens.clone();
        l[i] = f64::from_bits(l[i].to_bits() ^ 1);
        assert_ne!(tree_digest(&parent, &l), base, "branch_length[{i}]");
    }
}

/// Branch lengths are hashed as bits, not as values, so -0.0 and 0.0 differ.
/// Core sketches neither, so two such trees sketch alike: refusing to compare
/// their sketches costs a recomputation and nothing else, where a canonicalising
/// rule would be one more thing to get wrong.
#[test]
fn the_tree_digest_hashes_branch_lengths_as_bits() {
    let (parent, mut lens) = fixture_arrays();
    let base = tree_digest(&parent, &lens);
    assert_eq!(lens[0].to_bits(), 0.0f64.to_bits());
    lens[0] = -0.0;
    assert_ne!(tree_digest(&parent, &lens), base);
}

/// Node numbering acts as part of the seed (id-space.md): the same topology
/// numbered differently changes every distance. Swapping nodes 8 (a tip) and 9
/// (the parent of 10-12), siblings under node 7, is such a renumbering, and the
/// key must treat it as another tree.
#[test]
fn the_tree_digest_tells_two_numberings_of_one_topology_apart() {
    let (parent, lens) = fixture_arrays();
    let (mut p, mut l) = (parent.clone(), lens.clone());
    l.swap(8, 9);
    for x in p.iter_mut().filter(|x| **x == 9) {
        *x = 8;
    }
    assert_eq!((p[8], p[9]), (7, 7), "8 and 9 stay siblings under 7");
    let ctx = new_ctx();
    let (status, tree) = tree_new(ctx, &p, &l);
    assert_eq!(status, DF_OK, "the renumbered tree is a valid tree");
    assert_ne!(unsafe { &*tree }.digest, tree_digest(&parent, &lens));
    unsafe {
        df_tree_free(tree);
        df_ctx_free(ctx);
    }
}

// ---------------------------------------------------------------------------
// The key
// ---------------------------------------------------------------------------

/// The fixture tree under weighted DMH, by this build.
fn fixture_key() -> Key {
    let (parent, lens) = fixture_arrays();
    Key::new(
        tree_digest(&parent, &lens),
        &params(DF_METHOD_DMH, true, false, 16),
    )
}

/// Key::new is where df_params_t and the build meet. Each parameter is carried
/// across unchanged, and the build's terms are this build's own.
#[test]
fn the_key_carries_the_callers_parameters_and_this_builds_identity() {
    let p = df_params_t {
        method: DF_METHOD_TMH,
        k: 33,
        seed: 99,
        bbits: 64,
        weighted: true,
        raw_counts: true,
        data_version: 0xDEAD_BEEF,
    };
    let key = Key::new([7; 32], &p);
    assert_eq!(
        (key.tree, key.method, key.k, key.seed, key.bbits),
        ([7; 32], DF_METHOD_TMH, 33, 99, 64)
    );
    assert_eq!(
        (key.weighted, key.raw_counts, key.data_version),
        (true, true, 0xDEAD_BEEF)
    );
    assert_eq!(key.dartminhash, DARTMINHASH_VERSION);
    assert_eq!(key.library, env!("CARGO_PKG_VERSION"));
    // The full target triple, which starts with the architecture on every
    // supported target (not on i686, whose ARCH is "x86"; see abi_struct_sizes).
    assert!(
        key.target.starts_with(std::env::consts::ARCH),
        "target {:?}",
        key.target
    );
    assert_eq!(key.libm, libm_digest());
    assert_eq!(key.selftest, selftest_digest());
}

/// Every term of the compatibility key (API-DESIGN §3, id-space.md) must reach
/// the fingerprint, or two sets that differ in it would be compared. Each is
/// changed alone. Every result differs from the base and from every other one:
/// a digest that, say, summed weighted and raw_counts would let (true, false)
/// pass for (false, true).
#[test]
fn every_key_field_and_the_format_tag_reach_the_fingerprint() {
    let base = fixture_key();
    let variants: [(&str, Key); 13] = [
        // The tree: its topology, branch lengths and node numbering.
        ("tree", Key { tree: [1; 32], ..base }),
        // The sketcher and its parameters, each of which changes sketch values.
        (
            "method",
            Key {
                method: DF_METHOD_TMH,
                ..base
            },
        ),
        ("k", Key { k: base.k + 1, ..base }),
        (
            "seed",
            Key {
                seed: base.seed + 1,
                ..base
            },
        ),
        ("bbits", Key { bbits: 32, ..base }),
        (
            "weighted",
            Key {
                weighted: !base.weighted,
                ..base
            },
        ),
        (
            "raw_counts",
            Key {
                raw_counts: !base.raw_counts,
                ..base
            },
        ),
        // The caller's data: rarefied sketches must not mix with unrarefied ones.
        (
            "data_version",
            Key {
                data_version: 1,
                ..base
            },
        ),
        // The hash family: another DartMinHash release may hash differently.
        // Not a real next release, so no future pin can equal it.
        (
            "dartminhash",
            Key {
                dartminhash: "999.0.0",
                ..base
            },
        ),
        // This library: a release may change how sketches are made (Decision 5).
        (
            "library",
            Key {
                library: "999.0.0",
                ..base
            },
        ),
        // The platform, and the libm tmh's -ln(u) draws through.
        (
            "target",
            Key {
                target: "riscv64gc-unknown-linux-gnu",
                ..base
            },
        ),
        ("libm", Key { libm: [2; 32], ..base }),
        // What this build's sketcher computes, whatever its version says.
        (
            "selftest",
            Key {
                selftest: [3; 32],
                ..base
            },
        ),
    ];
    let mut seen = vec![("base", base.digest())];
    for (field, key) in variants {
        seen.push((field, key.digest()));
    }
    // The format version: a new encoding must not read an old one's rows.
    seen.push((
        "format tag",
        base.digest_with("dartunifrac/sketch-key/v2"),
    ));
    assert_eq!(base.digest_with(KEY_TAG), base.digest());
    for (i, (a, da)) in seen.iter().enumerate() {
        for (b, db) in &seen[..i] {
            assert_ne!(da, db, "{a} and {b} give the same fingerprint");
        }
    }
}

/// Strings in the key are length-prefixed. Without that, moving a character
/// from one to the next would hash the same bytes: "0.1.8" then "0.3.2", and
/// "0.1.80" then ".3.2", both read "0.1.80.3.2".
#[test]
fn moving_a_character_between_two_key_strings_changes_the_fingerprint() {
    let base = Key {
        dartminhash: "0.1.8",
        library: "0.3.2",
        ..fixture_key()
    };
    let moved = Key {
        dartminhash: "0.1.80",
        library: ".3.2",
        ..base
    };
    assert_ne!(base.digest(), moved.digest());
}

/// Known answers. Every other fingerprint test is relative, so a change to the
/// encoding (native-endian for little-endian, two fields swapped, a narrower
/// length prefix) would pass them all on this host, and silently orphan every
/// stored sketch unless KEY_TAG moved with it. These digests were computed
/// outside this code, by Python's hashlib over the encoding the docs describe:
/// each string as a u64 length then its bytes; integers fixed-width
/// little-endian; bools as one byte each; branch lengths as f64 bits. If one
/// changes, the encoding changed: bump the tag rather than the expected value.
/// The key's build terms (versions, target, libm, self-test) are fields here,
/// so both answers hold on every platform.
#[test]
fn the_encoding_gives_known_answers_computed_independently() {
    let (parent, lens) = fixture_arrays();
    assert_eq!(
        hex(&tree_digest(&parent, &lens)),
        "5c82e311d035bc50b0defcca2ada9eb2513179458ac9def8edeb29d614b1b96c"
    );
    let key = Key {
        tree: [0x11; 32],
        method: 1,
        k: 2048,
        seed: 1337,
        bbits: 16,
        weighted: true,
        raw_counts: false,
        data_version: 42,
        dartminhash: "0.1.8",
        library: "0.3.2",
        target: "aarch64-apple-darwin",
        libm: [0x22; 32],
        selftest: [0x33; 32],
    };
    assert_eq!(
        hex(&key.digest()),
        "0e2cebf268c56fb7e973a6f3b0a9f9170fb8c0bd89a4117b327e59b5e26e9e78"
    );
}

/// The DartMinHash term is a constant, so it is only true if the build really
/// uses that release. The manifest pins it exactly, so no build graph, a
/// consumer's included, can resolve another release under a key that names
/// this one (a caret range would let it). Bumping the pin fails here until the
/// constant, and so every fingerprint, follows. The lock needs no check of its
/// own: an exact pin leaves Cargo nothing else to resolve.
#[test]
fn the_dartminhash_version_in_the_key_is_the_one_pinned_exactly() {
    let pin = format!("dartminhash = \"={DARTMINHASH_VERSION}\"");
    let manifest = include_str!("../Cargo.toml");
    assert!(
        manifest.lines().any(|l| l.trim() == pin),
        "Cargo.toml has no `{pin}`"
    );
}

/// The libm term measures ln where tmh uses it. One result changed by one ulp,
/// the size of difference that broke two tmh golden vectors between x86-64
/// Linux and an arm64 Mac, changes the digest. Across platforms this test is
/// vacuous by design: a process can only see its own libm.
#[test]
fn the_libm_digest_sees_a_one_ulp_difference_in_ln() {
    let here = libm_digest();
    assert_eq!(libm_digest(), here, "not stable within a process");
    assert_eq!(libm_digest_with(f64::ln), here);
    let first = std::cell::Cell::new(true);
    let one_off = |u: f64| {
        let r = u.ln();
        match first.replace(false) {
            true => f64::from_bits(r.to_bits() + 1),
            false => r,
        }
    };
    assert_ne!(libm_digest_with(one_off), here);
}

/// Core's sketcher, as the self-test calls it.
fn real(t: &Tree, tb: &Table, p: &SketchParams) -> Result<dartunifrac_core::SketchSet, dartunifrac_core::CoreError> {
    build_sketches(t, tb, p, "")
}

/// The self-test term is what this build's sketcher actually computes. One
/// sketch value changed in any one of its six runs (each method, unweighted,
/// weighted and raw) changes the digest, and each run's change gives a digest of
/// its own. That is what catches what no version string can: dartminhash's
/// `mixed_tab` feature, a patched or forked dartminhash, a libm function other
/// than ln, or a change to core between releases.
#[test]
fn the_selftest_sees_one_changed_value_in_any_of_its_runs() {
    let here = selftest_digest_with(real);
    assert_eq!(selftest_digest(), here);
    assert_eq!(selftest_digest(), here, "not stable within a process");
    let mut seen = vec![here];
    for (method, weighted, raw) in SELFTEST_RUNS {
        let changed = selftest_digest_with(|t, tb, p| {
            let mut set = real(t, tb, p)?;
            if (p.method, p.weighted, p.raw_counts) == (method, weighted, raw) {
                set.sketches[0][0] ^= 1;
            }
            Ok(set)
        });
        let label = format!("{method:?} weighted={weighted} raw={raw}");
        assert!(!seen.contains(&changed), "{label}: the change was not seen");
        seen.push(changed);
    }
}

/// Sketches do not depend on the thread count, so neither may the self-test:
/// otherwise two contexts of one process could disagree on every fingerprint.
#[test]
#[cfg_attr(target_family = "wasm", ignore = "rayon cannot spawn threads on wasm")]
fn the_selftest_is_the_same_in_any_pool() {
    let pool = |n: usize| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap();
    let n = distinct_thread_count() as usize;
    let one = pool(1).install(|| selftest_digest_with(real));
    let many = pool(n).install(|| selftest_digest_with(real));
    assert_eq!(one, many);
    assert_eq!(one, selftest_digest());
}

// ---------------------------------------------------------------------------
// A sketch set's fingerprint
// ---------------------------------------------------------------------------

fn fingerprint_of(s: *const df_sketches_t) -> [u8; DF_FINGERPRINT_LEN] {
    let mut out = [0; DF_FINGERPRINT_LEN];
    assert_eq!(
        unsafe { df_sketches_fingerprint(s, out.as_mut_ptr()) },
        DF_OK,
        "{:?}",
        thread_error()
    );
    out
}

/// df_sketch stamps each set with the key of its tree and parameters, exactly
/// as Key::new builds it, so the fingerprint is the documented key and nothing
/// else.
#[test]
fn a_sketch_set_carries_the_key_of_its_tree_and_parameters() {
    let w = World::new();
    let p = params(DF_METHOD_TMH, true, true, 32);
    let s = sketch_ok(&w, &p, &common::test_rows(), 3);
    let (parent, lens) = fixture_arrays();
    let expected = Key::new(tree_digest(&parent, &lens), &p).digest();
    assert_eq!(fingerprint_of(s), expected);
    assert_eq!(handle(s).k, p.k);
    unsafe { df_sketches_free(s) };
}

/// Each df_params_t field changed in turn from `base`, which must be weighted
/// and not raw_counts, so that every variant is itself valid.
fn key_variants(base: &df_params_t) -> Vec<(&'static str, df_params_t)> {
    assert!(base.weighted && !base.raw_counts && base.bbits == 16);
    vec![
        (
            "method",
            df_params_t {
                method: base.method ^ 1,
                ..*base
            },
        ),
        ("k", df_params_t { k: base.k + 1, ..*base }),
        (
            "seed",
            df_params_t {
                seed: base.seed + 1,
                ..*base
            },
        ),
        ("bbits", df_params_t { bbits: 32, ..*base }),
        (
            "weighted",
            df_params_t {
                weighted: false,
                ..*base
            },
        ),
        (
            "raw_counts",
            df_params_t {
                raw_counts: true,
                ..*base
            },
        ),
        (
            "data_version",
            df_params_t {
                data_version: base.data_version + 1,
                ..*base
            },
        ),
    ]
}

/// The fixture tree with one branch length's last bit changed: another tree,
/// which still holds every tip the table names.
fn nudged_tree() -> World {
    let (parent, mut lens) = fixture_arrays();
    lens[12] = f64::from_bits(lens[12].to_bits() + 1);
    let ctx = new_ctx();
    let (status, tree) = tree_new(ctx, &parent, &lens);
    assert_eq!(status, DF_OK);
    World { ctx, tree }
}

/// End to end through df_sketch: each df_params_t field, and the tree, give a
/// set its own fingerprint, so an import or a cross comparison can refuse to
/// mix them. The tree here differs from the fixture by one branch length's last
/// bit, and still holds every tip the table names.
#[test]
fn each_parameter_and_the_tree_give_a_set_its_own_fingerprint() {
    let rows = common::test_rows();
    let fingerprint = |w: &World, p: &df_params_t| {
        let s = sketch_ok(w, p, &rows, 3);
        let f = fingerprint_of(s);
        unsafe { df_sketches_free(s) };
        f
    };
    let w = World::new();
    let base = params(DF_METHOD_DMH, true, false, 16);
    let mut seen = vec![("base", fingerprint(&w, &base))];
    for (field, p) in &key_variants(&base) {
        seen.push((*field, fingerprint(&w, p)));
    }
    seen.push(("tree", fingerprint(&nudged_tree(), &base)));

    for (i, (a, da)) in seen.iter().enumerate() {
        for (b, db) in &seen[..i] {
            assert_ne!(da, db, "{a} and {b} give the same fingerprint");
        }
    }
}

/// The fingerprint names what makes sketches comparable, not the sketches. A
/// different table, an empty result, another thread count or another batch
/// size all leave it unchanged. Otherwise sets sketched in separate runs, which
/// is what portable sketches exist for, could never be merged.
#[test]
#[cfg_attr(target_family = "wasm", ignore = "rayon cannot spawn threads on wasm")]
fn the_fingerprint_ignores_the_samples_and_the_run() {
    let p = dmh(true);
    let w = World::new();
    let all = sketch_ok(&w, &p, &common::test_rows(), 3);
    let some = sketch_ok(&w, &p, &samples_0_and_2(), 3);
    let sample_0: Vec<_> = common::test_rows()
        .into_iter()
        .filter(|r| r.0 == 0)
        .collect();
    let empty = sketch_ok(&w, &p, &sample_0, 3);
    assert_eq!(samples_of(empty), Vec::<i64>::new());
    let elsewhere = World::with(distinct_thread_count(), 7);
    let other_run = sketch_ok(&elsewhere, &p, &common::test_rows(), 3);
    let expected = fingerprint_of(all);
    for (label, s) in [("some", some), ("empty", empty), ("other run", other_run)] {
        assert_eq!(fingerprint_of(s), expected, "{label}");
    }
    for s in [all, some, empty, other_run] {
        unsafe { df_sketches_free(s) };
    }
}

/// A NULL is a status, reported on the thread since there is no ctx, and the
/// caller's buffer is left as it was rather than half-written.
#[test]
fn fingerprint_null_pointers_are_a_status_and_leave_the_buffer_alone() {
    let w = World::new();
    let s = sketch_ok(&w, &dmh(false), &common::test_rows(), 3);

    clear_thread_error();
    let mut out = [0xAB; DF_FINGERPRINT_LEN];
    let status = unsafe { df_sketches_fingerprint(ptr::null(), out.as_mut_ptr()) };
    assert_eq!(status, DF_ERR_NULL_POINTER);
    assert_eq!(thread_error().as_deref(), Some("null pointer: sketches"));
    assert_eq!(out, [0xAB; DF_FINGERPRINT_LEN]);

    clear_thread_error();
    let status = unsafe { df_sketches_fingerprint(s, ptr::null_mut()) };
    assert_eq!(status, DF_ERR_NULL_POINTER);
    assert_eq!(thread_error().as_deref(), Some("null pointer: out"));
    unsafe { df_sketches_free(s) };
}

// ===========================================================================
// Export and import (M6)
// ===========================================================================

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// df_sketches_export that must succeed.
fn export(w: &World, s: *const df_sketches_t) -> FFI_ArrowArrayStream {
    let mut out = FFI_ArrowArrayStream::empty();
    assert_eq!(
        unsafe { df_sketches_export(w.ctx, s, &mut out) },
        DF_OK,
        "{}",
        w.error()
    );
    out
}

fn import(
    w: &World,
    p: &df_params_t,
    stream: &mut FFI_ArrowArrayStream,
) -> (df_status_t, *mut df_sketches_t) {
    let mut out = sentinel();
    let status = unsafe { df_sketches_import(w.ctx, w.tree, p, stream, &mut out) };
    (status, out)
}

/// df_sketches_import that must succeed.
fn import_ok(w: &World, p: &df_params_t, stream: &mut FFI_ArrowArrayStream) -> *mut df_sketches_t {
    let (status, s) = import(w, p, stream);
    assert_eq!(status, DF_OK, "{}", w.error());
    s
}

/// Exported batches handed back as a caller's stream, as a store would return
/// them.
fn stored(batches: &[RecordBatch]) -> Input {
    input_from(
        batches[0].schema(),
        batches.iter().cloned().map(Ok).collect(),
    )
}

/// Everything a set is through the API: its sample ids, its values at its
/// width, its fingerprint, k, whether it is weighted, and its distances.
type Snapshot = (
    Vec<i64>,
    (u32, Vec<Vec<u64>>),
    [u8; DF_FINGERPRINT_LEN],
    u32,
    bool,
    Vec<(i64, i64, u32)>,
);

fn snapshot(w: &World, s: *const df_sketches_t) -> Snapshot {
    let h = handle(s);
    (
        samples_of(s),
        sketch_values(&h.sketches),
        fingerprint_of(s),
        h.k,
        h.weighted,
        bits(&distances(w, s)),
    )
}

fn sizes(batches: &[RecordBatch]) -> Vec<usize> {
    batches.iter().map(|b| b.num_rows()).collect()
}

/// Four samples on the fixture tree, each touching three or four tips, so either
/// half of them still sketches (core empties a set of fewer than two), and the
/// per-sample totals a weighted run needs.
fn four_samples() -> (Vec<(i64, i64, f64)>, Vec<f64>) {
    let rows = vec![
        (0, 3, 2.0),
        (0, 6, 5.0),
        (0, 8, 3.0),
        (1, 5, 3.0),
        (1, 10, 9.0),
        (1, 11, 6.0),
        (2, 3, 4.0),
        (2, 6, 7.0),
        (2, 12, 3.0),
        (3, 5, 1.0),
        (3, 8, 4.0),
        (3, 11, 2.0),
        (3, 12, 5.0),
    ];
    (rows, vec![10.0, 18.0, 14.0, 12.0])
}

/// df_sketch of `rows` over `col_sums.len()` samples, which must succeed.
fn sketch_table(
    w: &World,
    p: &df_params_t,
    rows: &[(i64, i64, f64)],
    col_sums: &[f64],
) -> *mut df_sketches_t {
    let mut inp = input(rows, p.weighted);
    let mut out = sentinel();
    let n = col_sums.len() as i64;
    let status = unsafe {
        df_sketch(w.ctx, w.tree, p, &mut inp.stream, n, col_sums.as_ptr(), &mut out)
    };
    assert_eq!(status, DF_OK, "{}", w.error());
    out
}

// ---------------------------------------------------------------------------
// Round trip
// ---------------------------------------------------------------------------

/// Acceptance 1: a set exported and imported is the set, bit for bit, for every
/// method, weighting and width. The stream goes straight from one call to the
/// other, as a C caller would pass it.
#[test]
fn export_then_import_reproduces_the_set_bit_for_bit() {
    let w = World::new();
    for (_, method) in METHODS {
        for (weighted, raw_counts) in WEIGHTINGS {
            for bbits in [16, 32, 64] {
                let p = params(method, weighted, raw_counts, bbits);
                let label = format!("method {method}, weighted {weighted}, raw {raw_counts}, bbits {bbits}");
                let s = sketch_ok(&w, &p, &common::test_rows(), 3);
                let want = snapshot(&w, s);
                assert_eq!(want.0, vec![0, 1, 2], "{label}");
                let mut stream = export(&w, s);
                let back = import_ok(&w, &p, &mut stream);
                assert!(stream.release().is_none(), "{label}: not consumed");
                assert_eq!(snapshot(&w, back), want, "{label}");
                unsafe {
                    df_sketches_free(s);
                    df_sketches_free(back);
                }
            }
        }
    }
}

/// What a store receives: the documented schema at the set's own k and width,
/// the set's sample ids ascending, its fingerprint on every row, and its values.
#[test]
fn export_writes_the_sets_ids_fingerprint_and_values() {
    let w = World::new();
    for bbits in [16, 32, 64] {
        let p = params(DF_METHOD_DMH, true, false, bbits);
        let s = sketch_ok(&w, &p, &samples_0_and_2(), 3);
        let reader = RecordBatchStreamReader::try_new(export(&w, s)).unwrap();
        let schema = dartunifrac_arrow::sketches_schema(p.k as usize, bbits as u8).unwrap();
        assert_eq!(*reader.schema(), schema, "bbits {bbits}");
        let batches: Vec<RecordBatch> = reader.map(|b| b.unwrap()).collect();
        let rows = common::sketch_rows(&batches);
        let (width, values) = sketch_values(&handle(s).sketches);
        assert_eq!(width, bbits);
        let ids: Vec<i64> = rows.iter().map(|r| r.0).collect();
        assert_eq!(ids, vec![0, 2], "bbits {bbits}");
        for (r, (_, f, v)) in rows.iter().enumerate() {
            assert_eq!(f[..], fingerprint_of(s), "bbits {bbits}, row {r}");
            assert_eq!(*v, values[r], "bbits {bbits}, row {r}");
        }
        unsafe { df_sketches_free(s) };
    }
}

/// An export batch holds at most max(1, batch_rows / k) rows. batch_rows then
/// bounds the values a batch carries, as it bounds the pairs of a distance
/// batch, so a large k cannot make a large batch. Here k is 16.
#[test]
fn export_batches_hold_at_most_batch_rows_over_k_rows() {
    for (batch_rows, want) in [
        (1, vec![1, 1, 1]),
        (16, vec![1, 1, 1]),
        (33, vec![2, 1]),
        (48, vec![3]),
        (0, vec![3]),
    ] {
        let w = World::with(0, batch_rows);
        let s = sketch_ok(&w, &dmh(false), &common::test_rows(), 3);
        assert_eq!(
            sizes(&drain_stream(export(&w, s))),
            want,
            "batch_rows {batch_rows}"
        );
        unsafe { df_sketches_free(s) };
    }
}

/// Like a distance stream, an export builds each batch in its context's pool,
/// so the caller's thread budget covers it, and so the stream holds the pool
/// from creation until release.
#[test]
#[cfg_attr(target_family = "wasm", ignore = "rayon cannot spawn threads on wasm")]
fn df_sketches_export_gives_its_stream_the_ctx_pool() {
    let w = World::with_threads(2);
    let s = sketch_ok(&w, &dmh(false), &common::test_rows(), 3);
    let holders = || Arc::strong_count(unsafe { &*w.ctx }.pool.as_ref().unwrap());
    assert_eq!(holders(), 1);
    let stream = export(&w, s);
    assert_eq!(holders(), 2, "the stream does not hold the context's pool");
    drop(stream);
    assert_eq!(holders(), 1, "releasing the stream did not let go of the pool");
    unsafe { df_sketches_free(s) };
}

/// A store writes an export long after the call that made it. The stream must
/// not depend on the set or the context.
#[test]
fn an_export_outlives_its_ctx_and_sketches() {
    let threads = if cfg!(target_family = "wasm") { 0 } else { 2 };
    let w = World::with_threads(threads);
    let s = sketch_ok(&w, &dmh(true), &common::test_rows(), 3);
    let want = common::sketch_rows(&drain_stream(export(&w, s)));
    let stream = export(&w, s);
    unsafe { df_sketches_free(s) };
    drop(w);
    assert_eq!(common::sketch_rows(&drain_stream(stream)), want);
    assert_eq!(want.len(), 3);
}

/// Acceptance 2, findings §2 through the API: two halves of a table, sketched
/// in separate calls and exported, then read back as one stream, shuffled and
/// in mixed batches, give the distances one joint df_sketch gives, bit for bit.
/// That is what lets a caller grow a store a few samples at a time.
#[test]
fn merging_separately_sketched_halves_equals_one_joint_sketch() {
    let (rows, col_sums) = four_samples();
    let half = |keep: [i64; 2]| -> Vec<_> {
        rows.iter().copied().filter(|r| keep.contains(&r.0)).collect()
    };
    // k = 16: one row per export batch in `one`, two in `two`.
    let (one, two) = (World::with(0, 16), World::with(0, 32));
    for (_, method) in METHODS {
        for (weighted, raw_counts) in WEIGHTINGS {
            let p = params(method, weighted, raw_counts, 16);
            let label = format!("method {method}, weighted {weighted}, raw {raw_counts}");
            let joint = sketch_table(&one, &p, &rows, &col_sums);
            let want = snapshot(&one, joint);
            assert_eq!(want.0, vec![0, 1, 2, 3], "{label}");
            assert!(
                want.5.iter().any(|t| t.2 != want.5[0].2),
                "{label}: every distance is equal, so a mis-paired merge would pass"
            );

            let a = sketch_table(&one, &p, &half([0, 2]), &col_sums);
            let b = sketch_table(&two, &p, &half([1, 3]), &col_sums);
            let (a_rows, b_rows) = (drain_stream(export(&one, a)), drain_stream(export(&two, b)));
            assert_eq!((sizes(&a_rows), sizes(&b_rows)), (vec![1, 1], vec![2]));
            // Samples 1 and 3, then 2, then 0.
            let mixed = [b_rows[0].clone(), a_rows[1].clone(), a_rows[0].clone()];
            let mut inp = stored(&mixed);
            let merged = import_ok(&one, &p, &mut inp.stream);
            assert_eq!(snapshot(&one, merged), want, "{label}");
            unsafe {
                for s in [joint, a, b, merged] {
                    df_sketches_free(s);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Refusals
// ---------------------------------------------------------------------------

/// Acceptance 3, end to end: rows exported under one key and imported under any
/// other (another tree, or any one df_params_t field changed) are refused,
/// naming a sample, instead of becoming plausible, wrong distances. That holds
/// for k and bbits too: the fingerprint is checked before the rows' shape, so
/// the message names the real cause.
#[test]
fn import_under_any_other_key_is_rejected_naming_a_sample() {
    let w = World::new();
    let base = params(DF_METHOD_DMH, true, false, 16);
    let s = sketch_ok(&w, &base, &common::test_rows(), 3);
    let rows = drain_stream(export(&w, s));
    let elsewhere = nudged_tree();
    let mut cases: Vec<(&str, &World, df_params_t)> = key_variants(&base)
        .into_iter()
        .map(|(field, p)| (field, &w, p))
        .collect();
    cases.push(("tree", &elsewhere, df_params_t { ..base }));
    for (label, world, p) in cases {
        let mut inp = stored(&rows);
        let (status, out) = import(world, &p, &mut inp.stream);
        assert_eq!(status, DF_ERR_INVALID_INPUT, "{label}: {}", world.error());
        assert!(out.is_null(), "{label}");
        let m = world.error();
        assert!(
            m.contains("fingerprint") && m.contains("sample_idx 0"),
            "{label}: should name the fingerprint and sample_idx 0; got {m:?}"
        );
    }
    // The same rows under their own key import: the refusals are the key's.
    let mut inp = stored(&rows);
    let back = import_ok(&w, &base, &mut inp.stream);
    unsafe {
        df_sketches_free(back);
        df_sketches_free(s);
    }
}

/// The rule df_sketch keeps, kept here too: the caller cannot tell from a status
/// whether its stream was read, so it is always consumed, released exactly
/// once, whatever happens.
#[test]
fn import_stream_is_consumed_exactly_once_on_every_status() {
    let w = World::new();
    let good = dmh(false);
    let s = sketch_ok(&w, &good, &common::test_rows(), 3);
    let rows = drain_stream(export(&w, s));
    let foreign = df_params_t {
        data_version: 1,
        ..good
    };
    let bad = df_params_t { k: 0, ..good };
    let wrong_schema = || {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(vec![1]))])
            .unwrap();
        input_from(schema, vec![Ok(batch)])
    };
    let next_fails = || {
        input_from(
            rows[0].schema(),
            vec![Err(ArrowError::ComputeError("broke".into()))],
        )
    };
    type Call<'a> =
        Box<dyn Fn(*mut FFI_ArrowArrayStream, *mut *mut df_sketches_t) -> df_status_t + 'a>;
    let with = |ctx, tree, p: *const df_params_t| -> Call {
        Box::new(move |inp, out| unsafe { df_sketches_import(ctx, tree, p, inp, out) })
    };
    let ok = || with(w.ctx, w.tree, &good);
    let cases: Vec<(&str, Input, df_status_t, Call)> = vec![
        (
            "out NULL",
            stored(&rows),
            DF_ERR_NULL_POINTER,
            Box::new(|inp, _| ok()(inp, ptr::null_mut())),
        ),
        (
            "ctx NULL",
            stored(&rows),
            DF_ERR_NULL_POINTER,
            with(ptr::null_mut(), w.tree, &good),
        ),
        (
            "tree NULL",
            stored(&rows),
            DF_ERR_NULL_POINTER,
            with(w.ctx, ptr::null(), &good),
        ),
        (
            "params NULL",
            stored(&rows),
            DF_ERR_NULL_POINTER,
            with(w.ctx, w.tree, ptr::null()),
        ),
        (
            "bad params",
            stored(&rows),
            DF_ERR_INVALID_INPUT,
            with(w.ctx, w.tree, &bad),
        ),
        ("wrong schema", wrong_schema(), DF_ERR_INVALID_INPUT, ok()),
        ("get_next fails", next_fails(), DF_ERR_ARROW, ok()),
        (
            "another key",
            stored(&rows),
            DF_ERR_INVALID_INPUT,
            with(w.ctx, w.tree, &foreign),
        ),
        ("success", stored(&rows), DF_OK, ok()),
    ];
    for (label, mut inp, expected, call) in cases {
        let mut out = sentinel();
        let status = call(&mut inp.stream, &mut out);
        assert_eq!(status, expected, "{label}: {}", w.error());
        assert!(
            inp.stream.release().is_none(),
            "{label}: the caller's stream still has a release"
        );
        assert_eq!(
            inp.drops.load(SeqCst),
            1,
            "{label}: released {} times",
            inp.drops.load(SeqCst)
        );
        if status == DF_OK {
            unsafe { df_sketches_free(out) };
        } else if label != "out NULL" {
            // That case passes NULL in place of `out`, so `out` is never seen.
            assert!(out.is_null(), "{label}: out was not reset");
        }
    }

    // Already released: refused, and its release is not called a second time.
    let mut inp = stored(&rows);
    drop(std::mem::replace(
        &mut inp.stream,
        FFI_ArrowArrayStream::empty(),
    ));
    let mut out = sentinel();
    assert_eq!(ok()(&mut inp.stream, &mut out), DF_ERR_ARROW);
    assert!(out.is_null());
    assert_eq!(inp.drops.load(SeqCst), 1);
    unsafe { df_sketches_free(s) };
}

/// As for df_sketch, the caller's stream is read inside the context's pool, so
/// its thread budget covers the reading too.
#[test]
#[cfg_attr(target_family = "wasm", ignore = "rayon cannot spawn threads on wasm")]
fn import_get_next_runs_inside_the_ctx_pool() {
    let n = distinct_thread_count();
    let w = World::with_threads(n);
    let s = sketch_ok(&w, &dmh(false), &common::test_rows(), 3);
    let mut inp = stored(&drain_stream(export(&w, s)));
    let back = import_ok(&w, &dmh(false), &mut inp.stream);
    let seen = inp.seen.lock().unwrap().clone();
    assert!(seen.len() >= 2, "{seen:?}"); // one batch, then the end
    for (threads, index) in seen {
        assert_eq!(threads, n as usize);
        assert!(index.is_some(), "get_next ran on the calling thread");
    }
    unsafe {
        df_sketches_free(back);
        df_sketches_free(s);
    }
}

/// A NULL is a status, never a crash; an out-param is reset on failure, so a
/// caller's cleanup path can always release or free it.
#[test]
fn export_and_import_null_pointers_return_a_status_and_reset_outputs() {
    let w = World::new();
    let s = sketch_ok(&w, &dmh(false), &common::test_rows(), 3);

    // A NULL ctx reports on the thread; otherwise on the ctx.
    for (label, ctx, sk) in [
        ("ctx", ptr::null_mut(), s.cast_const()),
        ("sketches", w.ctx, ptr::null()),
    ] {
        clear_thread_error();
        let mut stream = garbage::<FFI_ArrowArrayStream>();
        assert_eq!(
            unsafe { df_sketches_export(ctx, sk, stream.as_mut_ptr()) },
            DF_ERR_NULL_POINTER,
            "{label}"
        );
        let msg = if ctx.is_null() {
            thread_error()
        } else {
            ctx_error(ctx)
        };
        assert_eq!(msg, Some(format!("null pointer: {label}")));
        assert!(released_stream(stream), "{label}: stream not reset");
    }
    assert_eq!(
        unsafe { df_sketches_export(w.ctx, s, ptr::null_mut()) },
        DF_ERR_NULL_POINTER
    );
    assert_eq!(w.error(), "null pointer: out");

    let rows = drain_stream(export(&w, s));
    let p = dmh(false);
    for (label, ctx, tree, params) in [
        ("ctx", ptr::null_mut(), w.tree.cast_const(), &p as *const df_params_t),
        ("tree", w.ctx, ptr::null(), &p),
        ("params", w.ctx, w.tree, ptr::null()),
    ] {
        clear_thread_error();
        let mut inp = stored(&rows);
        let mut out = sentinel();
        let status = unsafe { df_sketches_import(ctx, tree, params, &mut inp.stream, &mut out) };
        assert_eq!(status, DF_ERR_NULL_POINTER, "{label}");
        let msg = if ctx.is_null() {
            thread_error()
        } else {
            ctx_error(ctx)
        };
        assert_eq!(msg, Some(format!("null pointer: {label}")));
        assert!(out.is_null(), "{label}: out not reset");
    }
    let mut out = sentinel();
    let status = unsafe { df_sketches_import(w.ctx, w.tree, &p, ptr::null_mut(), &mut out) };
    assert_eq!(status, DF_ERR_NULL_POINTER);
    assert_eq!(w.error(), "null pointer: input");
    assert!(out.is_null());
    let mut inp = stored(&rows);
    let status = unsafe { df_sketches_import(w.ctx, w.tree, &p, &mut inp.stream, ptr::null_mut()) };
    assert_eq!(status, DF_ERR_NULL_POINTER);
    assert_eq!(w.error(), "null pointer: out");

    unsafe { df_sketches_free(s) };
}

// ---------------------------------------------------------------------------
// Edge sizes
// ---------------------------------------------------------------------------

/// A set of fewer than two sketched samples is empty, and still exports: no
/// rows, under the schema of its own k and width, so a store made from it takes
/// a later set's rows. It imports back as an empty set with the same
/// fingerprint.
#[test]
fn an_empty_set_exports_and_imports_as_an_empty_set() {
    let w = World::new();
    let p = params(DF_METHOD_TMH, false, false, 32);
    let sample_0: Vec<_> = common::test_rows()
        .into_iter()
        .filter(|r| r.0 == 0)
        .collect();
    let s = sketch_ok(&w, &p, &sample_0, 3);
    assert_eq!(samples_of(s), Vec::<i64>::new());

    let reader = RecordBatchStreamReader::try_new(export(&w, s)).unwrap();
    assert_eq!(
        *reader.schema(),
        dartunifrac_arrow::sketches_schema(16, 32).unwrap()
    );
    assert_eq!(reader.map(|b| b.unwrap().num_rows()).sum::<usize>(), 0);

    let mut stream = export(&w, s);
    let back = import_ok(&w, &p, &mut stream);
    assert_eq!(snapshot(&w, back), snapshot(&w, s));
    assert_eq!(sketch_values(&handle(back).sketches), (32, vec![]));
    unsafe {
        df_sketches_free(back);
        df_sketches_free(s);
    }
}

/// One row imports as a set of one, where df_sketch of one sample gives an
/// empty set. Core refuses fewer than two samples because there is nothing to
/// compare, but one stored sample is the start of a store, or one side of a
/// cross comparison (M7). On its own it has no pairs.
#[test]
fn a_one_row_import_is_kept_and_has_no_pairs() {
    let w = World::new();
    let p = dmh(true);
    let s = sketch_ok(&w, &p, &common::test_rows(), 3);
    let rows = drain_stream(export(&w, s));
    assert_eq!(sizes(&rows), vec![3]);
    let mut inp = stored(&[rows[0].slice(1, 1)]);
    let one = import_ok(&w, &p, &mut inp.stream);
    assert_eq!(samples_of(one), vec![1]);
    let (width, values) = sketch_values(&handle(s).sketches);
    assert_eq!(
        sketch_values(&handle(one).sketches),
        (width, vec![values[1].clone()])
    );
    assert_eq!(fingerprint_of(one), fingerprint_of(s));
    assert!(bits(&distances(&w, one)).is_empty());
    unsafe {
        df_sketches_free(one);
        df_sketches_free(s);
    }
}

// ===========================================================================
// Cross distances (M7)
// ===========================================================================

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// df_distances_cross that must succeed, drained.
fn cross(w: &World, rows: *const df_sketches_t, cols: *const df_sketches_t) -> Vec<RecordBatch> {
    let mut out = FFI_ArrowArrayStream::empty();
    assert_eq!(
        unsafe { df_distances_cross(w.ctx, rows, cols, &mut out) },
        DF_OK,
        "{}",
        w.error()
    );
    drain_stream(out)
}

/// Pairs in `(i, j)` order. A cross stream comes tile by tile, so comparisons
/// that are about values rather than order sort first.
fn by_pair(mut v: Vec<(i64, i64, u32)>) -> Vec<(i64, i64, u32)> {
    v.sort_unstable_by_key(|t| (t.0, t.1));
    v
}

/// The naive cross of two sets' own values: every rows × cols pair through the
/// kernel, row-major. Widening to u64 keeps every slot's equality, so the
/// distances are the ones at the sets' width.
fn naive_cross(rows: *const df_sketches_t, cols: *const df_sketches_t) -> Vec<(i64, i64, u32)> {
    let (r, c) = (handle(rows), handle(cols));
    let ((wr, a), (wc, b)) = (sketch_values(&r.sketches), sketch_values(&c.sketches));
    assert_eq!(wr, wc, "the reference compares one width");
    let mut out = Vec::new();
    for (&i, x) in r.ids.iter().zip(&a) {
        for (&j, y) in c.ids.iter().zip(&b) {
            out.push((i, j, unifrac_from_sketches(x, y, r.weighted).to_bits()));
        }
    }
    out
}

/// `n` deterministic samples on the fixture tree's seven tips, each touching
/// three to five of them with counts of 1 to 9, and each sample's total. Enough
/// samples to split into several groups, which `four_samples` is not.
fn synthetic_samples(n: i64) -> (Vec<(i64, i64, f64)>, Vec<f64>) {
    const TIPS: [i64; 7] = [3, 5, 6, 8, 10, 11, 12];
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let (mut rows, mut totals) = (Vec::new(), vec![0.0; n as usize]);
    for s in 0..n {
        let touched = 3 + (next() % 3) as usize;
        let start = next() as usize % TIPS.len();
        for t in 0..touched {
            // A stride of 3 is coprime with 7, so the tips are distinct.
            let tip = TIPS[(start + 3 * t) % TIPS.len()];
            let count = (1 + next() % 9) as f64;
            rows.push((s, tip, count));
            totals[s as usize] += count;
        }
    }
    (rows, totals)
}

fn samples_in(rows: &[(i64, i64, f64)], ids: std::ops::Range<i64>) -> Vec<(i64, i64, f64)> {
    rows.iter().copied().filter(|r| ids.contains(&r.0)).collect()
}

/// Two separately sketched sets of the synthetic samples: 0..5 and 5..12.
fn two_sets(w: &World, p: &df_params_t) -> (*mut df_sketches_t, *mut df_sketches_t) {
    let (rows, totals) = synthetic_samples(12);
    (
        sketch_table(w, p, &samples_in(&rows, 0..5), &totals),
        sketch_table(w, p, &samples_in(&rows, 5..12), &totals),
    )
}

/// A raw handle that may cross threads, for the test that shares one set.
#[derive(Clone, Copy)]
struct Shared(*const df_sketches_t);
// SAFETY: the header's contract: a df_sketches_t is immutable once built and
// may be shared across threads and contexts. That is what the test checks.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    /// Through a method, so a closure captures the whole wrapper, which is
    /// Send, rather than (under edition 2024's disjoint capture) its pointer.
    fn get(self) -> *const df_sketches_t {
        self.0
    }
}

// ---------------------------------------------------------------------------
// Values
// ---------------------------------------------------------------------------

/// SC1 through the C ABI: every rows × cols pair of two separately sketched
/// sets, with each side's own ids, bit for bit with the kernel on the sets'
/// own values, for every method, weighting and width.
#[test]
fn df_distances_cross_matches_a_naive_cross_bit_for_bit() {
    let w = World::with(0, 4); // tiles of 2 × 2, so the rectangle spans several
    for (_, method) in METHODS {
        for (weighted, raw) in WEIGHTINGS {
            for bbits in [16, 32, 64] {
                let p = params(method, weighted, raw, bbits);
                let (a, b) = two_sets(&w, &p);
                let label = format!("method {method}, weighted {weighted}, raw {raw}, bbits {bbits}");
                assert_eq!(samples_of(a), vec![0, 1, 2, 3, 4], "{label}");
                assert_eq!(samples_of(b), vec![5, 6, 7, 8, 9, 10, 11], "{label}");
                let got = by_pair(bits(&cross(&w, a, b)));
                assert_eq!(got.len(), 35, "{label}: every rows × cols pair once");
                assert_eq!(got, by_pair(naive_cross(a, b)), "{label}");
                assert!(got.iter().any(|t| t.2 != got[0].2), "{label}: distances do not vary");
                unsafe {
                    df_sketches_free(a);
                    df_sketches_free(b);
                }
            }
        }
    }
}

/// SC2, for downstream applications: samples sketched in separate groups, one
/// group retained through export and import, and the within-group and
/// cross-group blocks assembled from df_distances and df_distances_cross. Each
/// assembled pair equals the one joint run's, and together they are the joint
/// run, each pair once, cross-group pairs included. Small tiles and the default
/// both. It checks the distances only, nothing computed from them.
#[test]
fn separately_sketched_blocks_equal_joint_distances() {
    let (rows, totals) = synthetic_samples(12);
    for batch_rows in [4u64, 0] {
        let w = World::with(0, batch_rows);
        for (_, method) in METHODS {
            for (weighted, raw) in WEIGHTINGS {
                for bbits in [16, 32, 64] {
                    let p = params(method, weighted, raw, bbits);
                    let label = format!(
                        "batch_rows {batch_rows}, method {method}, weighted {weighted}, raw {raw}, bbits {bbits}"
                    );
                    let all = sketch_table(&w, &p, &rows, &totals);
                    let joint = by_pair(bits(&distances(&w, all)));
                    assert_eq!(joint.len(), 66, "{label}");
                    assert!(joint.iter().any(|t| t.2 != joint[0].2), "{label}: distances do not vary");

                    let sketched = sketch_table(&w, &p, &samples_in(&rows, 0..4), &totals);
                    let mut kept = stored(&drain_stream(export(&w, sketched)));
                    let retained = import_ok(&w, &p, &mut kept.stream);
                    let group_a = sketch_table(&w, &p, &samples_in(&rows, 4..8), &totals);
                    let group_b = sketch_table(&w, &p, &samples_in(&rows, 8..12), &totals);

                    let mut blocks = Vec::new();
                    blocks.push(distances(&w, retained)); // within the retained group
                    for group in [group_a, group_b] {
                        blocks.push(distances(&w, group)); // within the group
                        blocks.push(cross(&w, group, retained)); // group × retained
                    }
                    blocks.push(cross(&w, group_a, group_b)); // across the two groups
                    if batch_rows == 4 {
                        for batch in blocks.iter().flatten() {
                            assert!(batch.num_rows() <= 4, "{label}: a batch exceeds batch_rows");
                        }
                    }
                    let assembled = by_pair(
                        blocks
                            .iter()
                            .flat_map(|b| bits(b))
                            .map(|(i, j, d)| (i.min(j), i.max(j), d))
                            .collect(),
                    );
                    assert_eq!(assembled, joint, "{label}");
                    unsafe {
                        for s in [all, sketched, retained, group_a, group_b] {
                            df_sketches_free(s);
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The fingerprint
// ---------------------------------------------------------------------------

/// SC3: two sets whose fingerprints differ are not comparable, whichever side
/// each is on. The call fails before anything is streamed, and names both
/// fingerprints, so the caller can tell which store a set came from. Each
/// df_params_t field and the tree in turn.
#[test]
fn sets_whose_fingerprints_differ_are_refused_naming_both() {
    let w = World::new();
    let base = params(DF_METHOD_DMH, true, false, 16);
    let (rows, totals) = synthetic_samples(12);
    let a = sketch_table(&w, &base, &samples_in(&rows, 0..5), &totals);
    let elsewhere = nudged_tree();
    let mut cases: Vec<(&str, &World, df_params_t)> = key_variants(&base)
        .into_iter()
        .map(|(field, p)| (field, &w, p))
        .collect();
    cases.push(("tree", &elsewhere, df_params_t { ..base }));
    for (label, world, p) in cases {
        let b = sketch_table(world, &p, &samples_in(&rows, 5..12), &totals);
        for (rows_side, cols_side) in [(a, b), (b, a)] {
            let mut out = garbage::<FFI_ArrowArrayStream>();
            assert_eq!(
                unsafe { df_distances_cross(w.ctx, rows_side, cols_side, out.as_mut_ptr()) },
                DF_ERR_INVALID_INPUT,
                "{label}"
            );
            assert!(released_stream(out), "{label}: the stream was not reset");
            let m = w.error();
            assert!(
                m.contains("fingerprint")
                    && m.contains(&hex(&fingerprint_of(a)))
                    && m.contains(&hex(&fingerprint_of(b))),
                "{label}: should name both fingerprints; got {m:?}"
            );
        }
        unsafe { df_sketches_free(b) };
    }
    // Under one key the same samples cross: the refusals are the key's.
    let b = sketch_table(&w, &base, &samples_in(&rows, 5..12), &totals);
    assert_eq!(bits(&cross(&w, a, b)).len(), 35);
    unsafe {
        df_sketches_free(a);
        df_sketches_free(b);
    }
}

// ---------------------------------------------------------------------------
// Edge cases (G1: no special handling)
// ---------------------------------------------------------------------------

/// The same set on both sides is the full square: every pair in both orders
/// with one value, a zero diagonal, and the upper half df_distances' triangle.
#[test]
fn the_same_set_on_both_sides_gives_the_full_square() {
    let w = World::with(0, 4);
    let s = sketch_ok(&w, &dmh(true), &common::test_rows(), 3);
    let got = by_pair(bits(&cross(&w, s, s)));
    assert_eq!(got.len(), 9);
    for &(i, j, d) in &got {
        if i == j {
            assert_eq!(d, 0f32.to_bits(), "sample {i} against itself");
        } else {
            assert!(got.contains(&(j, i, d)), "({i}, {j}) is not symmetric");
        }
    }
    let upper: Vec<_> = got.iter().copied().filter(|t| t.0 < t.1).collect();
    assert_eq!(upper, by_pair(bits(&distances(&w, s))));
    unsafe { df_sketches_free(s) };
}

/// df_sketch of one sample gives an empty set, and an empty side gives an
/// empty stream, on either side, with a readable schema.
#[test]
fn an_empty_set_on_either_side_gives_an_empty_stream() {
    let w = World::new();
    let p = dmh(false);
    let rows = common::test_rows();
    let s = sketch_ok(&w, &p, &rows, 3);
    let one: Vec<_> = rows.iter().copied().filter(|r| r.0 == 0).collect();
    let empty = sketch_ok(&w, &p, &one, 3);
    assert!(samples_of(empty).is_empty());
    for (label, r, c) in [("rows", empty, s), ("cols", s, empty), ("both", empty, empty)] {
        assert!(cross(&w, r, c).is_empty(), "an empty {label} side should give no batches");
    }
    unsafe {
        df_sketches_free(empty);
        df_sketches_free(s);
    }
}

/// A set of one, which only an import can make, crosses like any other: M6
/// kept one-row imports for exactly this.
#[test]
fn a_one_row_import_crosses_like_any_set() {
    let w = World::new();
    let p = dmh(true);
    let s = sketch_ok(&w, &p, &common::test_rows(), 3);
    let rows = drain_stream(export(&w, s));
    let mut inp = stored(&[rows[0].slice(1, 1)]);
    let one = import_ok(&w, &p, &mut inp.stream);
    let got = by_pair(bits(&cross(&w, one, s)));
    assert_eq!(
        got.iter().map(|t| (t.0, t.1)).collect::<Vec<_>>(),
        vec![(1, 0), (1, 1), (1, 2)]
    );
    assert_eq!(got, by_pair(naive_cross(one, s)));
    unsafe {
        df_sketches_free(one);
        df_sketches_free(s);
    }
}

// ---------------------------------------------------------------------------
// The stream's contract (SC5)
// ---------------------------------------------------------------------------

/// Like df_distances' stream, a cross stream holds what it needs: it outlives
/// both sets and the context.
#[test]
fn a_cross_stream_outlives_its_ctx_and_both_sets() {
    let threads = if cfg!(target_family = "wasm") { 0 } else { 2 };
    let w = World::with(threads, 4);
    let (a, b) = two_sets(&w, &dmh(true));
    let expected = bits(&cross(&w, a, b));
    let mut stream = FFI_ArrowArrayStream::empty();
    assert_eq!(unsafe { df_distances_cross(w.ctx, a, b, &mut stream) }, DF_OK);
    unsafe {
        df_sketches_free(a);
        df_sketches_free(b);
    }
    drop(w);
    let got = bits(&drain_stream(stream));
    assert_eq!(got, expected);
    assert_eq!(got.len(), 35);
}

#[test]
#[cfg_attr(target_family = "wasm", ignore = "rayon cannot spawn threads on wasm")]
fn df_distances_cross_gives_its_stream_the_ctx_pool() {
    let w = World::with_threads(2);
    let (a, b) = two_sets(&w, &dmh(false));
    let holders = || Arc::strong_count(unsafe { &*w.ctx }.pool.as_ref().unwrap());
    assert_eq!(holders(), 1);
    let mut stream = FFI_ArrowArrayStream::empty();
    assert_eq!(unsafe { df_distances_cross(w.ctx, a, b, &mut stream) }, DF_OK);
    assert_eq!(holders(), 2, "the stream does not hold the context's pool");
    drop(stream);
    assert_eq!(holders(), 1, "releasing the stream did not let go of the pool");
    unsafe {
        df_sketches_free(a);
        df_sketches_free(b);
    }
}

/// The thread count is a resource choice, so it must never show in a result,
/// order included.
#[test]
#[cfg_attr(target_family = "wasm", ignore = "rayon cannot spawn threads on wasm")]
fn cross_output_is_identical_whatever_the_thread_count() {
    let run = |threads: i32| {
        let w = World::with(threads, 4);
        let (a, b) = two_sets(&w, &dmh(true));
        let got = bits(&cross(&w, a, b));
        unsafe {
            df_sketches_free(a);
            df_sketches_free(b);
        }
        got
    };
    assert_eq!(run(1), run(distinct_thread_count()));
}

/// A caller may fetch blocks from several worker threads at once, each crossing
/// its own batch against one shared set. The header allows it (a set is
/// immutable and may be shared across threads and contexts); this holds it to
/// that. Every thread has its own context, and gets what one thread alone gets
/// on a context configured the same way.
#[test]
#[cfg_attr(target_family = "wasm", ignore = "no threads to spawn on wasm")]
fn one_set_crossed_from_several_threads_at_once_gives_one_answer() {
    let w = World::new();
    let p = dmh(true);
    let (rows, totals) = synthetic_samples(12);
    let retained = sketch_table(&w, &p, &samples_in(&rows, 0..4), &totals);
    let batches: Vec<*mut df_sketches_t> = [4..6, 6..8, 8..10, 10..12]
        .into_iter()
        .map(|ids| sketch_table(&w, &p, &samples_in(&rows, ids), &totals))
        .collect();
    // The threads' own configuration: the order depends on batch_rows (G2).
    let solo = World::with(2, 4);
    let alone: Vec<_> = batches.iter().map(|&b| bits(&cross(&solo, b, retained))).collect();
    let shared = Shared(retained);
    let together: Vec<Vec<(i64, i64, u32)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = batches
            .iter()
            .map(|&b| {
                let batch = Shared(b);
                scope.spawn(move || {
                    let own = World::with(2, 4);
                    let mut last = Vec::new();
                    for _ in 0..8 {
                        last = bits(&cross(&own, batch.get(), shared.get()));
                    }
                    last
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("no thread panics")).collect()
    });
    assert_eq!(together, alone);
    unsafe {
        for b in batches {
            df_sketches_free(b);
        }
        df_sketches_free(retained);
    }
}

// ---------------------------------------------------------------------------
// Pointers
// ---------------------------------------------------------------------------

/// A NULL is a status, never a crash, and the stream is left released. A NULL
/// ctx reports on the thread; otherwise on the ctx.
#[test]
fn df_distances_cross_null_pointers_return_a_status_and_reset_out() {
    let w = World::new();
    let (a, b) = two_sets(&w, &dmh(false));
    for (label, ctx, rows, cols) in [
        ("ctx", ptr::null_mut(), a.cast_const(), b.cast_const()),
        ("rows", w.ctx, ptr::null(), b.cast_const()),
        ("cols", w.ctx, a.cast_const(), ptr::null()),
    ] {
        clear_thread_error();
        let mut out = garbage::<FFI_ArrowArrayStream>();
        assert_eq!(
            unsafe { df_distances_cross(ctx, rows, cols, out.as_mut_ptr()) },
            DF_ERR_NULL_POINTER,
            "{label}"
        );
        let msg = if ctx.is_null() { thread_error() } else { ctx_error(ctx) };
        assert_eq!(msg, Some(format!("null pointer: {label}")));
        assert!(released_stream(out), "{label}: the stream was not reset");
    }
    assert_eq!(
        unsafe { df_distances_cross(w.ctx, a, b, ptr::null_mut()) },
        DF_ERR_NULL_POINTER
    );
    assert_eq!(w.error(), "null pointer: out");
    unsafe {
        df_sketches_free(a);
        df_sketches_free(b);
    }
}
