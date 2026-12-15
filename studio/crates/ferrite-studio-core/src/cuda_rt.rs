//! Dynamic CUDA runtime bridge + RAII [`DeviceBuf`] (Wave 2C-1).
//!
//! Loads `libcudart.so` / `cudart64_*.dll` through [`libloading`] (no build-time CUDA linkage),
//! binds the six runtime entry points the Studio pipeline needs (`cudaMalloc`, `cudaFree`,
//! `cudaMemcpy`, `cudaMemset`, `cudaDeviceSynchronize`, `cudaMemGetInfo`), and exposes a cached,
//! process-wide [`global_cuda_runtime`] probe so polling [`CudaRuntime::vram_info`] never
//! repeatedly `dlopen`/`dlclose`s the runtime.
//!
//! # Zero-UB lifetime invariant
//! [`CudaRuntime`] owns the `dlopen`'d [`Library`] behind an `Arc`, and every [`DeviceBuf`] holds
//! an `Arc<CudaRuntime>` — so the library handle ALWAYS outlives every device allocation and no
//! use-after-`dlclose` is possible.

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use libloading::Library;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Typed error surface for the dynamic CUDA runtime bridge.
#[derive(Debug, Error)]
pub enum CudaRtError {
    /// No loadable `libcudart` candidate resolved (probe exhausted).
    #[error("CUDA runtime offline: {0}")]
    Offline(String),
    /// Zero-byte allocation rejected before touching `cudaMalloc`.
    #[error("zero-size allocation rejected")]
    ZeroSize,
    /// Requested byte count exceeds buffer capacity.
    #[error("length mismatch: requested {requested}, capacity {capacity}")]
    LengthMismatch { requested: usize, capacity: usize },
    /// Overlapping D2D copy between the same allocation (CUDA forbids it).
    #[error("self-overlapping D2D copy rejected")]
    SelfOverlap,
    /// Non-zero `cudaError_t` status code.
    #[error("CUDA error {0}")]
    CudaError(i32),
    /// Runtime returned a null pointer where one was not permitted.
    #[error("null pointer returned from CUDA runtime")]
    NullPointer,
}

/// `cudaMemcpyKind` values bound by this module.
pub const MEMCPY_HOST_TO_DEVICE: i32 = 1;
pub const MEMCPY_DEVICE_TO_HOST: i32 = 2;
pub const MEMCPY_DEVICE_TO_DEVICE: i32 = 3;

type CudaMallocFn = unsafe extern "C" fn(*mut *mut c_void, usize) -> i32;
type CudaFreeFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CudaMemcpyFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> i32;
type CudaMemsetFn = unsafe extern "C" fn(*mut c_void, i32, usize) -> i32;
type CudaDeviceSynchronizeFn = unsafe extern "C" fn() -> i32;
type CudaMemGetInfoFn = unsafe extern "C" fn(*mut usize, *mut usize) -> i32;

/// Free/total device memory reported by `cudaMemGetInfo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramInfo {
    pub free_bytes: u64,
    pub total_bytes: u64,
    pub used_bytes: u64,
}

/// A loaded CUDA runtime: owns the `dlopen`'d library plus the six bound entry points.
pub struct CudaRuntime {
    // Kept alive for the lifetime of the runtime (and every `DeviceBuf` holding an `Arc` to it).
    _library: Arc<Library>,
    cuda_malloc: CudaMallocFn,
    cuda_free: CudaFreeFn,
    cuda_memcpy: CudaMemcpyFn,
    cuda_memset: CudaMemsetFn,
    cuda_device_synchronize: CudaDeviceSynchronizeFn,
    cuda_mem_get_info: CudaMemGetInfoFn,
}

impl CudaRuntime {
    /// Try every candidate path/name in order; return the first library whose six symbols resolve.
    pub fn probe(candidates: impl IntoIterator<Item = PathBuf>) -> Option<Arc<CudaRuntime>> {
        for path in candidates {
            // SAFETY: `Library::new` dlopens `path`; on failure we simply try the next candidate.
            let Ok(library) = (unsafe { Library::new(&path) }) else {
                continue;
            };
            let library = Arc::new(library);
            if let Some(rt) = Self::bind(&library) {
                return Some(Arc::new(rt));
            }
        }
        None
    }

    /// Resolve the six entry points inside an already-opened library.
    fn bind(library: &Arc<Library>) -> Option<CudaRuntime> {
        // SAFETY: each `get::<T>` copies a function pointer whose `extern "C"` signature matches
        // the CUDA runtime header verbatim; `library` outlives every returned pointer because the
        // caller keeps the `Arc<Library>` alive inside `CudaRuntime._library`.
        unsafe {
            let cuda_malloc = *library.get::<CudaMallocFn>(b"cudaMalloc\0").ok()?;
            let cuda_free = *library.get::<CudaFreeFn>(b"cudaFree\0").ok()?;
            let cuda_memcpy = *library.get::<CudaMemcpyFn>(b"cudaMemcpy\0").ok()?;
            let cuda_memset = *library.get::<CudaMemsetFn>(b"cudaMemset\0").ok()?;
            let cuda_device_synchronize = *library
                .get::<CudaDeviceSynchronizeFn>(b"cudaDeviceSynchronize\0")
                .ok()?;
            let cuda_mem_get_info = *library.get::<CudaMemGetInfoFn>(b"cudaMemGetInfo\0").ok()?;
            Some(CudaRuntime {
                _library: Arc::clone(library),
                cuda_malloc,
                cuda_free,
                cuda_memcpy,
                cuda_memset,
                cuda_device_synchronize,
                cuda_mem_get_info,
            })
        }
    }

    /// Candidate library paths/names, in probe order.
    ///
    /// 1. `$FDIT_CUDA_ROOT/lib64/libcudart.so` (explicit root override),
    /// 2. explicit sibling directory (if provided) — same file names inside it,
    /// 3. `/usr/local/cuda/lib64/libcudart.so`,
    /// 4. loader-resolved bare names (`libcudart.so.13`, `.12`, plain; on Windows `cudart64_*.dll`).
    pub fn candidates(explicit_dir: Option<&Path>) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for env_key in ["FDIT_CUDA_ROOT", "CUDA_PATH", "CUDA_HOME"] {
            if let Ok(root) = std::env::var(env_key)
                && !root.is_empty()
            {
                let rp = PathBuf::from(&root);
                out.push(rp.join("lib64").join("libcudart.so"));
                #[cfg(windows)]
                {
                    for sub in ["bin\\x64", "bin"] {
                        let bp = rp.join(sub);
                        out.push(bp.join("cudart64_13.dll"));
                        out.push(bp.join("cudart64_12.dll"));
                        out.push(bp.join("cudart64_110.dll"));
                    }
                }
            }
        }
        if let Some(dir) = explicit_dir {
            out.push(dir.join("libcudart.so"));
            out.push(dir.join("libcudart.so.13"));
            out.push(dir.join("libcudart.so.12"));
            #[cfg(windows)]
            {
                out.push(dir.join("cudart64_13.dll"));
                out.push(dir.join("cudart64_12.dll"));
                out.push(dir.join("cudart64_110.dll"));
            }
        }
        out.push(PathBuf::from("/usr/local/cuda/lib64/libcudart.so"));
        out.push(PathBuf::from("libcudart.so.13"));
        out.push(PathBuf::from("libcudart.so.12"));
        out.push(PathBuf::from("libcudart.so"));
        #[cfg(windows)]
        {
            out.push(PathBuf::from("cudart64_13.dll"));
            out.push(PathBuf::from("cudart64_12.dll"));
            out.push(PathBuf::from("cudart64_110.dll"));
        }
        out
    }

    /// Probe with the default candidate list (no explicit sibling dir).
    pub fn probe_default() -> Option<Arc<CudaRuntime>> {
        Self::probe(Self::candidates(None))
    }

    /// Device free/total memory via `cudaMemGetInfo`. Never re-dlopens: call on a cached runtime.
    pub fn vram_info(&self) -> Result<VramInfo, CudaRtError> {
        let mut free: usize = 0;
        let mut total: usize = 0;
        // SAFETY: `free`/`total` are live, correctly-aligned `usize` locals owned by this frame;
        // the runtime writes through them synchronously and returns before we read them.
        let status = unsafe { (self.cuda_mem_get_info)(&mut free, &mut total) };
        if status != 0 {
            return Err(CudaRtError::CudaError(status));
        }
        Ok(VramInfo {
            free_bytes: free as u64,
            total_bytes: total as u64,
            used_bytes: (total - free.min(total)) as u64,
        })
    }

    /// Block until all device work queued on the default stream completes.
    pub fn device_synchronize(&self) -> Result<(), CudaRtError> {
        // SAFETY: no arguments; the runtime synchronizes the current device context.
        let status = unsafe { (self.cuda_device_synchronize)() };
        if status != 0 {
            return Err(CudaRtError::CudaError(status));
        }
        Ok(())
    }

    /// Raw `cudaMemcpy` against this runtime (used by [`DeviceBuf`] transfers).
    ///
    /// On the default stream (0) this is **asynchronous with respect to the host**: the runtime
    /// returns once the transfer is *enqueued*, not completed. Ordering is guaranteed within the
    /// stream, so callers MUST [`CudaRuntime::device_synchronize`] (or equivalent) before reading
    /// results back on the host or reusing the source/destination regions.
    ///
    /// # Safety
    /// `dst` and `src` must be live pointers valid for `bytes` under `kind`: device pointers
    /// produced by this runtime's [`CudaRuntime::malloc`], or host slices whose lifetime covers
    /// any subsequent host-visible use of the copied data. The two regions must not overlap unless
    /// `kind` permits it.
    pub(crate) unsafe fn memcpy(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        kind: i32,
    ) -> Result<(), CudaRtError> {
        let status = unsafe { (self.cuda_memcpy)(dst, src, bytes, kind) };
        if status != 0 {
            return Err(CudaRtError::CudaError(status));
        }
        Ok(())
    }

    /// Raw `cudaMemset` against this runtime.
    ///
    /// On the default stream (0) this is **asynchronous with respect to the host**: the fill is
    /// enqueued, not necessarily complete when the call returns. Callers MUST synchronize before
    /// observing the zeroed contents from the host or launching dependent work on another stream.
    ///
    /// # Safety
    /// `ptr` must be a live `cudaMalloc`'d allocation of at least `bytes`, and no other in-flight
    /// work may touch it until the enqueue completes (stream ordering).
    pub(crate) unsafe fn memset(
        &self,
        ptr: *mut c_void,
        value: i32,
        bytes: usize,
    ) -> Result<(), CudaRtError> {
        let status = unsafe { (self.cuda_memset)(ptr, value, bytes) };
        if status != 0 {
            return Err(CudaRtError::CudaError(status));
        }
        Ok(())
    }

    /// Allocate `bytes` on the current device via `cudaMalloc`.
    ///
    /// # Safety
    /// No preconditions beyond a valid runtime; `bytes` may be any size (callers reject zero).
    pub(crate) unsafe fn malloc(&self, bytes: usize) -> Result<*mut c_void, CudaRtError> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let status = unsafe { (self.cuda_malloc)(&mut ptr, bytes) };
        if status != 0 {
            return Err(CudaRtError::CudaError(status));
        }
        if ptr.is_null() {
            return Err(CudaRtError::NullPointer);
        }
        Ok(ptr)
    }

    /// Free a `cudaMalloc`'d pointer via `cudaFree`.
    ///
    /// # Safety
    /// `ptr` must have been produced by this runtime's [`CudaRuntime::malloc`] and must not have
    /// been freed yet; `cudaFree` takes ownership and invalidates it exactly once.
    pub(crate) unsafe fn free(&self, ptr: *mut c_void) -> Result<(), CudaRtError> {
        let status = unsafe { (self.cuda_free)(ptr) };
        if status != 0 {
            return Err(CudaRtError::CudaError(status));
        }
        Ok(())
    }
}

/// Process-wide cached CUDA runtime probe (`OnceLock` — never re-dlopens on repeated polls).
static GLOBAL_CUDA_RUNTIME: OnceLock<Option<Arc<CudaRuntime>>> = OnceLock::new();

/// Cached, process-wide CUDA runtime probe. `None` when no `libcudart` candidate resolves.
pub fn global_cuda_runtime() -> Option<Arc<CudaRuntime>> {
    GLOBAL_CUDA_RUNTIME
        .get_or_init(CudaRuntime::probe_default)
        .clone()
}

/// RAII device allocation owned by an [`Arc<CudaRuntime>`] (zero use-after-`dlclose` UB).
///
/// # Async caveat
/// [`Drop`] frees the allocation via `cudaFree` synchronously. Callers running **async** kernels
/// MUST call [`CudaRuntime::device_synchronize`] BEFORE the buffer goes out of scope — on normal,
/// error, and cancel paths alike — so the free cannot race in-flight device work.
pub struct DeviceBuf {
    rt: Arc<CudaRuntime>,
    ptr: *mut c_void,
    bytes: usize,
}

// SAFETY: the raw pointer is only dereferenced through `&mut self` (or moved with the struct), and
// the `Arc<CudaRuntime>` keeps the loaded library alive for as long as any `DeviceBuf` exists.
// Transferring ownership of the buffer to another thread transfers exclusive access to the device
// allocation exactly once, so `Send` is sound.
unsafe impl Send for DeviceBuf {}

impl DeviceBuf {
    /// Allocate `bytes` on the current device. Rejects `bytes == 0` with [`CudaRtError::ZeroSize`]
    /// BEFORE calling `cudaMalloc`.
    pub fn alloc(rt: Arc<CudaRuntime>, bytes: usize) -> Result<Self, CudaRtError> {
        if bytes == 0 {
            return Err(CudaRtError::ZeroSize);
        }
        // SAFETY: `rt` owns the loaded runtime; `bytes > 0` was validated above.
        let ptr = unsafe { rt.malloc(bytes)? };
        Ok(DeviceBuf { rt, ptr, bytes })
    }

    /// Re-wrap an existing `cudaMalloc`'d pointer as a [`DeviceBuf`] (takes ownership of `ptr`).
    ///
    /// # Safety
    /// `ptr` must be a live allocation of at least `bytes` produced by this runtime's
    /// [`CudaRuntime::malloc`] and not yet freed; dropping the returned buffer frees it exactly
    /// once. To build a temporary alias WITHOUT transferring ownership, wrap the result in
    /// [`std::mem::ManuallyDrop`].
    pub unsafe fn from_raw_parts(rt: Arc<CudaRuntime>, ptr: *mut c_void, bytes: usize) -> Self {
        DeviceBuf { rt, ptr, bytes }
    }

    /// Raw const pointer to the device allocation.
    pub fn as_ptr(&self) -> *const c_void {
        self.ptr as *const c_void
    }

    /// Raw mutable pointer to the device allocation.
    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr
    }

    /// Allocated byte length.
    pub fn byte_len(&self) -> usize {
        self.bytes
    }

    /// Zero-fill the allocation via `cudaMemset(ptr, 0, bytes)`.
    pub fn zero(&mut self) -> Result<(), CudaRtError> {
        // SAFETY: `self.ptr` is a live allocation of exactly `self.bytes` owned by this buffer.
        unsafe { self.rt.memset(self.ptr, 0, self.bytes) }
    }

    /// H2D copy from a host slice. Empty source short-circuits to `Ok(())`; oversized source is
    /// rejected with [`CudaRtError::LengthMismatch`].
    pub fn copy_from_host(&mut self, src: &[u8]) -> Result<(), CudaRtError> {
        if src.is_empty() {
            return Ok(());
        }
        if src.len() > self.bytes {
            return Err(CudaRtError::LengthMismatch {
                requested: src.len(),
                capacity: self.bytes,
            });
        }
        // SAFETY: `src` is a live host slice and `self.ptr` a live device allocation of at least
        // `src.len()` bytes; the synchronous H2D copy reads/writes exactly that prefix.
        unsafe {
            self.rt.memcpy(
                self.ptr,
                src.as_ptr() as *const c_void,
                src.len(),
                MEMCPY_HOST_TO_DEVICE,
            )
        }
    }

    /// D2H copy into a host slice. Empty destination short-circuits to `Ok(())`; oversized
    /// destination is rejected with [`CudaRtError::LengthMismatch`].
    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<(), CudaRtError> {
        if dst.is_empty() {
            return Ok(());
        }
        if dst.len() > self.bytes {
            return Err(CudaRtError::LengthMismatch {
                requested: dst.len(),
                capacity: self.bytes,
            });
        }
        // SAFETY: `dst` is a live host slice and `self.ptr` a live device allocation of at least
        // `dst.len()` bytes; the synchronous D2H copy reads/writes exactly that prefix.
        unsafe {
            self.rt.memcpy(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr,
                dst.len(),
                MEMCPY_DEVICE_TO_HOST,
            )
        }
    }

    /// D2D copy of `len` bytes from `src` into this buffer. Rejects oversized lengths, rejects
    /// same-allocation overlap ([`CudaRtError::SelfOverlap`]), and short-circuits `len == 0`.
    pub fn copy_from_device(&mut self, src: &DeviceBuf, len: usize) -> Result<(), CudaRtError> {
        if len > self.bytes || len > src.bytes {
            return Err(CudaRtError::LengthMismatch {
                requested: len,
                capacity: self.bytes.min(src.bytes),
            });
        }
        if std::ptr::eq(self.ptr, src.ptr) {
            return Err(CudaRtError::SelfOverlap);
        }
        if len == 0 {
            return Ok(());
        }
        // SAFETY: both pointers are live device allocations of at least `len` bytes and are
        // distinct (overlap check above); CUDA permits non-overlapping D2D memcpy.
        unsafe {
            self.rt
                .memcpy(self.ptr, src.ptr, len, MEMCPY_DEVICE_TO_DEVICE)
        }
    }

    /// Borrow the owning runtime (for `device_synchronize` prior to drop on async paths).
    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.rt
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        // Free the allocation cleanly. Callers running async kernels MUST have called
        // `rt.device_synchronize()` BEFORE this drop on normal/error/cancel paths; otherwise the
        // free may race in-flight device work (documented caveat, not UB in the Rust sense).
        // SAFETY: `self.ptr` was produced by `self.rt`'s `malloc` and has not been freed yet.
        let _ = unsafe { self.rt.free(self.ptr) };
    }
}
