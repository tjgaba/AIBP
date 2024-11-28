//! Heap profiles from jemalloc's sampling profiler, rendered as gzipped
//! pprof with function names resolved in-process.
//!
//! Sampling is compiled into the shipped Linux build and switched on by the
//! binary's embedded allocator configuration, so a profile can be taken
//! from a gateway that is already misbehaving — no restart, no rebuild.
//! Two things take one: `GET /debug/pprof/heap` on the debug listener, and
//! [`spawn_auto_dump`], which writes one to disk as resident memory nears
//! the limit, so the evidence outlives the OOM kill that usually follows.
//!
//! Names are resolved from the binary's symbol table, which the release
//! build keeps; it carries no DWARF, so frames have function names but no
//! file or line.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

use aibp_core::AutoDumpConfig;

use crate::metrics::Metrics;

#[derive(Debug, thiserror::Error)]
pub enum DumpError {
    #[error("heap profiling is not available in this build")]
    Unsupported,
    #[error("heap profiling is not active (opt.prof or prof.active is false)")]
    NotEnabled,
    #[error("a heap profile is already being taken")]
    Busy,
    #[error("taking the heap profile failed: {0}")]
    Failed(String),
}

/// One dump at a time. A dump walks every live sample and symbolizes it,
/// which is seconds of CPU on a large heap; two at once only double that.
static DUMP_LOCK: Mutex<()> = Mutex::new(());

/// Whether this process is sampling heap allocations, so a profile would
/// show something.
pub fn profiling_enabled() -> bool {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        // `opt.prof` says the sampler is compiled in and started;
        // `prof.active` says it is sampling now — `prof_active:false` in
        // `_RJEM_MALLOC_CONF` leaves the first on and turns the second off,
        // and a profile taken then is empty.
        // SAFETY: both are boolean mallctls, read only.
        unsafe {
            tikv_jemalloc_ctl::raw::read::<bool>(b"opt.prof\0").unwrap_or(false)
                && tikv_jemalloc_ctl::raw::read::<bool>(b"prof.active\0").unwrap_or(false)
        }
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    {
        false
    }
}

/// Take a heap profile now, returning the gzipped pprof bytes.
///
/// Blocking and CPU-heavy: call it off the async runtime. With `wait`
/// false a dump already in progress is reported as [`DumpError::Busy`];
/// with `wait` true this queues behind it. jemalloc can only dump to a
/// file, so the raw profile passes through `scratch_dir` and is removed
/// before this returns.
pub fn dump_pprof(scratch_dir: &Path, wait: bool) -> Result<Vec<u8>, DumpError> {
    let _guard = if wait {
        DUMP_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    } else {
        match DUMP_LOCK.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return Err(DumpError::Busy),
        }
    };
    dump_locked(scratch_dir)
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn dump_locked(scratch_dir: &Path) -> Result<Vec<u8>, DumpError> {
    if !profiling_enabled() {
        return Err(DumpError::NotEnabled);
    }
    let path = scratch_dir.join(format!(
        ".aibp-heap-{}.tmp",
        // Unique across replicas: `dir` may be a volume several pods
        // share, and each of them is pid 1.
        uuid::Uuid::new_v4().simple()
    ));
    let c_path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes())
        .map_err(|e| DumpError::Failed(e.to_string()))?;
    // SAFETY: `prof.dump` takes a NUL-terminated path that outlives the call.
    unsafe { tikv_jemalloc_ctl::raw::write(b"prof.dump\0", c_path.as_ptr()) }.map_err(|e| {
        // A failed dump can still leave a partial file in what may be the
        // persistent dump volume.
        let _ = std::fs::remove_file(&path);
        DumpError::Failed(format!("prof.dump to {}: {e}", path.display()))
    })?;
    let file = std::fs::File::open(&path);
    let _ = std::fs::remove_file(&path);
    let file = file.map_err(|e| DumpError::Failed(e.to_string()))?;
    let profile =
        pprof_util::parse_jeheap(std::io::BufReader::new(file), mappings::MAPPINGS.as_deref())
            .map_err(|e| DumpError::Failed(e.to_string()))?;
    let pprof = profile.to_pprof(("inuse_space", "bytes"), ("space", "bytes"), None);
    // Symbolizing parses the binary's symbol table and keeps it cached for
    // the life of the process. A dump is rare and often taken near the
    // memory limit, so give that memory back rather than hold it forever.
    backtrace::clear_symbol_cache();
    Ok(pprof)
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn dump_locked(_scratch_dir: &Path) -> Result<Vec<u8>, DumpError> {
    Err(DumpError::Unsupported)
}

