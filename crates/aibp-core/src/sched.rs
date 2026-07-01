//! Scheduling priority for the gateway's own background computation.
//!
//! A gateway process is one request worker per core plus a handful of
//! threads doing work that is proportional to the whole configuration
//! rather than to the change or the request in front of it: building a
//! snapshot out of a watch batch, hashing it, rendering the Prometheus
//! exposition, freeing a retired snapshot. At the deployment shape this
//! matters in — one worker, one core — that work and the request worker
//! are runnable at the same time on the same CPU and the kernel splits the
//! core between them, so a burst of configuration writes is paid for in
//! request latency.
//!
//! None of it is latency-sensitive — an apply that lands a little later
//! is invisible, while the core it took from a request worker is not —
//! so it runs at the lowest priority the scheduler offers and yields the
//! core whenever a request worker is runnable. The cost is real and not
//! small: CFS weights nice 19 at 15 against nice 0's 1024, so on a
//! saturated core this work gets what is left rather than a share. That
//! is the intended trade, and it is why the list below is only work
//! nothing waits on.
//!
//! What must NOT be demoted: the request workers themselves, and the
//! listener serving `/livez` and `/readyz` — a liveness probe that loses
//! the core to a config apply is exactly the failure this is meant to
//! prevent. The log writer thread is also left alone; it is I/O, not
//! computation, and anything queued behind it holds memory.

/// Drop the **calling thread** to the lowest scheduling priority.
///
/// Best-effort: lowering a thread's priority needs no capability, so this
/// only fails in sandboxes that block the syscall outright, and there is
/// nothing to do about it but keep running at the default priority.
///
/// Linux applies `setpriority(PRIO_PROCESS, tid, ..)` per thread, not per
/// process — a thread id is what the kernel calls a process here. That is
/// the whole reason this is per-thread at all, and it is why the value is
/// never restored: raising a priority back DOES need `CAP_SYS_NICE` or
/// `RLIMIT_NICE` headroom, which a container image does not have. Every
/// caller therefore demotes a thread it owns for the duration of that
/// thread's life ([`run_demoted`] gives one out per unit of work).
pub fn demote_current_thread() {
    #[cfg(target_os = "linux")]
    {
        // PRIO_PROCESS with a thread id is per-thread on Linux.
        let _ = rustix::process::setpriority_process(
            Some(
                rustix::process::Pid::from_raw(rustix::thread::gettid().as_raw_nonzero().get())
                    .expect("gettid returns a live thread id"),
            ),
