use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, OnceLock};
use std::time::Duration;

trait Retired: Send {
    fn reclaim(&mut self) -> bool;
}

impl<S: Send + Sync> Retired for Option<Arc<S>> {
    fn reclaim(&mut self) -> bool {
        // Unlike a strong-count check, try_unwrap also handles a racing Weak
        // upgrade without letting its reader become the final destructor.
        match Arc::try_unwrap(self.take().expect("pending snapshot")) {
            Ok(snapshot) => {
                drop(snapshot);
                true
            }
            Err(snapshot) => {
                *self = Some(snapshot);
                false
            }
        }
    }
}

type Snapshot = Box<dyn Retired>;

/// Retired snapshots the reclaimer is still waiting on a reader to let go
/// of. Each one holds a whole configuration's worth of memory.
static PENDING: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn pending() -> usize {
    PENDING.load(Ordering::Relaxed)
}

fn run(receiver: mpsc::Receiver<Snapshot>) {
    // Freeing a retired snapshot walks every table in it, and the 10 ms
    // poll below runs for as long as any reader still holds one — both
    // proportional to the configuration, neither urgent.
