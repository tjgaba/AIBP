use aibp_core::SnapshotHandle;
use std::sync::{mpsc, Arc};
use std::thread::{self, ThreadId};
use std::time::Duration;

#[derive(Clone)]
struct Observed {
    revision: usize,
    dropped: mpsc::Sender<(usize, ThreadId)>,
}

impl Drop for Observed {
    fn drop(&mut self) {
        let _ = self.dropped.send((self.revision, thread::current().id()));
    }
}

fn reclaim_after_last_reader(use_rcu: bool) {
    let (dropped, events) = mpsc::channel();
    let handle = SnapshotHandle::new(Observed {
        revision: 0,
        dropped,
    });
    let old = handle.load();
    let weak = Arc::downgrade(&old);
    if use_rcu {
        handle.rcu(|current| Observed {
            revision: current.revision + 1,
            dropped: current.dropped.clone(),
        });
    } else {
        handle.store(Observed {
            revision: 1,
            dropped: old.dropped.clone(),
        });
    }
    assert_eq!(handle.version(), 1);
    assert_eq!(handle.load().revision, 1);
    assert_eq!(old.revision, 0);
    assert_eq!(events.try_recv(), Err(mpsc::TryRecvError::Empty));
    drop(old);

    let (revision, destructor_thread) = events.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(revision, 0);
    assert_ne!(destructor_thread, thread::current().id());
    assert!(weak.upgrade().is_none());
    assert_eq!(events.try_recv(), Err(mpsc::TryRecvError::Empty));
}

#[test]
fn store_reclaims_after_last_reader_without_another_write() {
    reclaim_after_last_reader(false);
}

#[test]
fn rcu_reclaims_after_last_reader_without_another_write() {
    reclaim_after_last_reader(true);
}

#[test]
