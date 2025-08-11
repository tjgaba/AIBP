use aibp_core::resource::{Resource, ResourceEntry};
use aibp_core::snapshot::ResourceTable;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct CountingAllocator;
thread_local! {
    static ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|count| {
            if let Some(n) = count.get() {
                count.set(Some(n + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn allocations<T>(f: impl FnOnce() -> T) -> (T, usize) {
    ALLOCATIONS.with(|count| count.set(Some(0)));
    let result = f();
    let count = ALLOCATIONS.with(|count| count.replace(None).unwrap());
    (result, count)
}

#[derive(Debug)]
struct Item(String);
impl Resource for Item {
    fn id(&self) -> &str {
        ""
    }
    fn name(&self) -> &str {
        &self.0
    }
    fn kind() -> &'static str {
        "items"
    }
}

#[test]
fn copied_indices_share_storage_but_keep_mutations_isolated() {
    let source = ResourceTable::new();
