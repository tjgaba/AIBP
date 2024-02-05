//! Heap the compiled resource-schema validators keep for the process
//! lifetime.
//!
//! [`SCHEMAS`] and [`LENIENT_SCHEMAS`] are statics built on the first
//! resource load and never dropped, so whatever they hold is a fixed cost
//! of every gateway. A validator library that inlines a fresh copy of each
//! `$ref` target held over 100 MiB here; this pins the live size.
//!
//! The counter sees every allocation in the process, so this file holds
//! exactly one test: a second one would run in parallel and skew it.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};

use aibp_core::models::schema::{LENIENT_SCHEMAS, SCHEMAS};

struct CountingAllocator;

static LIVE: AtomicIsize = AtomicIsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size() as isize, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size() as isize, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        LIVE.fetch_add(
            new_size as isize - layout.size() as isize,
            Ordering::Relaxed,
        );
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
