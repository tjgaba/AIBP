//! The production logging path against a consumer that stops reading.
//!
//! This is the defect in its original shape: a child process installs the
//! real subscriber, its stderr is a pipe, and the parent does not read
//! that pipe. The pipe fills, the sink blocks, and the child keeps
//! logging. What must come out the other side is the log the queue could
//! hold plus one line saying how much was lost — and the child must reach
//! its own exit rather than sit in `write`.
//!
//! A separate binary, and a separate process, because `init_tracing`
//! installs a process-global subscriber exactly once.

use std::io::{BufRead as _, Read as _, Write as _};
use std::time::{Duration, Instant};

const CHILD_ENV: &str = "AIBP_LOG_BACKPRESSURE_CHILD";
/// Far more than the queue holds, so the drop path is certainly taken.
const EVENTS: usize = 200_000;
/// Marker the child writes to stdout once every event has been emitted.
const EMITTED: &str = "child-emitted-after-ms=";

#[test]
fn a_log_consumer_that_stops_reading_costs_lines_not_progress() {
    if std::env::var_os(CHILD_ENV).is_some() {
        return child();
    }

    let mut child = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .env(CHILD_ENV, "1")
        // The child is this same binary, so point libtest at this test.
        .args(["--exact", "a_log_consumer_that_stops_reading_costs_lines_not_progress"])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
