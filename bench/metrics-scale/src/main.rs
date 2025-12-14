use metrics::{Key, Label, Recorder};
#[cfg(not(feature = "optimized"))]
use metrics_exporter_prometheus::PrometheusBuilder;
use std::time::Instant;

#[cfg(feature = "optimized")]
#[path = "../../../crates/aibp-obs/src/prometheus.rs"]
mod optimized;

fn cpu() -> f64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    assert_eq!(
        unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut t) },
        0
    );
    t.tv_sec as f64 + t.tv_nsec as f64 * 1e-9
}

fn measured<T>(phase: &str, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let c = cpu();
    let result = f();
    println!(
        "{}",
        serde_json::json!({"phase":phase,"wall_s":start.elapsed().as_secs_f64(),"cpu_s":cpu()-c})
    );
    result
}

fn main() {
    let (clock, time) = quanta::Clock::mock();
    time.increment(std::time::Duration::from_secs(3600));
    quanta::with_clock(&clock, run);
}

fn run() {
    let args = std::env::args().collect::<Vec<_>>();
    let n = match args
        .get(1)
        .map_or(Ok(53_260), |value| value.parse::<usize>())
    {
        Ok(n) if n > 0 => n,
        _ => {
            eprintln!("identity count must be a positive integer");
            std::process::exit(2);
        }
    };
    let reduced = match args.get(2).map_or("full", String::as_str) {
        "full" => false,
