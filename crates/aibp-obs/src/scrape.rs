use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use tokio::sync::{mpsc, Semaphore};

/// Rendered pieces in flight between the renderer and the response.
///
/// Two, so the renderer can be formatting the next piece while the
/// socket drains the previous one. One made them strictly alternate,
/// which costs the whole render the socket's latency once per piece. A
/// scrape's peak memory is still this many pieces plus the one being
/// filled, whatever the exposition's size.
const PIECES_IN_FLIGHT: usize = 2;

/// How long one piece may wait for the response to take it.
///
/// A reader can stop reading without closing — a zero window, a wedged
/// sidecar, a half-open socket — and nothing below this notices: the
/// listener's only timeout covers the gap BETWEEN requests, not a
/// response being written. Without a bound the render parks forever
/// holding the gate below, and every later scrape is answered with a
/// `200` whose body never arrives. A reader this slow has lost its own
/// scrape either way; what must not be lost is everyone else's.
#[cfg(not(test))]
const PIECE_TIMEOUT: Duration = Duration::from_secs(30);
/// Shortened so a case can drive a reader that stops without waiting one
/// out; what the case pins is the abandonment, not the number. Still long
/// enough that a reader a loaded runner merely descheduled is not taken
/// for one that stopped.
#[cfg(test)]
const PIECE_TIMEOUT: Duration = Duration::from_secs(1);

pub(crate) struct Scrape {
    /// One render at a time. Walking and formatting every series is the
    /// most expensive thing this process does off the request path, and
    /// two scrapers whose requests overlap must not both pay for it at
    /// once. Each still gets its own current exposition rather than a
    /// copy of the other's, which a streamed body has no way to share.
    gate: Arc<Semaphore>,
}

impl Default for Scrape {
    fn default() -> Self {
        Self {
            gate: Arc::new(Semaphore::new(1)),
        }
    }
}

impl Scrape {
    /// Start a render and hand back the pieces of the response body.
    ///
    /// `render` is called with a sink it must feed in order; the sink
    /// returns `false` once nothing is reading any more. It runs on a
    /// blocking thread at background priority — the exposition is
    /// hundreds of megabytes of text at this cardinality on a core a
    /// request worker also wants, and it is a scrape: late is fine.
    ///
    /// The render is paced by the response, so a reader that stops
    /// costs a stalled render rather than a growing buffer, and a
    /// dropped response ends it.
    pub(crate) fn stream(
        &self,
        render: impl FnOnce(&mut dyn FnMut(String) -> bool) + Send + 'static,
    ) -> mpsc::Receiver<Result<Bytes, std::io::Error>> {
        // One slot beyond the pieces in flight, held in reserve below so
        // a render that dies can always say so.
        let (sender, receiver) = mpsc::channel(PIECES_IN_FLIGHT + 1);
        let gate = Arc::clone(&self.gate);
        // Taken here, where there is a runtime to take it from: the
        // render runs on a thread of its own and needs it to wait for
        // the response without polling for capacity.
        let runtime = tokio::runtime::Handle::current();
        // The producer outlives the handler that started it, so a
        // cancelled client releases the gate through the sink below
        // rather than by abandoning a permit.
        tokio::spawn(async move {
            // Nothing closes the semaphore; the error arm is unreachable.
            let Ok(_permit) = gate.acquire_owned().await else {
                return;
            };
            // Taken before the render can fill the channel. Saying the
            // exposition is incomplete must not itself have to wait for
            // a reader — that is the wait this task holds the gate
            // through, and a reader can stop without closing.
            let Ok(terminal) = sender.clone().reserve_owned().await else {
                return;
            };
            let failed = {
                let sender = sender.clone();
                tokio::task::spawn_blocking(move || {
                    aibp_core::run_demoted("metrics-render", || {
                        render(&mut |piece| hand_over(&runtime, &sender, Bytes::from(piece)))
                    })
                })
                .await
            };
            match failed {
                Ok(()) => drop(terminal),
                Err(error) => {
                    tracing::error!(%error, "metrics render task failed");
                    // The headers left long ago, so the only way left to
                    // say the exposition is incomplete is to end the body
                    // abnormally. Ending it cleanly would hand the
                    // scraper a truncated exposition as a successful
                    // scrape, and every series past the failure would
                    // read as gone rather than unknown.
                    terminal.send(Err(std::io::Error::other("metrics render failed")));
                }
            }
        });
        receiver
    }
}

/// Give one piece to the response, waiting for it to take an earlier
/// one. `false` means stop rendering: the response is gone, or it has
/// stopped taking pieces for longer than any live scrape would.
///
/// The wait is a real wait, not a poll. Looking again on a timer costs
/// every full channel the whole interval even when the response drained
/// it immediately, and at this exposition's size that is thousands of
/// intervals — measured at 13.6x the time per byte against a reader
/// that was never actually behind.
fn hand_over(
    runtime: &tokio::runtime::Handle,
    sender: &mpsc::Sender<Result<Bytes, std::io::Error>>,
    piece: Bytes,
) -> bool {
    // The timeout is built INSIDE the block, where the runtime context
    // exists: a timer registers when it is created, not when it is
    // awaited.
    match runtime
        .block_on(async { tokio::time::timeout(PIECE_TIMEOUT, sender.send(Ok(piece))).await })
