import { createServer } from "node:net";

// Port allocation for everything the harness binds (spawned `aibp`
// listeners and mock upstreams).
//
// The old implementation asked the OS for an ephemeral port (bind :0,
// read, close) and handed it to the caller to re-bind. That is a
// check-then-use race: with vitest running two forks, a port picked in
// fork A could be re-issued by the kernel to fork B (or grabbed by a
// mock server) before `aibp` — whose bind happens a spawn later —
// got to it. Observed as startup flakes where `aibp` exits 1 with
// AddrInUse while the readiness probe sees a *different* instance
// answer 404 on the stolen port, then ECONNREFUSED.
//
// Instead, carve a disjoint port range per vitest fork
// (`VITEST_POOL_ID`; pid fallback outside vitest) and hand out ports
// from a monotonic cursor within that range, verifying each is
// actually bindable. No two in-run processes can be issued the same
// port, and within a process a port is never re-issued while a
// previous owner may still be starting up. The only remaining
// collision source is an unrelated external process, which the
// bind-probe skips when static and `spawnApp`'s AddrInUse retry
// absorbs when racing. The range sits below Linux's default ephemeral
// range (32768+) so the kernel never assigns from it.

const RANGE_BASE = 21000;
const RANGE_SIZE = 800;
// Exported so vitest.config.ts can cap fork concurrency at it: a fork
// beyond this shares a port range with an earlier one.
export const RANGE_SLOTS = 14; // 21000..32199, below the ephemeral range

