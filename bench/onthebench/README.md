# onthebench-style rig harness

Reproduces the public onthebench AI-gateway benchmark methodology on our own
`m7g.4xlarge` (Graviton3, 16 cores, single NUMA node), so performance work can
be measured on the same rig shape the public board uses — and so any published
figure can be checked against a box we control.

## One command

```sh
bench/onthebench/bench.sh ubuntu@<rig-ip> /path/to/results
BENCH_RIG=ubuntu@<rig-ip> bench/onthebench/bench.sh   # results under ./bench-results/
```

The rig address is deliberately never committed: this is a public repository,
and a committed default would publish a live passwordless-sudo box.

The tree you run it from is the tree that gets measured. The script rsyncs the
source to the rig, provisions it (idempotently), builds a native release
binary, runs every load point, and rsyncs the results back. The rig is
disposable; a rebuilt box only needs passwordless ssh + sudo and this harness.

## Methodology

Replicates the published onthebench setup (https://onthebench.ai/gateways/performance):

- **Core split** — three disjoint pinned groups via `taskset`: gateway `0-3`
  (4 cores), load generator `4-9` (6), mock upstream `10-15` (6). Neither
  instrument can starve the gateway or bottleneck it.
- **Instruments** — the prebuilt `otb` load generator and `mock` upstream
  from the public benchmark rig release
  (https://github.com/GetBusbar/benchmarking). That release is rolling, so
  `rig-setup.sh` fetches each by release asset id — a replaced asset gets a
  new id instead of new bytes under the old one — and verifies its sha256, so
  a re-provisioned rig either runs the byte-identical instrument or fails
  loudly. The pinned build is upstream commit
  `2d209e76ba336c3478d3754e2bcd245b663459a3` (2026-09-21); the
  api7/aibp#891 / #902 tables used the earlier `f3adbb13` build
  (`engine-v1`), so compare across the two pins with care.
- **Default shipped config** — a setting may appear only if the process cannot
  run the benchmark without it. The full claim set (in `run-baseline.sh`):
