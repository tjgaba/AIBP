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

