# Metrics recorder benchmark

Linux component benchmark comparing the service recorder with the previous
exporter's storage and rendering path. It uses synthetic labels, two summaries
and six counters per identity. It builds only the recorder dependencies; it does
not measure HTTP, the label-selection adapter, CP synchronization or proxy traffic.

```sh
