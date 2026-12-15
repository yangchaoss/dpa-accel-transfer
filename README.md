# T09 · Batch transfer after sampling

Apply T01 to source 9314b9f85, then this patch and overlay. Install the matching T02 device provider. Set training.acceleration.preload_gpu to auto or required. With the option off, Trainer.get_data continues down its existing path. All sampling, frame rejection, splitting and optional-input filtering stay upstream. Only successfully selected pairs reach the cache. A new trainer has no queued results. Validation and save_checkpoint clear the cache and queued work.

The cache uses a content key and clones data on every return. Hits never share a coordinate leaf or a writable label. Memory reservations include both cache entries and pending H2D slots. Refusal, unsupported metadata and oversized inputs stay on ordinary conversion. The bounded submit/take interface accepts two preselected pairs only. The trainer never draws a second stochastic batch in advance.

## Results

Run `DP_DEVICE_PROVIDER=musa DP_INTERFACE_PREC=low python3 tests/transfer_abba.py` on the patched tree. FP32 on one S5000, four recurring synthetic batches of 16 × 64 atoms, two ABBA rounds, 8 warm calls then 80 measured per arm. Results are synchronized median arm latencies, including a coordinate reduction. The two controls differ and must be compared row by row.

| Isolated measurement | Control | Candidate | Ratio |
|---|---:|---:|---:|
| Trainer.get_data with deterministic sampler vs resident cache | 0.398 ms | 0.318 ms | 1.25× |
| Already selected synchronous pairs vs pinned, two-slot asynchronous copies | 0.489 ms | 1.134 ms | 0.43× |

The first result depends on repeated content. The second includes pinning and event completion on consumption. This implementation keeps double buffering opt-in at the transfer API only. No evidence of a whole-training gain or stochastic restart equivalence. Tests verify selection order, independent leaves and gradients, mutating label and host inputs, FIFO order, the third-slot refusal, eviction, pressure, and zero outstanding bytes after clearing.
