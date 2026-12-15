# T09 · Batch transfer after sampling

Apply the T01 policy patch and overlay to DeePMD-kit 9314b9f85, then apply
`patches/transfer.patch` and copy `overlay/` onto the same tree. Install the
matching T02 device provider. The trainer samples, rejects unsuitable frames,
splits inputs and labels, and filters optional inputs before staging. It
never draws a second stochastic batch in advance.

## Admission and ownership

| training.acceleration.preload_gpu | Behavior |
| --- | --- |
| `off` or absent | Retain the original conversion path. No transfer service is resolved. |
| `auto` | Warn once per rank and reason on unsupported metadata, pressure, missing capability or full queue. Synchronous get uses ordinary conversion. A refused submit returns false and leaves the pair with the caller. |
| `required` | Reject those conditions explicitly before any replacement conversion or copy. |

Cache hits and preselected asynchronous pairs share the T02 device budget.
The cache hashes content, clones outputs and returns fresh coordinate leaves.
Two queued copies may be outstanding. A third request cannot discard or
reorder accepted work. Device faults propagate independently of policy.

The trainer releases entries during validation and checkpointing and when
`Trainer.run` exits, including precompilation or loop errors. The data systems
are still closed if transfer cleanup fails. A weak finalizer handles abandoned
owners. Draining retains pinned inputs and device tensors through completion
and attempts to retire every ticket if one event raises. The process-local
manager belongs to T02. Clearing T09 does not change the manager's configured
budget or release another component's tickets.

## S5000 verification

Run the following in separate fresh Python processes against the patched
tree. The first probe executes the actual `Trainer.run` cleanup path using a
controlled parent loop, injects transfer faults and uses real device storage,
events and streams. The second probe times four recurring synthetic batches
of 16 × 64 atoms. Each measurement uses two ABBA blocks and synchronized
median arm times with 8 warmups and 80 timed calls per arm, including a
coordinate reduction.

```sh
export DP_DEVICE_PROVIDER=musa DP_INTERFACE_PREC=low
python3 tests/transfer_lifecycle.py
python3 tests/transfer_abba.py
```

[Original card E results](results/transfer.txt) are retained from commit
`31af9dc`. [Revised card C results](results/transfer-c.json) include the
stricter admission and owner cleanup. Compare control and candidate within
each row. Cross-card timing changes cannot isolate the effect of the fix.

| Revision and isolated workload | Control | Candidate | Control / candidate |
| --- | ---: | ---: | ---: |
| E, original, deterministic Trainer.get_data vs resident cache | 0.398 ms | 0.318 ms | 1.25× |
| E, original, synchronous vs two-slot pinned copies | 0.489 ms | 1.134 ms | 0.43× |
| C, revised, deterministic Trainer.get_data vs resident cache | 0.396 ms | 0.309 ms | 1.28× |
| C, revised, synchronous vs two-slot pinned copies | 0.426 ms | 1.041 ms | 0.41× |

All seven revised lifecycle tests passed on C. The isolated ABBA probe
ended with zero live reservations and zero allocated scratch slots.
Resident caching benefits the repeated-content probe. The two-slot path
was slower and remains an explicit API for already selected pairs.

## Native training control

The independent control repository's `tests/trainer.py transfer` uses the T04
`verify_restart.py` fixture. With its normal02 stack, replace the T09 patch
and overlay with this revision. The C run reused the same 16-batch input
digest as the original E run. Each A/B/B/A arm ran 16 eager AdamW steps on
periodic synthetic H/O data, with 8 frames × 128 atoms per step. The timing
excludes the first four steps per arm. Native and enabled training rates
are derived from the mean synchronized step times over the two arms each.

| Version | Native atoms/s | Enabled atoms/s | Ratio | Enabled cache hits |
| --- | ---: | ---: | ---: | ---: |
| E, original | 14,910 | 15,225 | 1.021× | 0 |
| C, revised | 12,554 | 12,894 | 1.027× | 0 |

The C run passed per-step loss, model and optimizer comparisons against
the first native arm at rtol=3e-4 and atol=3e-5. The mean step time ranged
from 62.2 to 98.3 ms across arms. Neither run reused a cached training
batch. Timing variation and zero hits prevent attributing a training
speedup to the cache.
