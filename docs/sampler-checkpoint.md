# Resume synchronous pt_expt sampling

Set `training.checkpoint_sampler` to true for both the original run and its restart. The default is false. The opt-in records the training and validation set counters, positions, permutations, and shared MT19937 generator in optimizer checkpoints. A single-set reader reshuffles its previous permutation. A multi-set reader loads the next set before shuffling. Model-only snapshots retain their existing format.

Use the same data contents, ordering, system probabilities, resolved batch sizes, seed, display frequency and validation schedule. Explicit restoration rejects a missing sampler, stale data signature, unsupported version, changed validation policy, malformed permutation or corrupt digest. To load older checkpoints with the usual sampler initialization, leave the option off. The digest checks accidental changes. It does not authenticate checkpoints.

This feature targets one local synchronous task with fixed-type NPY sets and unit frame multiplicity. Distributed training, mixed systems, modifiers, pair-distance filtering and asynchronous consumption are outside the contract. The sampler owns the native NumPy reader generator. Separate device generators and stochastic model code are outside its scope. Enabling the option reads all sets to fingerprint the data at startup. The state size grows with the active permutations.

## Full validation on restart

The first full validation can shuffle the merged test frames using the same generator as training. Later validations reuse the cached order. Restoring only the batch cursors and random state would repeat that first shuffle after restart.

Version 2 records the effective full validation schedules and each validation reader's shuffle policy and cache state. A missing order (JSON `null`) preserves lazy first use, an empty list denotes a cached fixed order and an index list denotes a cached shuffle. Restoration reconstructs the cache from the unchanged source sets without consuming a draw. The checkpoint contains indices only. Restarting can reread the complete validation set and requires memory for the reconstructed cache.

Keep the original validation settings for version 1 checkpoints. They lack validation metadata. Exact restart accepts them when full validation is disabled, before the first scheduled full validation or with fixed validation order. After a scheduled shuffled validation, use an earlier checkpoint or opt out of exact sampler recovery. Changing the shuffle policy to bypass this check cannot recover the old order.

## Reproduce from an isolated checkout

Use the DeePMD-kit development environment and a clean checkout of revision 9314b9f85. Set DPKIT to its absolute path. From the root of this review branch run

```sh
git -C "$DPKIT" apply --check --whitespace=error "$PWD/patches/sampler.patch"
git -C "$DPKIT" apply "$PWD/patches/sampler.patch"
cp -R overlay/deepmd/. "$DPKIT/deepmd/"
DEVICE=cpu PYTHONPATH="$DPKIT" python3 -B -m unittest discover -s tests -v
```

The tests cover the opt-in schema, native checkpoint writer, training and validation draw order, single- and multi-set rollover, stale state and unsupported modes. The full validation regressions compare steps 21 through 40 against continuous sampling after saving at step 20. They cover shuffled and fixed orders, lazy and preloaded caches, older checkpoints and malformed state.

## Earlier batch-only reference experiment

On one S5000, a synchronous FP32 DPA4C Nano run used one frame per batch, seed 42, and interleaved validation after step one and every 64 steps. A reader-only control saved after 512 training and 9 validation draws. The next 1,024 training and 16 validation draws were compared with an uninterrupted reader. The following counts measure displaced samples.

| Restored state | Training | Validation |
|---|---:|---:|
| Neither | 1,024 | 15 |
| Generator only | 1,023 | 16 |
| Reader cursors and permutations only | 1,022 | 16 |
| Both | 0 | 0 |

A separate native restart control loaded the same compatible checkpoint, then compared four continuous Adam updates with two updates, restart and two updates. All three loads exactly restored 40 model tensors, 17 optimizer state groups and the learning rate. Both paths used the same four frames and ended with identical sampler state. The maximum absolute differences at the endpoint were 1.19e-7 in floating model state, 5.01e-4 in first moments, and 7.81e-3 in second moments. Corresponding relative L2 differences were 5.51e-9, 4.21e-6 and 1.17e-7. Independent native runs already differed after one update, before the split. This test establishes sample continuity only.

The measured sampler payload was 11,051 bytes. In-memory encode and restore averaged 0.72 and 10.03 ms, excluding the initial fingerprint scan and file I/O. No training speedup or long-run convergence claim is made.
