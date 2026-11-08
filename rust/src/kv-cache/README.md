# Rust (PyO3) KV cache block pool: prototype and findings

Experimental. Off by default; `VLLM_USE_RUST_KV_CACHE=1` turns it on.

## Base version

The prototype is based on tag `v0.33.0`, the version we deploy, not on the local `main`:
`v0.33.0` descends from it and is 257 commits newer. These include Mamba "align" prefix-caching
fixes in the files the prototype touches (#62841, #54163, #61589). Porting it to a newer `main`
only touches the few `kv_cache_rs` call sites.

## Is a rewrite worth it?

`benchmarks/benchmark_kv_cache_manager.py` drives the real `Scheduler` with a fake model runner
on a layout like `Qwen3.8-Flash-Next-FP8` at TP 2:

- 1 full-attention group and 3 Mamba groups (`mamba_cache_mode="align"`), block size 544.
- 13.6k blocks, about the 1.85M-token KV cache of `vllm-qwen`.
- 8192 batched tokens.
- LibreChat-like traffic: 25k-token prompts (2k shared), 3 turns that re-send the history plus
  500 tokens, 650 output tokens. The hit rate is 69%.

CPU time per engine step, Python, on an i7-13700H:

| Concurrency | schedule + update | of which KVCacheManager | GPU step (our engine runs) | CPU share |
| ----------: | ----------------: | ----------------------: | -------------------------: | --------: |
| 1 | 40 us | 18 us | ~13 ms decode (76 tok/s) | 0.3% |
| 4 | 97 us | 58 us | ~15 ms decode | 0.6% |
| 32 | 537 us | 378 us | - | - |
| 128 | 1.77 ms | 1.29 ms | ~70 ms decode (1811 tok/s at 128) | 2.5% |

An 8k-token prefill chunk takes ~600 ms on the GPUs (13.7k prompt tok/s). The CPU share of a
prefill step is ~0.3%. Hashing a 25k-token prompt (sha256) costs 0.5 ms, once per request.

`async_scheduling` is on by default in 0.33. It overlaps this CPU work with the forward pass, so
it only costs throughput when it exceeds the GPU step, which is far from the case here.

Where the KVCacheManager time goes (cProfile, concurrency 32): almost all of it is
`allocate_slots`, about 12 us per running request per step. That is per-request, per-group
bookkeeping in Python:

- `MambaManager.get_num_blocks_to_allocate`, `remove_skipped_blocks`, `cache_blocks` and
  `allocate_new_blocks`.
- The coordinator's generator expressions, once per each of the 4 groups.

A decode step needs a new block only once every 544 tokens. The `BlockPool` operations (free
queue, hash map, allocate and free) and the prefix-cache search do not show up in the top 45
functions.

Conclusion: for our deployment, moving the KV cache manager to Rust saves at most ~2.5% of a
step at 128 concurrent requests, and well under 1% at the 4 we run. Most of that is hidden by
async scheduling. A rewrite would have to move the coordinator and every manager (most of the
8.6k lines in `vllm/v1/core`, and the code that changes most often) to remove that cost.
Making the per-group decode path cheaper in Python would get a similar gain. Not worth it.

## What the prototype moves to Rust

The block-level hot paths the task named:

| Python | Rust |
| --- | --- |
| `KVCacheBlock` (dataclass) | `#[pyclass] KVCacheBlock`: same fields, constructor, `repr` and dataclass equality |
| `FreeKVCacheBlockQueue` | same class and API; the list is still threaded through the blocks' `prev_free_block`/`next_free_block` |
| `BlockHashToBlockMap` | same API; storage stays a Python dict (`_cache`) |
| `BlockPool.get_new_blocks`, `free_blocks`, `touch`, `get_cached_block` | one Rust call per operation (`get_new_blocks`, `free_blocks`, `touch`, `get_cached_block`) |
| `FullAttentionManager.find_longest_cache_hit` phase 1, `MambaManager.find_longest_cache_hit` coarse path | `find_longest_prefix_hit`, `find_last_aligned_hit` |

## Prototype results

Block operations, `benchmark_block_pool.py --backend both`, 1000 iterations (us per call):

| Blocks | get_new_blocks Py / Rust | free_blocks | touch | full-attn hit search | Mamba hit search |
| -----: | ---: | ---: | ---: | ---: | ---: |
| 10 | 1.7 / 0.56 | 1.2 / 0.57 | 1.0 / 0.56 | 4.8 / 1.7 | 2.9 / 2.1 |
| 100 | 13.1 / 3.5 | 7.1 / 3.4 | 8.4 / 4.1 | 33.7 / 6.9 | 18.0 / 6.0 |
| 1000 | 126 / 25.7 | 62 / 23 | 81 / 38 | 316 / 56 | 170 / 41 |

Per scheduler step, `benchmark_kv_cache_manager.py --backend both` (schedule + update, us):

| Concurrency | Python | Rust |
| ----------: | -----: | ---: |
| 1 | 39 | 45 |
| 4 | 96 | 110 |
| 32 | 539 | 532 |
| 128 | 1873 | 1756 |

The block operations are 2.5-5.6x faster from 100 blocks on. Per step, the prototype is 15% slower
at low concurrency and 6% faster at 128. Python code that reads block attributes (`ref_cnt`,
`block_hash`, `is_null`) goes through PyO3 getters, which are slower than dataclass slots. That
outweighs the faster loops, because loops over many blocks are rare per step. This confirms the
profile: the block-level paths are not where the time goes.

## Interface

Python keeps control; Rust replaces loops over blocks.

- `vllm/_rust_kv_cache.abi3.so` is imported only if `VLLM_USE_RUST_KV_CACHE=1`, when
  `vllm.v1.core.kv_cache_utils` is imported. Then the names `KVCacheBlock`,
  `FreeKVCacheBlockQueue` and `BlockHashToBlockMap` are rebound to the Rust classes, so every
  importer gets them.
- Blocks remain Python objects and the hash map a Python dict. The scheduler, the managers, the
  KV connectors and the tests read and write them unchanged.
- `BlockPool` stays Python and calls the Rust functions in its hot methods. It keeps the Python
  path when a metrics collector or reuse watchers are set, and frees blocks of other pools
  itself. KV events are still built in Python, from the evicted hashes Rust returns.
- Everything runs under the GIL on the engine-core thread, as before.

## Build and packaging

The crate is `rust/src/kv-cache` (`vllm-kv-cache-py`), a member of the `rust/` workspace that
takes `pyo3` from the workspace dependencies. It is registered in `tools/build_rust.py` as the
PyO3 module `vllm._rust_kv_cache` (`abi3-py311`), the slot the removed tool-parser bridge used.
So `setup.py`, `./tools/build_rust.sh` and the precompiled-wheel flow (`vllm/_rust_*.so`) build
and package it like the Rust frontend binary: one binary per platform for every
CPython >= 3.11.

For a quick local build of just this module:

```bash
cd rust
PYO3_PYTHON=../.venv/bin/python cargo build --release -p vllm-kv-cache-py --features pyo3/abi3-py311
ln -sf "$PWD/target/release/lib_rust_kv_cache.so" ../vllm/_rust_kv_cache.abi3.so
```

Registering the module makes every source build compile it. A `VLLM_USE_PRECOMPILED` install
also needs `_rust_kv_cache` in the precompiled wheel, otherwise `setup.py` builds the Rust
artifacts locally.

## Tests and benchmarks

- `tests/v1/core`, `tests/v1/simple_kv_offload` and
  `tests/v1/kv_connector/unit/test_cache_pollution_prevention.py` give the same result with
  `VLLM_USE_RUST_KV_CACHE=0` and `=1`: 1371 passed, 8 skipped. The 9 tests that fail or error do
  so under both backends, for environmental reasons: they need 2 GPUs, the `vllm` CLI on PATH, or
  a full engine start.
- `benchmarks/benchmark_block_pool.py --backend both` compares the block operations.
- `benchmarks/benchmark_kv_cache_manager.py --backend both` compares the CPU time per scheduler
  step.

## Upstream status

- Rust is accepted upstream: the Rust frontend in `rust/` landed through an RFC
  (vllm-project/vllm#40846) and is under active development. The only PyO3 bridge so far, the
  tool-parser module, was removed in vllm-project/vllm#59744 because keeping it aligned cost more
  than it was worth. The build plumbing for `vllm._rust_*` modules was kept.
- Changes over 500 lines (excluding kernels, data, config and tests) need an RFC issue first;
  otherwise the PR gets `rfc-required`. This prototype is over that.
- vllm-project/vllm#40459, an open draft since April 2026, is the same idea: a Rust
  `KVCacheBlock`/`BlockPool` behind an opt-in env var, plus scheduler loops. It has no maintainer
  decision. Its numbers come from a CPU-bound case (Qwen3-0.6B, 256 sequences, eager mode). The
  numbers above show the opposite for a large hybrid model. Under the duplicate-work rule in
  `AGENTS.md`, these results belong as a comment there, not in a new PR.
- `rust/AGENTS.md` lists the crates in its ownership table. A PR would add this one there.
