// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Rust fast paths for `vllm/v1/core/block_pool.py` and `kv_cache_utils.py`.
//!
//! Drop-in replacements for `KVCacheBlock`, `FreeKVCacheBlockQueue` and
//! `BlockHashToBlockMap`, plus loop kernels for the `BlockPool` hot methods.
//! Blocks stay Python objects and the hash map stays a Python dict, so the
//! Python code, tests and connectors that read them keep working; only the
//! loops over blocks run in Rust.

mod block;
mod cache_hit;
mod free_queue;
mod hash_map;
mod pool;

use pyo3::prelude::*;

#[pymodule]
fn _rust_kv_cache(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<block::KVCacheBlock>()?;
    m.add_class::<free_queue::FreeKVCacheBlockQueue>()?;
    m.add_class::<free_queue::FreeBlockIter>()?;
    m.add_class::<hash_map::BlockHashToBlockMap>()?;
    m.add_function(wrap_pyfunction!(cache_hit::get_cached_block, m)?)?;
    m.add_function(wrap_pyfunction!(cache_hit::find_longest_prefix_hit, m)?)?;
    m.add_function(wrap_pyfunction!(cache_hit::find_last_aligned_hit, m)?)?;
    m.add_function(wrap_pyfunction!(pool::get_new_blocks, m)?)?;
    m.add_function(wrap_pyfunction!(pool::touch, m)?)?;
    m.add_function(wrap_pyfunction!(pool::free_blocks, m)?)?;
    Ok(())
}
