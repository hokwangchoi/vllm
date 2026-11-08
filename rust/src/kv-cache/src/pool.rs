// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! `BlockPool` allocate, free and touch.

use pyo3::exceptions::PyAssertionError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySet};

use crate::block::{Block, KVCacheBlock, clone_opt};
use crate::free_queue::FreeKVCacheBlockQueue;
use crate::hash_map::{BlockHashToBlockMap, pop_block};

/// `BlockPool._remove_cached_block_hashes` for one block.
fn remove_cached_block_hashes<'py>(
    py: Python<'py>,
    cache: &Bound<'py, PyDict>,
    hashes_by_block: &Bound<'py, PyDict>,
    block: &Bound<'py, KVCacheBlock>,
    removed: &Bound<'py, PyList>,
) -> PyResult<()> {
    let (primary, id, id_obj) = {
        let b = block.borrow();
        (clone_opt(py, &b.hash), b.id, b.id_obj.clone_ref(py))
    };
    let extra = if hashes_by_block.is_empty() {
        None
    } else {
        let id_obj = id_obj.bind(py);
        let v = hashes_by_block.get_item(id_obj)?;
        if v.is_some() {
            hashes_by_block.del_item(id_obj)?;
        }
        v
    };
    if primary.is_none() && extra.as_ref().is_none_or(|e| e.is_empty().unwrap_or(true)) {
        return Ok(());
    }
    let pop = |h: &Bound<'py, PyAny>| -> PyResult<()> {
        if pop_block(cache, h, id)?.is_some() {
            removed.append(h)?;
        }
        Ok(())
    };
    if let Some(h) = &primary {
        pop(h.bind(py))?;
    }
    if let Some(extra) = extra {
        if let Ok(set) = extra.cast::<PySet>() {
            for h in set.iter() {
                pop(&h)?;
            }
        } else {
            for h in extra.try_iter()? {
                pop(&h?)?;
            }
        }
    }
    block.borrow_mut().reset_hash();
    Ok(())
}

/// `BlockPool.get_new_blocks` without metrics or reuse watchers. Returns the
/// blocks and the evicted hash keys, for the caller to emit events.
// TODO: port the metrics collector and reuse-watcher paths, which stay in
// Python.
#[pyfunction]
pub(crate) fn get_new_blocks<'py>(
    py: Python<'py>,
    queue: &Bound<'py, FreeKVCacheBlockQueue>,
    hash_map: &Bound<'py, BlockHashToBlockMap>,
    hashes_by_block: &Bound<'py, PyDict>,
    num_blocks: usize,
    enable_caching: bool,
) -> PyResult<(Vec<Block>, Bound<'py, PyList>)> {
    let blocks = queue.borrow_mut().pop_blocks(py, num_blocks)?;
    let removed = PyList::empty(py);
    let cache = hash_map.borrow().cache.clone_ref(py).into_bound(py);
    for block in &blocks {
        let block = block.bind(py);
        if enable_caching {
            remove_cached_block_hashes(py, &cache, hashes_by_block, block, &removed)?;
        }
        let mut b = block.borrow_mut();
        if b.ref_cnt != 0 {
            return Err(PyAssertionError::new_err(
                "allocated block has ref_cnt != 0",
            ));
        }
        b.ref_cnt += 1;
    }
    Ok((blocks, removed))
}

/// `BlockPool.touch` without metrics.
#[pyfunction]
pub(crate) fn touch(
    py: Python<'_>,
    queue: &Bound<'_, FreeKVCacheBlockQueue>,
    blocks: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let mut q = queue.borrow_mut();
    for item in blocks.try_iter()? {
        let item = item?;
        let block = item.cast::<KVCacheBlock>()?;
        let (is_null, ref_cnt) = {
            let b = block.borrow();
            (b.is_null, b.ref_cnt)
        };
        if is_null {
            continue;
        }
        // ref_cnt=0 means this block is in the free list (i.e. eviction
        // candidate), so remove it.
        if ref_cnt == 0 {
            q.remove_block(py, block)?;
        }
        block.borrow_mut().ref_cnt += 1;
    }
    Ok(())
}

/// `BlockPool.free_blocks` for this pool's blocks. Blocks of other pools are
/// returned as `{pool: [blocks]}` (or None) for the caller to free.
#[pyfunction]
pub(crate) fn free_blocks<'py>(
    py: Python<'py>,
    pool: &Bound<'py, PyAny>,
    queue: &Bound<'py, FreeKVCacheBlockQueue>,
    ordered_blocks: &Bound<'py, PyAny>,
    enable_caching: bool,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let mut evict_first: Vec<Block> = Vec::new();
    let mut evict_last: Vec<Block> = Vec::new();
    let mut other_pools: Option<Bound<'py, PyDict>> = None;
    for item in ordered_blocks.try_iter()? {
        let item = item?;
        let block = item.cast::<KVCacheBlock>()?;
        let mut b = block.borrow_mut();
        // Never pooled; its ref_cnt is not maintained.
        if b.is_null {
            continue;
        }
        if let Some(p) = &b.pool
            && !p.bind(py).is(pool)
        {
            let others = other_pools.get_or_insert_with(|| PyDict::new(py));
            let p = p.clone_ref(py).into_bound(py);
            drop(b);
            match others.get_item(&p)? {
                Some(list) => list.cast::<PyList>()?.append(block)?,
                None => others.set_item(&p, PyList::new(py, [block])?)?,
            }
            continue;
        }
        b.ref_cnt -= 1;
        if b.ref_cnt == 0 {
            if b.hash.is_none() || !enable_caching {
                // LIFO reuse of non-cached blocks for better GPU locality.
                evict_first.push(block.clone().unbind());
            } else {
                // FIFO reuse of cached blocks for LRU eviction behavior.
                evict_last.push(block.clone().unbind());
            }
        }
    }
    let mut q = queue.borrow_mut();
    q.prepend_blocks(py, &evict_first)?;
    q.append_blocks(py, &evict_last)?;
    Ok(other_pools)
}
