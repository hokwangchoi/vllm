// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Prefix-cache lookups: `BlockPool.get_cached_block` and the
//! `find_longest_cache_hit` loops.

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use crate::hash_map::{BlockHashToBlockMap, get_one_block};

fn make_key<'py>(
    py: Python<'py>,
    buf: &mut Vec<u8>,
    hash: &[u8],
    group_id: u32,
) -> Bound<'py, PyBytes> {
    buf.clear();
    buf.extend_from_slice(hash);
    buf.extend_from_slice(&group_id.to_be_bytes());
    PyBytes::new(py, buf)
}

fn cached_blocks_for<'py>(
    py: Python<'py>,
    cache: &Bound<'py, PyDict>,
    buf: &mut Vec<u8>,
    hash: &[u8],
    group_ids: &[u32],
) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    let mut out = Vec::with_capacity(group_ids.len());
    for &g in group_ids {
        match get_one_block(cache, &make_key(py, buf, hash, g))? {
            Some(b) => out.push(b),
            None => return Ok(None),
        }
    }
    Ok(Some(out))
}

/// `BlockPool.get_cached_block`.
#[pyfunction]
pub(crate) fn get_cached_block<'py>(
    py: Python<'py>,
    hash_map: &Bound<'py, BlockHashToBlockMap>,
    block_hash: &[u8],
    kv_cache_group_ids: Vec<u32>,
) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    let cache = hash_map.borrow().cache.clone_ref(py).into_bound(py);
    let mut buf = Vec::with_capacity(block_hash.len() + 4);
    cached_blocks_for(py, &cache, &mut buf, block_hash, &kv_cache_group_ids)
}

fn hash_at<'py>(hashes: &Bound<'py, PyAny>, i: usize) -> PyResult<Bound<'py, PyAny>> {
    match hashes.cast::<PyList>() {
        Ok(list) => list.get_item(i),
        Err(_) => hashes.get_item(i),
    }
}

/// Phase 1 of `FullAttentionManager.find_longest_cache_hit`: the longest run
/// of cached blocks from the start, one list per group.
// TODO: port the fine-grained (partial block) probing, which stays in Python.
#[pyfunction]
pub(crate) fn find_longest_prefix_hit<'py>(
    py: Python<'py>,
    hash_map: &Bound<'py, BlockHashToBlockMap>,
    block_hashes: &Bound<'py, PyAny>,
    kv_cache_group_ids: Vec<u32>,
    max_num_blocks: usize,
) -> PyResult<Vec<Vec<Bound<'py, PyAny>>>> {
    let cache = hash_map.borrow().cache.clone_ref(py).into_bound(py);
    let n = max_num_blocks.min(block_hashes.len()?);
    let mut computed: Vec<Vec<Bound<'py, PyAny>>> =
        kv_cache_group_ids.iter().map(|_| Vec::new()).collect();
    let mut buf = Vec::new();
    for i in 0..n {
        let h = hash_at(block_hashes, i)?;
        let h = h.cast::<PyBytes>()?;
        let Some(blocks) =
            cached_blocks_for(py, &cache, &mut buf, h.as_bytes(), &kv_cache_group_ids)?
        else {
            break;
        };
        for (c, b) in computed.iter_mut().zip(blocks) {
            c.push(b);
        }
    }
    Ok(computed)
}

/// Coarse path of `MambaManager.find_longest_cache_hit`: the right-most
/// cached block whose end is a multiple of `alignment_tokens`. Returns its
/// index and the block of each group.
#[pyfunction]
pub(crate) fn find_last_aligned_hit<'py>(
    py: Python<'py>,
    hash_map: &Bound<'py, BlockHashToBlockMap>,
    block_hashes: &Bound<'py, PyAny>,
    kv_cache_group_ids: Vec<u32>,
    max_num_blocks: usize,
    block_size: usize,
    alignment_tokens: usize,
) -> PyResult<Option<(usize, Vec<Bound<'py, PyAny>>)>> {
    let cache = hash_map.borrow().cache.clone_ref(py).into_bound(py);
    let mut buf = Vec::new();
    for i in (0..max_num_blocks).rev() {
        let h = hash_at(block_hashes, i)?;
        let h = h.cast::<PyBytes>()?;
        if let Some(blocks) =
            cached_blocks_for(py, &cache, &mut buf, h.as_bytes(), &kv_cache_group_ids)?
        {
            if block_size != alignment_tokens
                && !((i + 1) * block_size).is_multiple_of(alignment_tokens)
            {
                continue;
            }
            return Ok(Some((i, blocks)));
        }
    }
    Ok(None)
}
