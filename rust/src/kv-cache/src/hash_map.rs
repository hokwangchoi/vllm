// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! `BlockHashToBlockMap`.

use pyo3::exceptions::PyAssertionError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::block::KVCacheBlock;

/// `{block_hash_with_group_id: block | {block_id: block}}`. Mirrors the
/// Python class; the storage is a Python dict exposed as `_cache`.
#[pyclass(module = "vllm._rust_kv_cache", name = "BlockHashToBlockMap")]
pub struct BlockHashToBlockMap {
    #[pyo3(get, set, name = "_cache")]
    pub(crate) cache: Py<PyDict>,
}

fn unexpected_blocks_type(blocks: &Bound<'_, PyAny>) -> PyErr {
    let ty = blocks.get_type().str().map(|s| s.to_string()).unwrap_or_default();
    PyAssertionError::new_err(format!("Invalid KV cache block type {ty}"))
}

/// `BlockHashToBlockMap.get_one_block` on a borrowed dict.
pub(crate) fn get_one_block<'py>(
    cache: &Bound<'py, PyDict>,
    key: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(blocks) = cache.get_item(key)? else {
        return Ok(None);
    };
    if blocks.is_instance_of::<KVCacheBlock>() {
        return Ok(Some(blocks));
    }
    if let Ok(d) = blocks.cast::<PyDict>() {
        return Ok(d.values().iter().next());
    }
    Err(unexpected_blocks_type(&blocks))
}

/// `BlockHashToBlockMap.pop` on a borrowed dict.
pub(crate) fn pop_block<'py>(
    cache: &Bound<'py, PyDict>,
    key: &Bound<'py, PyAny>,
    block_id: i64,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(blocks) = cache.get_item(key)? else {
        return Ok(None);
    };
    if let Ok(b) = blocks.cast::<KVCacheBlock>() {
        if b.borrow().id == block_id {
            cache.del_item(key)?;
            return Ok(Some(blocks));
        }
        return Ok(None);
    }
    if let Ok(d) = blocks.cast::<PyDict>() {
        let block = d.get_item(block_id)?;
        if block.is_some() {
            d.del_item(block_id)?;
        }
        if d.is_empty() {
            cache.del_item(key)?;
        }
        return Ok(block);
    }
    Err(unexpected_blocks_type(&blocks))
}

#[pymethods]
impl BlockHashToBlockMap {
    #[new]
    fn new(py: Python<'_>) -> Self {
        Self {
            cache: PyDict::new(py).unbind(),
        }
    }

    /// Gets any block with the given block hash key.
    fn get_one_block<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        get_one_block(self.cache.bind(py), key)
    }

    /// Checks whether the key maps to the given block ID.
    fn contain(&self, py: Python<'_>, key: &Bound<'_, PyAny>, block_id: i64) -> PyResult<bool> {
        let Some(blocks) = self.cache.bind(py).get_item(key)? else {
            return Ok(false);
        };
        if let Ok(b) = blocks.cast::<KVCacheBlock>() {
            return Ok(b.borrow().id == block_id);
        }
        if let Ok(d) = blocks.cast::<PyDict>() {
            return d.contains(block_id);
        }
        Err(unexpected_blocks_type(&blocks))
    }

    /// Inserts the KVCacheBlock to the cache.
    fn insert(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        block: &Bound<'_, KVCacheBlock>,
    ) -> PyResult<()> {
        let cache = self.cache.bind(py);
        match cache.get_item(key)? {
            None => cache.set_item(key, block),
            Some(blocks) => {
                if let Ok(existing) = blocks.cast::<KVCacheBlock>() {
                    let d = PyDict::new(py);
                    d.set_item(existing.borrow().id_obj.bind(py), existing)?;
                    d.set_item(block.borrow().id_obj.bind(py), block)?;
                    cache.set_item(key, d)
                } else if let Ok(d) = blocks.cast::<PyDict>() {
                    d.set_item(block.borrow().id_obj.bind(py), block)
                } else {
                    Err(unexpected_blocks_type(&blocks))
                }
            }
        }
    }

    /// Checks if block_hash exists and pop block_id from the cache.
    fn pop<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
        block_id: i64,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        pop_block(self.cache.bind(py), key, block_id)
    }

    fn __len__(&self, py: Python<'_>) -> usize {
        self.cache.bind(py).len()
    }
}
