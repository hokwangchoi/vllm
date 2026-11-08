// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! `KVCacheBlock`.

use pyo3::exceptions::PyAssertionError;
use pyo3::prelude::*;
use pyo3::types::PyBool;

pub(crate) type Block = Py<KVCacheBlock>;

/// KV-cache block metadata. Mirrors the `KVCacheBlock` dataclass.
#[pyclass(module = "vllm._rust_kv_cache", name = "KVCacheBlock")]
pub struct KVCacheBlock {
    pub(crate) id: i64,
    // Python int for `block_id`, so reads don't allocate.
    pub(crate) id_obj: Py<PyAny>,
    #[pyo3(get, set)]
    pub(crate) ref_cnt: i64,
    /// Deferred frees may contain blocks from multiple pools.
    #[pyo3(get, set)]
    pub(crate) pool: Option<Py<PyAny>>,
    #[pyo3(get, set, name = "_block_hash")]
    pub(crate) hash: Option<Py<PyAny>>,
    #[pyo3(get, set, name = "_block_hash_num_tokens")]
    pub(crate) hash_num_tokens: Option<Py<PyAny>>,
    /// Only manipulated by `FreeKVCacheBlockQueue`.
    #[pyo3(get, set)]
    pub(crate) prev_free_block: Option<Block>,
    #[pyo3(get, set)]
    pub(crate) next_free_block: Option<Block>,
    #[pyo3(get, set)]
    pub(crate) is_null: bool,
}

fn opt_eq(py: Python<'_>, a: &Option<Py<PyAny>>, b: &Option<Py<PyAny>>) -> PyResult<bool> {
    match (a, b) {
        (None, None) => Ok(true),
        (Some(a), Some(b)) => a.bind(py).eq(b.bind(py)),
        _ => Ok(false),
    }
}

fn opt_block_eq(py: Python<'_>, a: &Option<Block>, b: &Option<Block>) -> PyResult<bool> {
    match (a, b) {
        (None, None) => Ok(true),
        (Some(a), Some(b)) => a.bind(py).as_any().eq(b.bind(py)),
        _ => Ok(false),
    }
}

pub(crate) fn clone_opt<T>(py: Python<'_>, v: &Option<Py<T>>) -> Option<Py<T>> {
    v.as_ref().map(|x| x.clone_ref(py))
}

#[pymethods]
impl KVCacheBlock {
    #[new]
    #[pyo3(signature = (
        block_id,
        ref_cnt = 0,
        _block_hash = None,
        _block_hash_num_tokens = None,
        prev_free_block = None,
        next_free_block = None,
        is_null = false,
        *,
        pool = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        block_id: &Bound<'_, PyAny>,
        ref_cnt: i64,
        _block_hash: Option<Py<PyAny>>,
        _block_hash_num_tokens: Option<Py<PyAny>>,
        prev_free_block: Option<Block>,
        next_free_block: Option<Block>,
        is_null: bool,
        pool: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        Ok(Self {
            id: block_id.extract()?,
            id_obj: block_id.clone().unbind(),
            ref_cnt,
            pool,
            hash: _block_hash,
            hash_num_tokens: _block_hash_num_tokens,
            prev_free_block,
            next_free_block,
            is_null,
        })
    }

    #[getter]
    fn block_id(&self, py: Python<'_>) -> Py<PyAny> {
        self.id_obj.clone_ref(py)
    }

    #[setter]
    fn set_block_id(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.id = value.extract()?;
        self.id_obj = value.clone().unbind();
        Ok(())
    }

    #[getter]
    fn block_hash(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        clone_opt(py, &self.hash)
    }

    #[getter]
    fn block_hash_num_tokens(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        clone_opt(py, &self.hash_num_tokens)
    }

    #[pyo3(signature = (block_hash, num_tokens = None))]
    fn set_block_hash(
        &mut self,
        block_hash: Py<PyAny>,
        num_tokens: Option<Py<PyAny>>,
    ) -> PyResult<()> {
        if self.hash.is_some() || self.hash_num_tokens.is_some() {
            return Err(PyAssertionError::new_err(
                "The block already has a hash. This should not happen.",
            ));
        }
        self.hash = Some(block_hash);
        self.hash_num_tokens = num_tokens;
        Ok(())
    }

    /// Reset the block hash when the block is evicted.
    pub(crate) fn reset_hash(&mut self) {
        self.hash = None;
        self.hash_num_tokens = None;
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let id_of = |b: &Option<Block>| match b {
            Some(b) => b.borrow(py).id.to_string(),
            None => "None".to_string(),
        };
        let hash = match &self.hash {
            Some(h) => h.bind(py).repr()?.to_string(),
            None => "None".to_string(),
        };
        let num_tokens = match &self.hash_num_tokens {
            Some(n) => n.bind(py).str()?.to_string(),
            None => "None".to_string(),
        };
        Ok(format!(
            "KVCacheBlock(block_id={}, ref_cnt={}, _block_hash={}, \
             _block_hash_num_tokens={}, prev_free_block={}, next_free_block={})",
            self.id,
            self.ref_cnt,
            hash,
            num_tokens,
            id_of(&self.prev_free_block),
            id_of(&self.next_free_block),
        ))
    }

    /// Dataclass equality: all fields except `pool`, identity first.
    fn __eq__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let Ok(other) = other.cast::<KVCacheBlock>() else {
            return Ok(py.NotImplemented().into_bound(py));
        };
        let result = if slf.is(other) {
            true
        } else {
            // Clone fields out so no borrow is held while Python compares.
            let (a, b) = (slf.borrow(), other.borrow());
            if a.id != b.id || a.ref_cnt != b.ref_cnt || a.is_null != b.is_null {
                false
            } else {
                let fields = (
                    clone_opt(py, &a.hash),
                    clone_opt(py, &b.hash),
                    clone_opt(py, &a.hash_num_tokens),
                    clone_opt(py, &b.hash_num_tokens),
                    clone_opt(py, &a.prev_free_block),
                    clone_opt(py, &b.prev_free_block),
                    clone_opt(py, &a.next_free_block),
                    clone_opt(py, &b.next_free_block),
                );
                drop((a, b));
                opt_eq(py, &fields.0, &fields.1)?
                    && opt_eq(py, &fields.2, &fields.3)?
                    && opt_block_eq(py, &fields.4, &fields.5)?
                    && opt_block_eq(py, &fields.6, &fields.7)?
            }
        };
        Ok(PyBool::new(py, result).to_owned().into_any())
    }
}

pub(crate) fn new_fake_block(py: Python<'_>) -> PyResult<Block> {
    Py::new(
        py,
        KVCacheBlock {
            id: -1,
            id_obj: (-1i64).into_pyobject(py)?.into_any().unbind(),
            ref_cnt: 0,
            pool: None,
            hash: None,
            hash_num_tokens: None,
            prev_free_block: None,
            next_free_block: None,
            is_null: false,
        },
    )
}

pub(crate) fn link(py: Python<'_>, a: &Block, b: &Block) {
    a.borrow_mut(py).next_free_block = Some(b.clone_ref(py));
    b.borrow_mut(py).prev_free_block = Some(a.clone_ref(py));
}
