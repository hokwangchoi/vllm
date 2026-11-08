// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! `FreeKVCacheBlockQueue`.

use pyo3::exceptions::{PyAssertionError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::block::{Block, KVCacheBlock, clone_opt, link, new_fake_block};

/// Doubly linked list of free blocks in eviction order, threaded through the
/// blocks' `prev_free_block` / `next_free_block`. Mirrors the Python class.
#[pyclass(module = "vllm._rust_kv_cache", name = "FreeKVCacheBlockQueue")]
pub struct FreeKVCacheBlockQueue {
    #[pyo3(get, set)]
    num_free_blocks: i64,
    #[pyo3(get)]
    fake_free_list_head: Block,
    #[pyo3(get)]
    fake_free_list_tail: Block,
}

impl FreeKVCacheBlockQueue {
    pub(crate) fn remove_block(
        &mut self,
        py: Python<'_>,
        block: &Bound<'_, KVCacheBlock>,
    ) -> PyResult<()> {
        let (prev, next) = {
            let mut b = block.borrow_mut();
            match (b.prev_free_block.take(), b.next_free_block.take()) {
                (Some(p), Some(n)) => (p, n),
                (p, n) => {
                    b.prev_free_block = p;
                    b.next_free_block = n;
                    drop(b);
                    return Err(PyRuntimeError::new_err(format!(
                        "remove() called on an invalid block: {}",
                        block.repr()?
                    )));
                }
            }
        };
        link(py, &prev, &next);
        self.num_free_blocks -= 1;
        Ok(())
    }

    pub(crate) fn prepend_blocks(&mut self, py: Python<'_>, blocks: &[Block]) -> PyResult<()> {
        if blocks.is_empty() {
            return Ok(());
        }
        let head = &self.fake_free_list_head;
        let first = clone_opt(py, &head.borrow(py).next_free_block).ok_or_else(|| {
            PyAssertionError::new_err("next_free_block of fake_free_list_head should always exist")
        })?;
        let mut prev = head.clone_ref(py);
        for block in blocks {
            link(py, &prev, block);
            prev = block.clone_ref(py);
        }
        link(py, &prev, &first);
        self.num_free_blocks += blocks.len() as i64;
        Ok(())
    }

    pub(crate) fn append_blocks(&mut self, py: Python<'_>, blocks: &[Block]) -> PyResult<()> {
        if blocks.is_empty() {
            return Ok(());
        }
        let tail = &self.fake_free_list_tail;
        let mut last = clone_opt(py, &tail.borrow(py).prev_free_block).ok_or_else(|| {
            PyAssertionError::new_err("prev_free_block of fake_free_list_tail should always exist")
        })?;
        for block in blocks {
            link(py, &last, block);
            last = block.clone_ref(py);
        }
        link(py, &last, tail);
        self.num_free_blocks += blocks.len() as i64;
        Ok(())
    }

    pub(crate) fn pop_blocks(&mut self, py: Python<'_>, n: usize) -> PyResult<Vec<Block>> {
        if n == 0 {
            return Ok(Vec::new());
        }
        if self.num_free_blocks < n as i64 {
            return Err(PyAssertionError::new_err("not enough free blocks"));
        }
        self.num_free_blocks -= n as i64;
        let head = &self.fake_free_list_head;
        let mut curr = head.borrow_mut(py).next_free_block.take();
        let mut ret = Vec::with_capacity(n);
        for _ in 0..n {
            let block = curr.ok_or_else(|| PyAssertionError::new_err("free list ended early"))?;
            {
                let mut b = block.borrow_mut(py);
                curr = b.next_free_block.take();
                b.prev_free_block = None;
            }
            ret.push(block);
        }
        if let Some(c) = curr {
            link(py, head, &c);
        }
        Ok(ret)
    }
}

#[pymethods]
impl FreeKVCacheBlockQueue {
    #[new]
    fn new(py: Python<'_>, blocks: Vec<Block>) -> PyResult<Self> {
        let head = new_fake_block(py)?;
        let tail = new_fake_block(py)?;
        let mut prev = head.clone_ref(py);
        for block in &blocks {
            link(py, &prev, block);
            prev = block.clone_ref(py);
        }
        link(py, &prev, &tail);
        Ok(Self {
            num_free_blocks: blocks.len() as i64,
            fake_free_list_head: head,
            fake_free_list_tail: tail,
        })
    }

    fn popleft(&mut self, py: Python<'_>) -> PyResult<Block> {
        let first = clone_opt(py, &self.fake_free_list_head.borrow(py).next_free_block);
        let first = match first {
            Some(f) if !f.is(&self.fake_free_list_tail) => f,
            _ => {
                if self.num_free_blocks != 0 {
                    return Err(PyAssertionError::new_err(format!(
                        "num_free_blocks ({}) is out of sync with the free list.",
                        self.num_free_blocks
                    )));
                }
                return Err(PyValueError::new_err("No free blocks available"));
            }
        };
        let next = first.borrow_mut(py).next_free_block.take().ok_or_else(|| {
            PyRuntimeError::new_err(
                "Invalid block found in popleft() which doesn't have a valid next_free_block",
            )
        })?;
        link(py, &self.fake_free_list_head, &next);
        first.borrow_mut(py).prev_free_block = None;
        self.num_free_blocks -= 1;
        Ok(first)
    }

    fn popleft_n(&mut self, py: Python<'_>, n: usize) -> PyResult<Vec<Block>> {
        self.pop_blocks(py, n)
    }

    fn remove(&mut self, py: Python<'_>, block: &Bound<'_, KVCacheBlock>) -> PyResult<()> {
        self.remove_block(py, block)
    }

    fn append(&mut self, py: Python<'_>, block: Block) -> PyResult<()> {
        self.append_blocks(py, std::slice::from_ref(&block))
    }

    fn prepend_n(&mut self, py: Python<'_>, blocks: Vec<Block>) -> PyResult<()> {
        self.prepend_blocks(py, &blocks)
    }

    fn append_n(&mut self, py: Python<'_>, blocks: Vec<Block>) -> PyResult<()> {
        self.append_blocks(py, &blocks)
    }

    fn get_all_free_blocks(&self, py: Python<'_>) -> PyResult<Vec<Block>> {
        let mut curr = clone_opt(py, &self.fake_free_list_head.borrow(py).next_free_block)
            .ok_or_else(|| {
                PyRuntimeError::new_err(
                    "next_free_block of fake_free_list_head should always exist",
                )
            })?;
        let mut ret = Vec::new();
        loop {
            let next = clone_opt(py, &curr.borrow(py).next_free_block);
            match next {
                Some(n) => {
                    ret.push(curr);
                    curr = n;
                }
                None => return Ok(ret),
            }
        }
    }

    /// Iterate free blocks in eviction order after the cursor.
    #[pyo3(signature = (cursor))]
    fn iter_blocks_after(&self, py: Python<'_>, cursor: Option<Block>) -> FreeBlockIter {
        let curr = match cursor {
            None => clone_opt(py, &self.fake_free_list_head.borrow(py).next_free_block),
            Some(c) => clone_opt(py, &c.borrow(py).next_free_block),
        };
        FreeBlockIter {
            curr,
            tail: self.fake_free_list_tail.clone_ref(py),
        }
    }
}

#[pyclass(module = "vllm._rust_kv_cache")]
pub struct FreeBlockIter {
    curr: Option<Block>,
    tail: Block,
}

#[pymethods]
impl FreeBlockIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> Option<Block> {
        let curr = self.curr.take()?;
        if curr.is(&self.tail) {
            return None;
        }
        self.curr = clone_opt(py, &curr.borrow(py).next_free_block);
        Some(curr)
    }
}
