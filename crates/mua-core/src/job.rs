// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Parallel execution over spans.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Counters describing what a [`JobPool`] has done.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JobStats {
    /// `parallel_for` calls served.
    pub dispatches: u64,
    /// Chunks executed across all dispatches.
    pub chunks: u64,
    /// Chunks that ran on the calling thread because splitting was not
    /// worthwhile. A high proportion means the chunk size is too large.
    pub inline_chunks: u64,
}

/// A fixed worker pool for data-parallel work over slices.
///
/// # What this is, and what it is not
///
/// This is `parallel_for` over a contiguous span, which is the shape of almost
/// every engine system: transform update, culling, particle integration. It
/// splits a slice into chunks and runs them across threads.
///
/// It is **not** a work-stealing scheduler with dependency edges between
/// heterogeneous jobs. That is FR-02 and FR-03, and it is deliberately not here
/// yet — the `2027.01` milestone exists to measure whether the simpler thing is
/// adequate before building the complicated thing. `bench-jobs` is how that gets
/// decided rather than assumed.
///
/// # Threading
///
/// Uses [`std::thread::scope`], so worker threads cannot outlive the borrowed
/// data and no `'static` bound or `Arc` wrapping is forced on callers.
///
/// # Example
///
/// ```
/// use mua_core::JobPool;
///
/// let pool = JobPool::new(4);
/// let mut data: Vec<u32> = (0..1000).collect();
///
/// pool.parallel_for_mut(&mut data, 64, |chunk| {
///     for v in chunk {
///         *v *= 2;
///     }
/// });
///
/// assert_eq!(data[10], 20);
/// ```
#[derive(Debug)]
pub struct JobPool {
    workers: usize,
    stats: Arc<StatCounters>,
}

#[derive(Debug, Default)]
struct StatCounters {
    dispatches: AtomicU64,
    chunks: AtomicU64,
    inline_chunks: AtomicU64,
}

impl Default for JobPool {
    fn default() -> Self {
        Self::with_available_parallelism()
    }
}

impl JobPool {
    /// A pool with `workers` threads.
    ///
    /// `workers` is clamped to at least 1; a pool with zero workers would be a
    /// deadlock waiting to happen.
    #[must_use]
    pub fn new(workers: usize) -> Self {
        Self { workers: workers.max(1), stats: Arc::new(StatCounters::default()) }
    }

    /// A pool sized to the machine, leaving one core for the main thread.
    #[must_use]
    pub fn with_available_parallelism() -> Self {
        let n = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        Self::new(n.saturating_sub(1).max(1))
    }

    /// Number of worker threads.
    #[inline]
    #[must_use]
    pub const fn workers(&self) -> usize {
        self.workers
    }

    /// Counters since construction.
    #[must_use]
    pub fn stats(&self) -> JobStats {
        JobStats {
            dispatches: self.stats.dispatches.load(Ordering::Relaxed),
            chunks: self.stats.chunks.load(Ordering::Relaxed),
            inline_chunks: self.stats.inline_chunks.load(Ordering::Relaxed),
        }
    }

    /// Runs `f` over mutable chunks of `data`, in parallel.
    ///
    /// `chunk_size` is a hint: chunks smaller than this are not split further,
    /// because below some size the scheduling cost exceeds the work.
    ///
    /// Runs inline on the calling thread when there is one worker, or when the
    /// data fits in a single chunk — so small workloads pay nothing. `f` is
    /// never called with an empty slice.
    pub fn parallel_for_mut<T, F>(&self, data: &mut [T], chunk_size: usize, f: F)
    where
        T: Send,
        F: Fn(&mut [T]) + Sync,
    {
        self.stats.dispatches.fetch_add(1, Ordering::Relaxed);
        if data.is_empty() {
            return;
        }
        let chunk_size = chunk_size.max(1);

        if self.workers == 1 || data.len() <= chunk_size {
            self.stats.chunks.fetch_add(1, Ordering::Relaxed);
            self.stats.inline_chunks.fetch_add(1, Ordering::Relaxed);
            f(data);
            return;
        }

        // Bound to a local so the slice-of-slices outlives the thread scope.
        let mut chunks: Vec<&mut [T]> = data.chunks_mut(chunk_size).collect();
        let n = chunks.len();
        self.stats.chunks.fetch_add(n as u64, Ordering::Relaxed);

        let f = &f;
        let per_thread = n.div_ceil(self.workers).max(1);
        std::thread::scope(|scope| {
            for group in chunks.chunks_mut(per_thread) {
                scope.spawn(move || {
                    for chunk in group.iter_mut() {
                        f(chunk);
                    }
                });
            }
        });
    }

    /// Runs `f` over mutable chunks of `data`, passing each chunk's starting
    /// index within the whole slice.
    ///
    /// Necessary whenever a system must correlate one column with another — the
    /// common case in an ECS, where a chunk of transforms has to find the
    /// matching velocities. Without the offset a caller cannot do that, and
    /// `parallel_for_mut` alone is only useful for element-local work.
    ///
    /// # Example
    ///
    /// ```
    /// use mua_core::JobPool;
    ///
    /// let pool = JobPool::new(4);
    /// let src: Vec<u32> = (0..1000).collect();
    /// let mut dst = vec![0_u32; 1000];
    ///
    /// pool.parallel_for_mut_indexed(&mut dst, 64, |start, chunk| {
    ///     for (i, v) in chunk.iter_mut().enumerate() {
    ///         *v = src[start + i] * 2;        // correlate with another column
    ///     }
    /// });
    ///
    /// assert_eq!(dst[500], 1000);
    /// ```
    pub fn parallel_for_mut_indexed<T, F>(&self, data: &mut [T], chunk_size: usize, f: F)
    where
        T: Send,
        F: Fn(usize, &mut [T]) + Sync,
    {
        self.stats.dispatches.fetch_add(1, Ordering::Relaxed);
        if data.is_empty() {
            return;
        }
        let chunk_size = chunk_size.max(1);

        if self.workers == 1 || data.len() <= chunk_size {
            self.stats.chunks.fetch_add(1, Ordering::Relaxed);
            self.stats.inline_chunks.fetch_add(1, Ordering::Relaxed);
            f(0, data);
            return;
        }

        // Pair each chunk with its start index before splitting across threads,
        // because `chunks_mut` does not preserve position information.
        let mut chunks: Vec<(usize, &mut [T])> =
            data.chunks_mut(chunk_size).enumerate().map(|(i, c)| (i * chunk_size, c)).collect();
        let n = chunks.len();
        self.stats.chunks.fetch_add(n as u64, Ordering::Relaxed);

        let f = &f;
        let per_thread = n.div_ceil(self.workers).max(1);
        std::thread::scope(|scope| {
            for group in chunks.chunks_mut(per_thread) {
                scope.spawn(move || {
                    for (start, chunk) in group.iter_mut() {
                        f(*start, chunk);
                    }
                });
            }
        });
    }

    /// Runs `f` over shared chunks of `data`, in parallel.
    pub fn parallel_for<T, F>(&self, data: &[T], chunk_size: usize, f: F)
    where
        T: Sync,
        F: Fn(&[T]) + Sync,
    {
        self.stats.dispatches.fetch_add(1, Ordering::Relaxed);
        if data.is_empty() {
            return;
        }
        let chunk_size = chunk_size.max(1);

        if self.workers == 1 || data.len() <= chunk_size {
            self.stats.chunks.fetch_add(1, Ordering::Relaxed);
            self.stats.inline_chunks.fetch_add(1, Ordering::Relaxed);
            f(data);
            return;
        }

        let chunks: Vec<&[T]> = data.chunks(chunk_size).collect();
        self.stats.chunks.fetch_add(chunks.len() as u64, Ordering::Relaxed);

        let f = &f;
        let per_thread = chunks.len().div_ceil(self.workers);
        std::thread::scope(|scope| {
            for group in chunks.chunks(per_thread.max(1)) {
                scope.spawn(move || {
                    for chunk in group {
                        f(chunk);
                    }
                });
            }
        });
    }

    /// Maps `f` over chunks and folds the per-chunk results with `reduce`.
    ///
    /// `reduce` must be associative and commutative, because chunk completion
    /// order is unspecified.
    ///
    /// # Panics
    ///
    /// Panics if a worker thread panics, propagating that panic to the caller.
    pub fn map_reduce<T, R, F, G>(
        &self,
        data: &[T],
        chunk_size: usize,
        identity: R,
        f: F,
        reduce: G,
    ) -> R
    where
        T: Sync,
        R: Send + Clone,
        F: Fn(&[T]) -> R + Sync,
        G: Fn(R, R) -> R,
    {
        self.stats.dispatches.fetch_add(1, Ordering::Relaxed);
        if data.is_empty() {
            return identity;
        }
        let chunk_size = chunk_size.max(1);

        if self.workers == 1 || data.len() <= chunk_size {
            self.stats.chunks.fetch_add(1, Ordering::Relaxed);
            self.stats.inline_chunks.fetch_add(1, Ordering::Relaxed);
            return reduce(identity, f(data));
        }

        let chunks: Vec<&[T]> = data.chunks(chunk_size).collect();
        self.stats.chunks.fetch_add(chunks.len() as u64, Ordering::Relaxed);

        let f = &f;
        let per_thread = chunks.len().div_ceil(self.workers);
        let partials: Vec<Vec<R>> = std::thread::scope(|scope| {
            let handles: Vec<_> = chunks
                .chunks(per_thread.max(1))
                .map(|group| scope.spawn(move || group.iter().map(|c| f(c)).collect::<Vec<R>>()))
                .collect();
            handles.into_iter().map(|h| h.join().expect("worker panicked")).collect()
        });

        partials.into_iter().flatten().fold(identity, reduce)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_for_mut_visits_every_element_exactly_once() {
        let pool = JobPool::new(4);
        let mut data: Vec<u32> = vec![0; 10_000];
        pool.parallel_for_mut(&mut data, 128, |chunk| {
            for v in chunk {
                *v += 1;
            }
        });
        assert!(data.iter().all(|&v| v == 1), "some element was skipped or double-visited");
    }

    #[test]
    fn results_match_the_sequential_equivalent() {
        let pool = JobPool::new(8);
        let mut parallel: Vec<u64> = (0..5000).collect();
        let mut sequential = parallel.clone();

        let work = |chunk: &mut [u64]| {
            for v in chunk {
                *v = v.wrapping_mul(2_654_435_761).rotate_left(7);
            }
        };
        pool.parallel_for_mut(&mut parallel, 64, work);
        work(&mut sequential);

        assert_eq!(parallel, sequential);
    }

    #[test]
    fn a_single_worker_runs_inline() {
        let pool = JobPool::new(1);
        let mut data = vec![1_u32; 100];
        pool.parallel_for_mut(&mut data, 10, |c| c.iter_mut().for_each(|v| *v += 1));
        assert!(data.iter().all(|&v| v == 2));
        let s = pool.stats();
        assert_eq!(s.chunks, 1, "one worker should not split");
        assert_eq!(s.inline_chunks, 1);
    }

    #[test]
    fn small_data_runs_inline_without_spawning() {
        let pool = JobPool::new(8);
        let mut data = vec![0_u32; 10];
        pool.parallel_for_mut(&mut data, 64, |c| c.iter_mut().for_each(|v| *v = 5));
        assert_eq!(pool.stats().inline_chunks, 1, "small workloads must not pay for threads");
        assert!(data.iter().all(|&v| v == 5));
    }

    #[test]
    fn empty_input_is_handled() {
        let pool = JobPool::new(4);
        let mut empty: Vec<u32> = Vec::new();
        pool.parallel_for_mut(&mut empty, 16, |_| panic!("f must not be called on empty input"));
        assert!(empty.is_empty());
        pool.parallel_for(&empty, 16, |_| panic!("f must not be called on empty input"));
        let sum = pool.map_reduce(&empty, 16, 7_u32, |_| panic!("not called"), |a, b| a + b);
        assert_eq!(sum, 7, "an empty map_reduce returns the identity");
    }

    #[test]
    fn chunk_size_zero_is_clamped_not_divided_by() {
        let pool = JobPool::new(4);
        let mut data = vec![0_u32; 100];
        pool.parallel_for_mut(&mut data, 0, |c| c.iter_mut().for_each(|v| *v += 1));
        assert!(data.iter().all(|&v| v == 1));
    }

    #[test]
    fn parallel_for_shared_reads_every_element() {
        let pool = JobPool::new(4);
        let data: Vec<u32> = (0..1000).collect();
        let total = AtomicU64::new(0);
        pool.parallel_for(&data, 64, |chunk| {
            let sum: u64 = chunk.iter().map(|&v| u64::from(v)).sum();
            total.fetch_add(sum, Ordering::Relaxed);
        });
        assert_eq!(total.load(Ordering::Relaxed), (0..1000_u64).sum::<u64>());
    }

    #[test]
    fn map_reduce_sums_correctly() {
        let pool = JobPool::new(4);
        let data: Vec<u64> = (1..=10_000).collect();
        let sum = pool.map_reduce(&data, 128, 0_u64, |c| c.iter().sum(), |a, b| a + b);
        assert_eq!(sum, (1..=10_000_u64).sum::<u64>());
    }

    #[test]
    fn map_reduce_matches_sequential_for_max() {
        let pool = JobPool::new(6);
        let data: Vec<u64> =
            (0..4096).map(|i: u64| i.wrapping_mul(2_654_435_761) % 99991).collect();
        let want = data.iter().copied().max().unwrap();
        let got =
            pool.map_reduce(&data, 100, 0, |c| c.iter().copied().max().unwrap_or(0), std::cmp::max);
        assert_eq!(got, want);
    }

    #[test]
    fn worker_count_is_never_zero() {
        assert_eq!(JobPool::new(0).workers(), 1);
        assert!(JobPool::with_available_parallelism().workers() >= 1);
    }

    #[test]
    fn indexed_chunks_report_their_true_offset() {
        let pool = JobPool::new(4);
        let mut data: Vec<usize> = vec![0; 1000];
        pool.parallel_for_mut_indexed(&mut data, 64, |start, chunk| {
            for (i, v) in chunk.iter_mut().enumerate() {
                *v = start + i;
            }
        });
        // Every element should hold its own global index.
        for (i, &v) in data.iter().enumerate() {
            assert_eq!(v, i, "element {i} received offset {v}");
        }
    }

    #[test]
    fn indexed_correlates_two_columns_correctly() {
        let pool = JobPool::new(6);
        let src: Vec<u64> = (0..5000).map(|i: u64| i.wrapping_mul(7)).collect();
        let mut dst = vec![0_u64; 5000];
        pool.parallel_for_mut_indexed(&mut dst, 128, |start, chunk| {
            for (i, v) in chunk.iter_mut().enumerate() {
                *v = src[start + i] + 1;
            }
        });
        let expected: Vec<u64> = src.iter().map(|v| v + 1).collect();
        assert_eq!(dst, expected);
    }

    #[test]
    fn indexed_handles_inline_and_empty_paths() {
        let pool = JobPool::new(8);
        let mut small = vec![9_usize; 4];
        pool.parallel_for_mut_indexed(&mut small, 64, |start, chunk| {
            assert_eq!(start, 0, "the inline path must report offset 0");
            chunk.fill(start);
        });
        assert_eq!(small, vec![0, 0, 0, 0]);

        let mut empty: Vec<usize> = Vec::new();
        pool.parallel_for_mut_indexed(&mut empty, 8, |_, _| panic!("must not run on empty input"));
    }

    #[test]
    fn indexed_covers_an_uneven_tail() {
        let pool = JobPool::new(3);
        let mut data = vec![usize::MAX; 1001];
        pool.parallel_for_mut_indexed(&mut data, 7, |start, chunk| {
            for (i, v) in chunk.iter_mut().enumerate() {
                *v = start + i;
            }
        });
        assert_eq!(data.last(), Some(&1000), "the tail chunk got the wrong offset");
        assert!(data.iter().enumerate().all(|(i, &v)| v == i));
    }

    #[test]
    fn uneven_chunking_covers_the_tail() {
        let pool = JobPool::new(3);
        // 1001 is not divisible by the chunk size or the worker count.
        let mut data = vec![0_u32; 1001];
        pool.parallel_for_mut(&mut data, 7, |c| c.iter_mut().for_each(|v| *v += 1));
        assert_eq!(data.iter().filter(|&&v| v == 1).count(), 1001, "the tail was dropped");
    }
}
