// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Bump allocation.

/// A bump allocator over a fixed byte budget, reset wholesale rather than freed
/// per allocation.
///
/// # Why
///
/// The performance model forbids allocation in the frame loop. An arena is how
/// per-frame scratch memory is served: allocation is a bounds check and a
/// pointer increment, and the whole arena is released by setting one integer
/// back to zero.
///
/// # What it is not
///
/// This arena stores **plain data only**. It does not run destructors, so it
/// must not hold anything owning a resource. That restriction is what keeps
/// `reset` free.
///
/// # Example
///
/// ```
/// use mua_mem::Arena;
///
/// let mut arena = Arena::with_capacity(1024);
/// let xs: &mut [u32] = arena.alloc_slice(16).expect("fits");
/// xs[0] = 7;
/// assert_eq!(xs.len(), 16);
///
/// arena.reset();                       // frees everything at once
/// assert_eq!(arena.used(), 0);
/// ```
#[derive(Debug)]
pub struct Arena {
    buf: Box<[u8]>,
    head: usize,
    high_water: usize,
    allocations: u32,
}

/// A snapshot of an [`Arena`]'s usage, for budget reporting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaStats {
    /// Total bytes reserved.
    pub capacity: usize,
    /// Bytes currently handed out.
    pub used: usize,
    /// Largest `used` seen since construction. The number to size a budget by.
    pub high_water: usize,
    /// Allocations served since the last [`Arena::reset`].
    pub allocations: u32,
}

impl Arena {
    /// Reserves `capacity` bytes up front.
    ///
    /// This is the only allocation an arena ever performs.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: vec![0_u8; capacity].into_boxed_slice(),
            head: 0,
            high_water: 0,
            allocations: 0,
        }
    }

    /// Bytes reserved.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    /// Bytes currently handed out.
    #[inline]
    #[must_use]
    pub fn used(&self) -> usize {
        self.head
    }

    /// Bytes still available, ignoring alignment padding.
    #[inline]
    #[must_use]
    pub fn remaining(&self) -> usize {
        self.buf.len() - self.head
    }

    /// Usage snapshot.
    #[inline]
    #[must_use]
    pub fn stats(&self) -> ArenaStats {
        ArenaStats {
            capacity: self.buf.len(),
            used: self.head,
            high_water: self.high_water,
            allocations: self.allocations,
        }
    }

    /// Releases every allocation at once.
    ///
    /// Does **not** run destructors — see the type documentation. The high
    /// water mark survives, because that is the figure a budget is sized by.
    #[inline]
    pub fn reset(&mut self) {
        self.head = 0;
        self.allocations = 0;
    }

    /// Allocates a zeroed slice of `len` values of `T`.
    ///
    /// Returns `None` when the arena is full, rather than growing. An arena
    /// that grows is not an arena.
    ///
    /// # Panics
    ///
    /// Panics if `T` is a zero-sized type, which an arena cannot meaningfully
    /// serve.
    pub fn alloc_slice<T: Copy + Default>(&mut self, len: usize) -> Option<&mut [T]> {
        let size = std::mem::size_of::<T>();
        assert!(size > 0, "Arena cannot allocate a zero-sized type");
        let align = std::mem::align_of::<T>();

        let base = self.buf.as_ptr() as usize;
        let unaligned = base + self.head;
        let padding = (align - (unaligned % align)) % align;
        let bytes = size.checked_mul(len)?;
        let end = self.head.checked_add(padding)?.checked_add(bytes)?;
        if end > self.buf.len() {
            return None;
        }

        let offset = self.head + padding;
        self.head = end;
        self.high_water = self.high_water.max(self.head);
        self.allocations += 1;

        // SAFETY: `offset` is within `buf`, aligned for `T` by the padding
        // computed above, and `bytes` past it is also within `buf` (checked).
        // The region is owned exclusively by `self` for the returned lifetime,
        // and `T: Copy + Default` means no destructor is owed and all-zero is
        // not necessarily `T::default()` — so the slice is written before
        // being returned.
        #[allow(unsafe_code)]
        let slice = unsafe {
            let ptr = self.buf.as_mut_ptr().add(offset).cast::<T>();
            std::slice::from_raw_parts_mut(ptr, len)
        };
        for v in slice.iter_mut() {
            *v = T::default();
        }
        Some(slice)
    }

    /// Allocates one value of `T`, initialized to `value`.
    ///
    /// Returns `None` when the arena is full.
    pub fn alloc<T: Copy + Default>(&mut self, value: T) -> Option<&mut T> {
        let slice = self.alloc_slice::<T>(1)?;
        slice[0] = value;
        Some(&mut slice[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocation_is_sequential_and_tracked() {
        let mut a = Arena::with_capacity(1024);
        assert_eq!(a.used(), 0);
        let _ = a.alloc_slice::<u32>(4).unwrap();
        assert_eq!(a.used(), 16);
        let _ = a.alloc_slice::<u32>(4).unwrap();
        assert_eq!(a.used(), 32);
        assert_eq!(a.stats().allocations, 2);
    }

    #[test]
    fn reset_frees_everything_but_keeps_the_high_water_mark() {
        let mut a = Arena::with_capacity(1024);
        let _ = a.alloc_slice::<u64>(32).unwrap();
        assert_eq!(a.used(), 256);
        a.reset();
        assert_eq!(a.used(), 0);
        assert_eq!(a.stats().allocations, 0);
        assert_eq!(a.stats().high_water, 256, "high water is what a budget is sized by");
    }

    #[test]
    fn exhaustion_returns_none_and_does_not_grow() {
        let mut a = Arena::with_capacity(64);
        assert!(a.alloc_slice::<u32>(16).is_some()); // exactly 64 bytes
        assert!(a.alloc_slice::<u32>(1).is_none());
        assert_eq!(a.capacity(), 64, "an arena that grows is not an arena");
    }

    #[test]
    fn oversized_request_returns_none() {
        let mut a = Arena::with_capacity(64);
        assert!(a.alloc_slice::<u32>(1_000_000).is_none());
        assert_eq!(a.used(), 0, "a failed allocation must not consume space");
    }

    #[test]
    fn overflow_in_size_calculation_returns_none() {
        let mut a = Arena::with_capacity(64);
        assert!(a.alloc_slice::<u64>(usize::MAX).is_none());
    }

    #[test]
    fn allocations_are_correctly_aligned() {
        let mut a = Arena::with_capacity(4096);
        // Force a misaligned head, then allocate something with 16-byte alignment.
        let _ = a.alloc_slice::<u8>(1).unwrap();
        assert_eq!(a.used(), 1);

        #[repr(C, align(16))]
        #[derive(Clone, Copy, Default)]
        struct Aligned16([f32; 4]);

        let s = a.alloc_slice::<Aligned16>(2).unwrap();
        let addr = s.as_ptr() as usize;
        assert_eq!(addr % 16, 0, "alignment padding was not applied");
    }

    #[test]
    fn slices_are_independent_and_writable() {
        let mut a = Arena::with_capacity(1024);
        let first: Vec<u32> = {
            let s = a.alloc_slice::<u32>(4).unwrap();
            s.copy_from_slice(&[1, 2, 3, 4]);
            s.to_vec()
        };
        let second = a.alloc_slice::<u32>(4).unwrap();
        second.copy_from_slice(&[9, 9, 9, 9]);
        assert_eq!(first, vec![1, 2, 3, 4], "second allocation overwrote the first");
    }

    #[test]
    fn allocated_memory_is_default_initialized() {
        let mut a = Arena::with_capacity(256);
        {
            let s = a.alloc_slice::<u32>(8).unwrap();
            s.fill(0xDEAD_BEEF);
        }
        a.reset();
        let s = a.alloc_slice::<u32>(8).unwrap();
        assert!(s.iter().all(|&v| v == 0), "reused memory was not re-initialized");
    }

    #[test]
    fn alloc_single_value_round_trips() {
        let mut a = Arena::with_capacity(64);
        let v = a.alloc(42_u32).unwrap();
        assert_eq!(*v, 42);
        *v = 7;
        assert_eq!(*v, 7);
    }

    #[test]
    #[should_panic(expected = "zero-sized type")]
    fn zero_sized_types_are_rejected() {
        let mut a = Arena::with_capacity(64);
        let _ = a.alloc_slice::<()>(1);
    }
}
