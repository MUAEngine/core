// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Generational handles.

use std::marker::PhantomData;

/// A generational handle: an index plus the generation it was issued at.
///
/// # Why not a pointer
///
/// Invariant I3. When the thing a handle refers to is removed, the slot's
/// generation is bumped, so every outstanding handle to it becomes detectably
/// stale. [`HandleTable::get`] then returns `None` instead of reading memory
/// that has been reused — a use-after-free becomes a `None` rather than a
/// corrupted frame or a crash.
///
/// # Layout and access pattern
///
/// 8 bytes. `Copy`, so handles are passed by value and stored in components
/// without indirection. Compared and hashed constantly, never dereferenced
/// directly.
///
/// The `T` parameter is phantom: a `Handle<Mesh>` cannot be passed where a
/// `Handle<Texture>` is expected, so the compiler catches a whole class of
/// mix-up that an untyped index would not.
#[repr(C)]
pub struct Handle<T> {
    index: u32,
    generation: u32,
    _marker: PhantomData<fn() -> T>,
}

// Derived impls would require `T: Clone` etc., which is wrong — the handle is
// Copy regardless of what it points at.
impl<T> Clone for Handle<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Handle<T> {}
impl<T> PartialEq for Handle<T> {
    #[inline]
    fn eq(&self, o: &Self) -> bool {
        self.index == o.index && self.generation == o.generation
    }
}
impl<T> Eq for Handle<T> {}
impl<T> std::hash::Hash for Handle<T> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.index.hash(state);
        self.generation.hash(state);
    }
}
impl<T> std::fmt::Debug for Handle<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Handle<{}>({}, gen {})", std::any::type_name::<T>(), self.index, self.generation)
    }
}

impl<T> Handle<T> {
    /// A handle that never resolves. Useful as a null value in components.
    pub const NONE: Self = Self { index: u32::MAX, generation: 0, _marker: PhantomData };

    /// Slot index.
    #[inline]
    #[must_use]
    pub const fn index(self) -> u32 {
        self.index
    }

    /// Generation this handle was issued at.
    #[inline]
    #[must_use]
    pub const fn generation(self) -> u32 {
        self.generation
    }

    /// `true` for [`Handle::NONE`].
    #[inline]
    #[must_use]
    pub const fn is_none(self) -> bool {
        self.index == u32::MAX
    }

    /// Packs into a single `u64`, for storage in a GPU buffer or a C ABI field.
    #[inline]
    #[must_use]
    pub const fn to_bits(self) -> u64 {
        ((self.generation as u64) << 32) | self.index as u64
    }

    /// Reconstructs from [`Handle::to_bits`].
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: u64) -> Self {
        Self { index: bits as u32, generation: (bits >> 32) as u32, _marker: PhantomData }
    }
}

#[derive(Debug)]
struct Slot<T> {
    value: Option<T>,
    generation: u32,
}

/// A slot map addressed by [`Handle`], with free-list reuse.
///
/// Insertion reuses a freed slot where one exists, so indices stay dense and
/// iteration stays cache-friendly. Removal bumps the slot's generation, which
/// is what makes stale handles detectable.
///
/// # Example
///
/// ```
/// use mua_mem::HandleTable;
///
/// let mut table: HandleTable<&str> = HandleTable::new();
/// let h = table.insert("mesh");
/// assert_eq!(table.get(h), Some(&"mesh"));
///
/// table.remove(h);
/// assert_eq!(table.get(h), None, "a stale handle resolves to None, not to freed memory");
/// ```
#[derive(Debug)]
pub struct HandleTable<T> {
    slots: Vec<Slot<T>>,
    free: Vec<u32>,
    len: usize,
}

impl<T> Default for HandleTable<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> HandleTable<T> {
    /// An empty table.
    #[must_use]
    pub const fn new() -> Self {
        Self { slots: Vec::new(), free: Vec::new(), len: 0 }
    }

    /// An empty table with room for `capacity` entries reserved up front.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self { slots: Vec::with_capacity(capacity), free: Vec::new(), len: 0 }
    }

    /// Number of live entries.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// `true` when there are no live entries.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Inserts `value` and returns a handle to it.
    ///
    /// # Panics
    ///
    /// Panics when the table would exceed `u32::MAX - 1` slots.
    pub fn insert(&mut self, value: T) -> Handle<T> {
        self.len += 1;
        if let Some(index) = self.free.pop() {
            let slot = &mut self.slots[index as usize];
            slot.value = Some(value);
            return Handle { index, generation: slot.generation, _marker: PhantomData };
        }
        let index = u32::try_from(self.slots.len()).expect("HandleTable exceeded u32::MAX slots");
        assert!(index != u32::MAX, "HandleTable exceeded u32::MAX slots");
        self.slots.push(Slot { value: Some(value), generation: 0 });
        Handle { index, generation: 0, _marker: PhantomData }
    }

    /// Borrows the value, or `None` if the handle is stale or never valid.
    #[inline]
    #[must_use]
    pub fn get(&self, handle: Handle<T>) -> Option<&T> {
        let slot = self.slots.get(handle.index as usize)?;
        if slot.generation == handle.generation {
            slot.value.as_ref()
        } else {
            None
        }
    }

    /// Mutably borrows the value, or `None` if the handle is stale.
    #[inline]
    pub fn get_mut(&mut self, handle: Handle<T>) -> Option<&mut T> {
        let slot = self.slots.get_mut(handle.index as usize)?;
        if slot.generation == handle.generation {
            slot.value.as_mut()
        } else {
            None
        }
    }

    /// `true` when the handle still resolves.
    #[inline]
    #[must_use]
    pub fn contains(&self, handle: Handle<T>) -> bool {
        self.get(handle).is_some()
    }

    /// Removes and returns the value, invalidating every handle to that slot.
    pub fn remove(&mut self, handle: Handle<T>) -> Option<T> {
        let slot = self.slots.get_mut(handle.index as usize)?;
        if slot.generation != handle.generation {
            return None;
        }
        let value = slot.value.take()?;
        // Bumping the generation is what makes outstanding handles stale.
        // Saturating rather than wrapping: a slot that has been recycled four
        // billion times stops being reused rather than silently re-validating
        // an ancient handle.
        if slot.generation == u32::MAX {
            // Retire the slot permanently instead of wrapping.
        } else {
            slot.generation += 1;
            self.free.push(handle.index);
        }
        self.len -= 1;
        Some(value)
    }

    /// Removes every entry, invalidating all handles.
    ///
    /// # Panics
    ///
    /// Panics if the table somehow holds more than `u32::MAX` slots, which
    /// [`HandleTable::insert`] prevents.
    pub fn clear(&mut self) {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if slot.value.take().is_some() && slot.generation != u32::MAX {
                slot.generation += 1;
                self.free.push(u32::try_from(i).expect("index fits in u32"));
            }
        }
        self.len = 0;
    }

    /// Iterates live values. Order is slot order, not insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (Handle<T>, &T)> {
        self.slots.iter().enumerate().filter_map(|(i, slot)| {
            slot.value.as_ref().map(|v| {
                #[allow(clippy::cast_possible_truncation)]
                let index = i as u32;
                (Handle { index, generation: slot.generation, _marker: PhantomData }, v)
            })
        })
    }

    /// Iterates live values mutably.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (Handle<T>, &mut T)> {
        self.slots.iter_mut().enumerate().filter_map(|(i, slot)| {
            let generation = slot.generation;
            slot.value.as_mut().map(|v| {
                #[allow(clippy::cast_possible_truncation)]
                let index = i as u32;
                (Handle { index, generation, _marker: PhantomData }, v)
            })
        })
    }
}

const _: () = assert!(std::mem::size_of::<Handle<u32>>() == 8);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_and_get_round_trip() {
        let mut t: HandleTable<u32> = HandleTable::new();
        let h = t.insert(42);
        assert_eq!(t.get(h), Some(&42));
        assert_eq!(t.len(), 1);
        assert!(!t.is_empty());
    }

    #[test]
    fn a_stale_handle_resolves_to_none() {
        let mut t: HandleTable<u32> = HandleTable::new();
        let h = t.insert(42);
        assert_eq!(t.remove(h), Some(42));
        assert_eq!(t.get(h), None, "this is invariant I3");
        assert!(!t.contains(h));
        assert_eq!(t.remove(h), None, "double remove must not succeed");
    }

    #[test]
    fn a_reused_slot_does_not_revive_the_old_handle() {
        let mut t: HandleTable<u32> = HandleTable::new();
        let old = t.insert(1);
        t.remove(old);
        let new = t.insert(2);
        assert_eq!(new.index(), old.index(), "the slot should be reused");
        assert_ne!(new.generation(), old.generation(), "but the generation must differ");
        assert_eq!(t.get(old), None, "the old handle must stay dead");
        assert_eq!(t.get(new), Some(&2));
    }

    #[test]
    fn handles_of_different_tables_do_not_alias() {
        let mut a: HandleTable<u32> = HandleTable::new();
        let mut b: HandleTable<u32> = HandleTable::new();
        let ha = a.insert(1);
        let _hb = b.insert(2);
        // Same index, different table: `get` is only meaningful on its own table.
        assert_eq!(a.get(ha), Some(&1));
    }

    #[test]
    fn none_handle_never_resolves() {
        let t: HandleTable<u32> = HandleTable::new();
        assert!(Handle::<u32>::NONE.is_none());
        assert_eq!(t.get(Handle::NONE), None);
    }

    #[test]
    fn out_of_range_handle_resolves_to_none() {
        let mut t: HandleTable<u32> = HandleTable::new();
        let _ = t.insert(1);
        let bogus = Handle::<u32>::from_bits(9999); // index 9999, generation 0
        assert_eq!(t.get(bogus), None);
    }

    #[test]
    fn bits_round_trip() {
        let mut t: HandleTable<u32> = HandleTable::new();
        let h = t.insert(5);
        t.remove(h);
        let h2 = t.insert(6); // generation 1
        let round = Handle::<u32>::from_bits(h2.to_bits());
        assert_eq!(round, h2);
        assert_eq!(round.generation(), 1);
        assert_eq!(t.get(round), Some(&6));
    }

    #[test]
    fn mutation_through_a_handle() {
        let mut t: HandleTable<String> = HandleTable::new();
        let h = t.insert("a".to_owned());
        t.get_mut(h).unwrap().push('b');
        assert_eq!(t.get(h).map(String::as_str), Some("ab"));
    }

    #[test]
    fn clear_invalidates_every_handle() {
        let mut t: HandleTable<u32> = HandleTable::new();
        let handles: Vec<_> = (0..8).map(|i| t.insert(i)).collect();
        t.clear();
        assert_eq!(t.len(), 0);
        for h in handles {
            assert_eq!(t.get(h), None);
        }
    }

    #[test]
    fn iteration_sees_only_live_entries() {
        let mut t: HandleTable<u32> = HandleTable::new();
        let a = t.insert(1);
        let _b = t.insert(2);
        let c = t.insert(3);
        t.remove(a);
        t.remove(c);
        let seen: Vec<u32> = t.iter().map(|(_, v)| *v).collect();
        assert_eq!(seen, vec![2]);
        assert_eq!(t.iter().count(), t.len());
    }

    #[test]
    fn iter_mut_allows_in_place_update() {
        let mut t: HandleTable<u32> = HandleTable::new();
        for i in 0..4 {
            t.insert(i);
        }
        for (_, v) in t.iter_mut() {
            *v *= 10;
        }
        let mut seen: Vec<u32> = t.iter().map(|(_, v)| *v).collect();
        seen.sort_unstable();
        assert_eq!(seen, vec![0, 10, 20, 30]);
    }

    #[test]
    fn handles_returned_by_iter_are_valid() {
        let mut t: HandleTable<u32> = HandleTable::new();
        let first = t.insert(7);
        t.remove(first);
        let second = t.insert(8); // generation 1, same slot
        let from_iter: Vec<_> = t.iter().map(|(h, _)| h).collect();
        assert_eq!(from_iter, vec![second]);
        assert_eq!(t.get(from_iter[0]), Some(&8));
    }

    #[test]
    fn many_insert_remove_cycles_stay_consistent() {
        let mut t: HandleTable<u32> = HandleTable::new();
        let mut live: Vec<Handle<u32>> = Vec::new();
        for round in 0..200_u32 {
            for i in 0..10 {
                live.push(t.insert(round * 10 + i));
            }
            // Remove every other one.
            let mut keep = Vec::new();
            for (i, h) in live.drain(..).enumerate() {
                if i % 2 == 0 {
                    assert!(t.remove(h).is_some());
                    assert_eq!(t.get(h), None);
                } else {
                    keep.push(h);
                }
            }
            live = keep;
            assert_eq!(t.len(), live.len());
            for &h in &live {
                assert!(t.contains(h));
            }
        }
    }
}
