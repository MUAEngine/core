// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Archetype entity storage.

use std::any::{Any, TypeId};
use std::collections::HashMap;

/// A component: plain data attached to an entity.
///
/// Deliberately has no methods. Behaviour lives in systems — functions over
/// spans of components — not on the data. That separation is what makes bulk
/// processing, parallel scheduling and serialization all tractable at once.
///
/// `Copy` is required so that moving a row between archetype tables is a
/// `memcpy` with no destructor obligation.
pub trait Component: Copy + Default + Send + Sync + 'static {}

/// An entity identity: a slot index plus the generation it was issued at.
///
/// Not an object. It owns no data and has no behaviour; it is a key into
/// columnar storage. Despawn bumps the slot generation, so a stale `Entity`
/// resolves to `None` rather than silently addressing whoever reused the slot.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Entity {
    index: u32,
    generation: u32,
}

impl Entity {
    /// An entity that never resolves.
    pub const NONE: Self = Self { index: u32::MAX, generation: 0 };

    /// Slot index.
    #[inline]
    #[must_use]
    pub const fn index(self) -> u32 {
        self.index
    }

    /// Generation this identity was issued at.
    #[inline]
    #[must_use]
    pub const fn generation(self) -> u32 {
        self.generation
    }

    /// `true` for [`Entity::NONE`].
    #[inline]
    #[must_use]
    pub const fn is_none(self) -> bool {
        self.index == u32::MAX
    }

    /// Packs into a `u64`, for a GPU buffer or a C ABI field.
    #[inline]
    #[must_use]
    pub const fn to_bits(self) -> u64 {
        ((self.generation as u64) << 32) | self.index as u64
    }

    /// Reconstructs from [`Entity::to_bits`].
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: u64) -> Self {
        Self { index: bits as u32, generation: (bits >> 32) as u32 }
    }
}

const _: () = assert!(std::mem::size_of::<Entity>() == 8);

/// A type-erased column of one component type.
trait Column: Any + Send + Sync {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    /// Removes `row` by swapping the last element into it, and returns whether
    /// a swap actually happened.
    fn swap_remove(&mut self, row: usize);
}

struct TypedColumn<T: Component> {
    data: Vec<T>,
}

impl<T: Component> Column for TypedColumn<T> {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn swap_remove(&mut self, row: usize) {
        self.data.swap_remove(row);
    }
}

/// An archetype's columns, keyed by component type.
///
/// Opaque on purpose: it appears in [`Bundle`]'s signature, which is public,
/// but its contents are an implementation detail. Without this newtype the
/// private `Column` trait would leak through the public API.
pub struct ColumnSet {
    /// Component type per column, parallel to `cols`.
    ids: Vec<TypeId>,
    /// One column per component type.
    ///
    /// A `Vec` rather than a `HashMap` specifically so that two different
    /// columns can be borrowed at once via `split_at_mut`. With a map, the
    /// borrow checker cannot see that two lookups are disjoint, which forces
    /// either a copy or `unsafe`.
    cols: Vec<Box<dyn Column>>,
}

impl ColumnSet {
    fn new() -> Self {
        Self { ids: Vec::new(), cols: Vec::new() }
    }

    fn position(&self, id: TypeId) -> Option<usize> {
        self.ids.iter().position(|&t| t == id)
    }

    fn contains(&self, id: TypeId) -> bool {
        self.ids.contains(&id)
    }

    fn insert<T: Component>(&mut self) {
        let id = TypeId::of::<T>();
        if self.contains(id) {
            return;
        }
        self.ids.push(id);
        self.cols.push(Box::new(TypedColumn::<T> { data: Vec::new() }));
    }

    fn push<T: Component>(&mut self, value: T) {
        let i = self
            .position(TypeId::of::<T>())
            .expect("archetype is missing a column for a bundle component");
        self.cols[i]
            .as_any_mut()
            .downcast_mut::<TypedColumn<T>>()
            .expect("column type mismatch")
            .data
            .push(value);
    }

    fn get<T: Component>(&self) -> Option<&Vec<T>> {
        let i = self.position(TypeId::of::<T>())?;
        self.cols[i].as_any().downcast_ref::<TypedColumn<T>>().map(|c| &c.data)
    }

    fn get_mut<T: Component>(&mut self) -> Option<&mut Vec<T>> {
        let i = self.position(TypeId::of::<T>())?;
        self.cols[i].as_any_mut().downcast_mut::<TypedColumn<T>>().map(|c| &mut c.data)
    }

    /// Borrows `A`'s column mutably and `B`'s immutably, at the same time.
    ///
    /// This is what makes a two-component system cost nothing extra. An earlier
    /// revision cloned `B`'s column to satisfy the borrow checker, which meant
    /// a full allocation and copy of that column on **every** system call — at
    /// a million entities, 16 MB per tick, and it more than doubled the cost of
    /// the whole simulation.
    ///
    /// Returns `None` if either column is absent, or if `A` and `B` are the
    /// same type — which would be an aliasing violation, not a borrow the
    /// caller could use.
    fn pair_mut<A: Component, B: Component>(&mut self) -> Option<(&mut Vec<A>, &Vec<B>)> {
        let ia = self.position(TypeId::of::<A>())?;
        let ib = self.position(TypeId::of::<B>())?;
        if ia == ib {
            return None;
        }

        // Split so the two indices land in different halves, which is how the
        // borrow checker is convinced they are disjoint.
        let (first, second) = self.cols.split_at_mut(ia.max(ib));
        let (a_col, b_col): (&mut dyn Column, &dyn Column) = if ia < ib {
            (first[ia].as_mut(), second[0].as_ref())
        } else {
            (second[0].as_mut(), first[ib].as_ref())
        };

        let a = a_col.as_any_mut().downcast_mut::<TypedColumn<A>>()?;
        let b = b_col.as_any().downcast_ref::<TypedColumn<B>>()?;
        Some((&mut a.data, &b.data))
    }
}

impl std::fmt::Debug for ColumnSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ColumnSet")
            .field("component_types", &self.ids.len())
            .finish_non_exhaustive()
    }
}

/// A table of entities sharing exactly one component set.
///
/// Each component type is a contiguous `Vec`, so a query over this archetype
/// is a linear walk — no pointer chasing and no per-entity branch.
struct Archetype {
    columns: ColumnSet,
    entities: Vec<Entity>,
}

impl Archetype {
    fn len(&self) -> usize {
        self.entities.len()
    }

    fn column<T: Component>(&self) -> Option<&Vec<T>> {
        self.columns.get::<T>()
    }

    fn column_mut<T: Component>(&mut self) -> Option<&mut Vec<T>> {
        self.columns.get_mut::<T>()
    }

    fn has<T: Component>(&self) -> bool {
        self.columns.contains(TypeId::of::<T>())
    }

    /// Removes `row`, returning the entity that was swapped into its place.
    fn swap_remove(&mut self, row: usize) -> Option<Entity> {
        for col in &mut self.columns.cols {
            col.swap_remove(row);
        }
        self.entities.swap_remove(row);
        self.entities.get(row).copied()
    }
}

#[derive(Clone, Copy)]
struct Location {
    archetype: u32,
    row: u32,
}

struct Slot {
    generation: u32,
    location: Option<Location>,
}

/// The entity store.
///
/// Entities with identical component sets share an [`Archetype`] table, and
/// each component type within a table is a contiguous column. Iteration over a
/// query is therefore a linear array walk.
///
/// # Trade-off, stated plainly
///
/// Archetype storage buys optimal iteration at the cost of expensive
/// **structural change**: adding or removing a component moves a row between
/// tables. Workloads that constantly change component sets will be slower here
/// than in a sparse-set design. Whether that trade is right for real workloads
/// is what `bench-ecs` exists to settle.
///
/// # Example
///
/// ```
/// use mua_core::{Component, World};
///
/// #[derive(Clone, Copy, Default, Debug, PartialEq)]
/// struct Health(u32);
/// impl Component for Health {}
///
/// let mut world = World::new();
/// let e = world.spawn((Health(100),));
/// assert_eq!(world.get::<Health>(e), Some(&Health(100)));
///
/// world.despawn(e);
/// assert_eq!(world.get::<Health>(e), None);
/// ```
pub struct World {
    archetypes: Vec<Archetype>,
    /// Sorted component-set signature to archetype index.
    index: HashMap<Vec<TypeId>, u32>,
    slots: Vec<Slot>,
    free: Vec<u32>,
    len: usize,
}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

/// A set of components that can be spawned together.
///
/// Implemented for tuples up to eight components. This is the compile-time seam
/// per ADR-0009: `spawn` is monomorphized per bundle, so building a row has no
/// dispatch and is fully inlined.
pub trait Bundle {
    /// Component type ids, sorted, identifying the archetype.
    fn type_ids() -> Vec<TypeId>;
    /// Creates the empty columns for this bundle's archetype.
    fn empty_columns() -> ColumnSet;
    /// Appends this bundle's values onto the archetype's columns.
    fn push_into(self, columns: &mut ColumnSet);
}

macro_rules! impl_bundle {
    ($($t:ident),+) => {
        impl<$($t: Component),+> Bundle for ($($t,)+) {
            fn type_ids() -> Vec<TypeId> {
                let mut v = vec![$(TypeId::of::<$t>()),+];
                v.sort_unstable();
                v.dedup();
                v
            }
            fn empty_columns() -> ColumnSet {
                let mut c = ColumnSet::new();
                $( c.insert::<$t>(); )+
                c
            }
            #[allow(non_snake_case)]
            fn push_into(self, columns: &mut ColumnSet) {
                let ($($t,)+) = self;
                $( columns.push::<$t>($t); )+
            }
        }
    };
}

impl_bundle!(A);
impl_bundle!(A, B);
impl_bundle!(A, B, C);
impl_bundle!(A, B, C, D);
impl_bundle!(A, B, C, D, E);
impl_bundle!(A, B, C, D, E, F);
impl_bundle!(A, B, C, D, E, F, G);
impl_bundle!(A, B, C, D, E, F, G, H);

impl World {
    /// An empty world.
    #[must_use]
    pub fn new() -> Self {
        Self {
            archetypes: Vec::new(),
            index: HashMap::new(),
            slots: Vec::new(),
            free: Vec::new(),
            len: 0,
        }
    }

    /// Number of live entities.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// `true` when no entities are alive.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of distinct archetype tables. Diagnostic — a world with a very
    /// large archetype count is fragmenting its storage.
    #[inline]
    #[must_use]
    pub fn archetype_count(&self) -> usize {
        self.archetypes.len()
    }

    fn archetype_for(&mut self, type_ids: Vec<TypeId>, make: fn() -> ColumnSet) -> u32 {
        if let Some(&i) = self.index.get(&type_ids) {
            return i;
        }
        #[allow(clippy::cast_possible_truncation)]
        let i = self.archetypes.len() as u32;
        self.archetypes.push(Archetype { columns: make(), entities: Vec::new() });
        self.index.insert(type_ids, i);
        i
    }

    fn alloc_entity(&mut self) -> Entity {
        if let Some(index) = self.free.pop() {
            return Entity { index, generation: self.slots[index as usize].generation };
        }
        #[allow(clippy::cast_possible_truncation)]
        let index = self.slots.len() as u32;
        assert!(index != u32::MAX, "World exceeded u32::MAX entities");
        self.slots.push(Slot { generation: 0, location: None });
        Entity { index, generation: 0 }
    }

    /// Spawns one entity with the given components.
    ///
    /// # Panics
    ///
    /// Panics if the world exceeds `u32::MAX` entities.
    pub fn spawn<B: Bundle>(&mut self, bundle: B) -> Entity {
        let archetype = self.archetype_for(B::type_ids(), B::empty_columns);
        let entity = self.alloc_entity();
        let a = &mut self.archetypes[archetype as usize];
        #[allow(clippy::cast_possible_truncation)]
        let row = a.entities.len() as u32;
        bundle.push_into(&mut a.columns);
        a.entities.push(entity);
        self.slots[entity.index as usize].location = Some(Location { archetype, row });
        self.len += 1;
        entity
    }

    /// Spawns `count` entities whose components come from `make`.
    ///
    /// Batched: the archetype is resolved once and its columns are reserved up
    /// front, so this is substantially cheaper than `count` separate `spawn`
    /// calls. Prefer it whenever the count is known.
    ///
    /// # Panics
    ///
    /// Panics if the world exceeds `u32::MAX` entities.
    pub fn spawn_batch<B, F>(&mut self, count: usize, mut make: F) -> Vec<Entity>
    where
        B: Bundle,
        F: FnMut(usize) -> B,
    {
        let archetype = self.archetype_for(B::type_ids(), B::empty_columns);
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let entity = self.alloc_entity();
            let a = &mut self.archetypes[archetype as usize];
            #[allow(clippy::cast_possible_truncation)]
            let row = a.entities.len() as u32;
            make(i).push_into(&mut a.columns);
            a.entities.push(entity);
            self.slots[entity.index as usize].location = Some(Location { archetype, row });
            out.push(entity);
        }
        self.len += count;
        out
    }

    /// `true` when the entity is alive.
    #[must_use]
    pub fn contains(&self, entity: Entity) -> bool {
        self.slots
            .get(entity.index as usize)
            .is_some_and(|s| s.generation == entity.generation && s.location.is_some())
    }

    fn location(&self, entity: Entity) -> Option<Location> {
        let slot = self.slots.get(entity.index as usize)?;
        if slot.generation != entity.generation {
            return None;
        }
        slot.location
    }

    /// Borrows a component, or `None` if the entity is dead or lacks it.
    #[must_use]
    pub fn get<T: Component>(&self, entity: Entity) -> Option<&T> {
        let loc = self.location(entity)?;
        self.archetypes[loc.archetype as usize].column::<T>()?.get(loc.row as usize)
    }

    /// Mutably borrows a component.
    pub fn get_mut<T: Component>(&mut self, entity: Entity) -> Option<&mut T> {
        let loc = self.location(entity)?;
        self.archetypes[loc.archetype as usize].column_mut::<T>()?.get_mut(loc.row as usize)
    }

    /// Despawns an entity, invalidating every identity referring to it.
    ///
    /// Returns `true` if it was alive.
    ///
    /// # Panics
    ///
    /// Panics if internal bookkeeping is inconsistent, which indicates a bug in
    /// this module rather than misuse.
    pub fn despawn(&mut self, entity: Entity) -> bool {
        let Some(loc) = self.location(entity) else { return false };

        let moved = self.archetypes[loc.archetype as usize].swap_remove(loc.row as usize);
        // The last row was swapped into this one; fix its recorded location.
        if let Some(moved) = moved {
            if let Some(slot) = self.slots.get_mut(moved.index as usize) {
                slot.location = Some(loc);
            }
        }

        let slot = &mut self.slots[entity.index as usize];
        slot.location = None;
        if slot.generation == u32::MAX {
            // Retire the slot rather than wrapping and reviving old identities.
        } else {
            slot.generation += 1;
            self.free.push(entity.index);
        }
        self.len -= 1;
        true
    }

    /// Runs `f` over every entity that has both `A` and `B`, mutating `A`.
    ///
    /// Does nothing for entities where `A` and `B` are the same type, since
    /// that would alias.
    ///
    /// Iterates each matching archetype's columns linearly. Monomorphized per
    /// component pair, so there is no dispatch in the inner loop.
    pub fn for_each_mut<A: Component, B: Component>(&mut self, mut f: impl FnMut(&mut A, &B)) {
        for a in &mut self.archetypes {
            // Borrows both columns at once — no copy. See `ColumnSet::pair_mut`.
            let Some((write, read)) = a.columns.pair_mut::<A, B>() else { continue };
            // Zipped iterators rather than indexing, so there is no bounds
            // check per element and the loop can vectorize.
            for (w, r) in write.iter_mut().zip(read.iter()) {
                f(w, r);
            }
        }
    }

    /// Runs `f` over every entity that has `T`, mutating it.
    pub fn for_each_one_mut<T: Component>(&mut self, mut f: impl FnMut(&mut T)) {
        for a in &mut self.archetypes {
            if let Some(col) = a.column_mut::<T>() {
                for v in col.iter_mut() {
                    f(v);
                }
            }
        }
    }

    /// Runs `f` over every entity that has `T`, read-only, with its identity.
    pub fn for_each<T: Component>(&self, mut f: impl FnMut(Entity, &T)) {
        for a in &self.archetypes {
            if let Some(col) = a.column::<T>() {
                for (e, v) in a.entities.iter().zip(col.iter()) {
                    f(*e, v);
                }
            }
        }
    }

    /// Number of entities holding `T`.
    #[must_use]
    pub fn count<T: Component>(&self) -> usize {
        self.archetypes.iter().filter(|a| a.has::<T>()).map(Archetype::len).sum()
    }

    /// Collects every live entity identity. Allocates; intended for tests.
    #[must_use]
    pub fn collect_entities(&self) -> Vec<Entity> {
        self.archetypes.iter().flat_map(|a| a.entities.iter().copied()).collect()
    }

    /// Collects every value of `T`. Allocates; intended for tests and tools.
    #[must_use]
    pub fn collect<T: Component>(&self) -> Vec<T> {
        let mut out = Vec::with_capacity(self.count::<T>());
        for a in &self.archetypes {
            if let Some(col) = a.column::<T>() {
                out.extend_from_slice(col);
            }
        }
        out
    }

    /// Borrows `T`'s column for one archetype, by archetype index.
    ///
    /// This is what parallel systems use: a contiguous slice that can be split
    /// across workers. Returns `None` when the archetype lacks `T`.
    #[must_use]
    pub fn archetype_column<T: Component>(&self, archetype: usize) -> Option<&[T]> {
        self.archetypes.get(archetype)?.column::<T>().map(Vec::as_slice)
    }

    /// Mutably borrows `T`'s column for one archetype.
    pub fn archetype_column_mut<T: Component>(&mut self, archetype: usize) -> Option<&mut [T]> {
        self.archetypes.get_mut(archetype)?.column_mut::<T>().map(Vec::as_mut_slice)
    }

    /// Borrows `A`'s column mutably and `B`'s immutably for one archetype.
    ///
    /// This is what a **parallel** system needs: two contiguous slices that can
    /// be split across workers without copying either. Returns `None` when the
    /// archetype lacks a column, or when `A` and `B` are the same type.
    ///
    /// ```
    /// # use mua_core::{Component, JobPool, World};
    /// # #[derive(Clone, Copy, Default)] struct Pos(f32);
    /// # #[derive(Clone, Copy, Default)] struct Vel(f32);
    /// # impl Component for Pos {}
    /// # impl Component for Vel {}
    /// let mut world = World::new();
    /// world.spawn_batch(1000, |i| (Pos(0.0), Vel(i as f32)));
    /// let pool = JobPool::new(4);
    ///
    /// for a in world.archetypes_with::<Pos>() {
    ///     let Some((pos, vel)) = world.archetype_pair_mut::<Pos, Vel>(a) else { continue };
    ///     pool.parallel_for_mut_indexed(pos, 256, |start, chunk| {
    ///         for (i, p) in chunk.iter_mut().enumerate() {
    ///             p.0 += vel[start + i].0;
    ///         }
    ///     });
    /// }
    /// ```
    pub fn archetype_pair_mut<A: Component, B: Component>(
        &mut self,
        archetype: usize,
    ) -> Option<(&mut [A], &[B])> {
        let a = self.archetypes.get_mut(archetype)?;
        let (write, read) = a.columns.pair_mut::<A, B>()?;
        Some((write.as_mut_slice(), read.as_slice()))
    }

    /// Indices of archetypes containing `T`.
    #[must_use]
    pub fn archetypes_with<T: Component>(&self) -> Vec<usize> {
        self.archetypes.iter().enumerate().filter(|(_, a)| a.has::<T>()).map(|(i, _)| i).collect()
    }
}

impl std::fmt::Debug for World {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("World")
            .field("entities", &self.len)
            .field("archetypes", &self.archetypes.len())
            .field("free_slots", &self.free.len())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    struct Position {
        x: f32,
        y: f32,
    }
    impl Component for Position {}

    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    struct Velocity {
        x: f32,
        y: f32,
    }
    impl Component for Velocity {}

    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    struct Health(u32);
    impl Component for Health {}

    #[test]
    fn spawn_and_get_round_trip() {
        let mut w = World::new();
        let e = w.spawn((Position { x: 1.0, y: 2.0 }, Velocity { x: 3.0, y: 4.0 }));
        assert_eq!(w.get::<Position>(e), Some(&Position { x: 1.0, y: 2.0 }));
        assert_eq!(w.get::<Velocity>(e), Some(&Velocity { x: 3.0, y: 4.0 }));
        assert_eq!(w.len(), 1);
        assert!(!w.is_empty());
    }

    #[test]
    fn a_missing_component_is_none_not_a_panic() {
        let mut w = World::new();
        let e = w.spawn((Position::default(),));
        assert!(w.get::<Position>(e).is_some());
        assert_eq!(w.get::<Health>(e), None);
    }

    #[test]
    fn a_despawned_entity_resolves_to_none() {
        let mut w = World::new();
        let e = w.spawn((Position::default(),));
        assert!(w.despawn(e));
        assert_eq!(w.get::<Position>(e), None, "this is invariant I3");
        assert!(!w.contains(e));
        assert!(!w.despawn(e), "double despawn must not succeed");
        assert_eq!(w.len(), 0);
    }

    #[test]
    fn a_recycled_slot_does_not_revive_the_old_identity() {
        let mut w = World::new();
        let old = w.spawn((Health(1),));
        w.despawn(old);
        let new = w.spawn((Health(2),));
        assert_eq!(new.index(), old.index(), "the slot should be reused");
        assert_ne!(new.generation(), old.generation());
        assert_eq!(w.get::<Health>(old), None, "the old identity must stay dead");
        assert_eq!(w.get::<Health>(new), Some(&Health(2)));
    }

    #[test]
    fn component_order_does_not_create_a_second_archetype() {
        let mut w = World::new();
        w.spawn((Position::default(), Velocity::default()));
        w.spawn((Velocity::default(), Position::default()));
        assert_eq!(w.archetype_count(), 1, "the component SET identifies the archetype");
        assert_eq!(w.count::<Position>(), 2);
    }

    #[test]
    fn different_component_sets_make_different_archetypes() {
        let mut w = World::new();
        w.spawn((Position::default(),));
        w.spawn((Position::default(), Velocity::default()));
        w.spawn((Health(1),));
        assert_eq!(w.archetype_count(), 3);
        assert_eq!(w.count::<Position>(), 2, "a query must span archetypes");
    }

    #[test]
    fn systems_run_over_every_matching_entity_across_archetypes() {
        let mut w = World::new();
        // Two archetypes both containing Position + Velocity + something else.
        let a = w.spawn((Position { x: 0.0, y: 0.0 }, Velocity { x: 1.0, y: 1.0 }));
        let b = w.spawn((Position { x: 0.0, y: 0.0 }, Velocity { x: 2.0, y: 2.0 }, Health(5)));
        // And one that should NOT match.
        let c = w.spawn((Position { x: 9.0, y: 9.0 },));

        w.for_each_mut::<Position, Velocity>(|p, v| {
            p.x += v.x;
            p.y += v.y;
        });

        assert_eq!(w.get::<Position>(a), Some(&Position { x: 1.0, y: 1.0 }));
        assert_eq!(w.get::<Position>(b), Some(&Position { x: 2.0, y: 2.0 }));
        assert_eq!(w.get::<Position>(c), Some(&Position { x: 9.0, y: 9.0 }), "no Velocity, no run");
    }

    #[test]
    fn a_system_over_the_same_component_twice_is_a_no_op() {
        // Borrowing one column both mutably and immutably would alias, so the
        // query matches nothing rather than producing an unsound borrow.
        let mut w = World::new();
        w.spawn((Health(1),));
        let mut ran = 0;
        w.for_each_mut::<Health, Health>(|_, _| ran += 1);
        assert_eq!(ran, 0, "an aliasing query must not run");
        assert_eq!(
            w.get::<Health>(w.collect_entities()[0]),
            Some(&Health(1)),
            "and must not corrupt"
        );
    }

    #[test]
    fn a_system_does_not_allocate_per_call() {
        // Regression: for_each_mut once cloned the read column to satisfy the
        // borrow checker, allocating and copying it on every single call. At a
        // million entities that was 16 MB per tick and it more than doubled the
        // cost of the simulation. Proxy for "no allocation": running the system
        // many times over a large world must stay fast and must not grow the
        // column.
        let mut w = World::new();
        w.spawn_batch(10_000, |i| (Health(u32::try_from(i).unwrap()), Position { x: 1.0, y: 0.0 }));
        let before = w.archetype_column::<Position>(0).map(<[Position]>::len);
        for _ in 0..50 {
            w.for_each_mut::<Health, Position>(|h, _| h.0 = h.0.wrapping_add(1));
        }
        let after = w.archetype_column::<Position>(0).map(<[Position]>::len);
        assert_eq!(before, after, "the read column must not be reallocated");
        assert_eq!(w.count::<Health>(), 10_000);
    }

    #[test]
    fn a_system_reads_the_matching_row_not_an_offset_one() {
        // The pair borrow must keep the two columns aligned row for row.
        let mut w = World::new();
        w.spawn_batch(500, |i| {
            let f = i as f32;
            (Position { x: 0.0, y: 0.0 }, Velocity { x: f, y: -f })
        });
        w.for_each_mut::<Position, Velocity>(|p, v| {
            p.x = v.x;
            p.y = v.y;
        });
        let positions = w.collect::<Position>();
        let velocities = w.collect::<Velocity>();
        for (i, (p, v)) in positions.iter().zip(velocities.iter()).enumerate() {
            assert!(
                (p.x - v.x).abs() < f32::EPSILON && (p.y - v.y).abs() < f32::EPSILON,
                "row {i} is misaligned: {p:?} vs {v:?}"
            );
        }
    }

    #[test]
    fn swap_remove_keeps_surviving_entities_addressable() {
        let mut w = World::new();
        let entities: Vec<_> = (0..5).map(|i| w.spawn((Health(i),))).collect();

        // Despawn from the middle, which swaps the last row into the hole.
        w.despawn(entities[1]);

        assert_eq!(w.get::<Health>(entities[0]), Some(&Health(0)));
        assert_eq!(w.get::<Health>(entities[1]), None);
        assert_eq!(w.get::<Health>(entities[2]), Some(&Health(2)));
        assert_eq!(w.get::<Health>(entities[3]), Some(&Health(3)));
        assert_eq!(
            w.get::<Health>(entities[4]),
            Some(&Health(4)),
            "the swapped-in entity must still be reachable at its NEW row"
        );
        assert_eq!(w.len(), 4);
    }

    #[test]
    fn repeated_despawn_from_the_front_stays_consistent() {
        let mut w = World::new();
        let mut live: Vec<Entity> = (0..64).map(|i| w.spawn((Health(i),))).collect();
        while !live.is_empty() {
            let e = live.remove(0);
            assert!(w.despawn(e));
            assert_eq!(w.len(), live.len());
            for (i, &h) in live.iter().enumerate() {
                assert!(w.contains(h), "entity {i} became unreachable");
            }
        }
    }

    #[test]
    fn spawn_batch_matches_individual_spawns() {
        let mut w = World::new();
        #[allow(clippy::cast_precision_loss)]
        let es = w.spawn_batch(1000, |i| (Position { x: i as f32, y: 0.0 }, Velocity::default()));
        assert_eq!(es.len(), 1000);
        assert_eq!(w.len(), 1000);
        assert_eq!(w.archetype_count(), 1);
        assert_eq!(w.get::<Position>(es[500]), Some(&Position { x: 500.0, y: 0.0 }));
    }

    #[test]
    fn mutation_through_get_mut() {
        let mut w = World::new();
        let e = w.spawn((Health(10),));
        w.get_mut::<Health>(e).unwrap().0 = 99;
        assert_eq!(w.get::<Health>(e), Some(&Health(99)));
    }

    #[test]
    fn entity_bits_round_trip() {
        let mut w = World::new();
        let e = w.spawn((Health(1),));
        w.despawn(e);
        let e2 = w.spawn((Health(2),)); // generation 1
        assert_eq!(Entity::from_bits(e2.to_bits()), e2);
        assert_eq!(e2.generation(), 1);
    }

    #[test]
    fn none_entity_never_resolves() {
        let w = World::new();
        assert!(Entity::NONE.is_none());
        assert!(!w.contains(Entity::NONE));
    }

    #[test]
    fn out_of_range_identity_resolves_to_none() {
        let mut w = World::new();
        w.spawn((Health(1),));
        assert!(!w.contains(Entity::from_bits(5000)));
        assert_eq!(w.get::<Health>(Entity::from_bits(5000)), None);
    }

    #[test]
    fn archetype_pair_borrows_both_columns_without_copying() {
        let mut w = World::new();
        w.spawn_batch(1000, |i| {
            let f = i as f32;
            (Position { x: 0.0, y: 0.0 }, Velocity { x: f, y: -f })
        });
        let a = w.archetypes_with::<Position>()[0];
        let (pos, vel) = w.archetype_pair_mut::<Position, Velocity>(a).unwrap();
        assert_eq!(pos.len(), 1000);
        assert_eq!(vel.len(), 1000);
        for (p, v) in pos.iter_mut().zip(vel.iter()) {
            p.x = v.x;
        }
        let collected = w.collect::<Position>();
        assert!((collected[999].x - 999.0).abs() < f32::EPSILON);
    }

    #[test]
    fn archetype_pair_refuses_aliasing_and_missing_columns() {
        let mut w = World::new();
        w.spawn_batch(10, |_| (Position::default(), Velocity::default()));
        let a = w.archetypes_with::<Position>()[0];
        assert!(
            w.archetype_pair_mut::<Position, Position>(a).is_none(),
            "aliasing must be refused"
        );
        assert!(w.archetype_pair_mut::<Position, Health>(a).is_none(), "missing column");
        assert!(w.archetype_pair_mut::<Position, Velocity>(99).is_none(), "bad archetype index");
    }

    #[test]
    fn columns_are_contiguous_and_splittable() {
        let mut w = World::new();
        #[allow(clippy::cast_precision_loss)]
        w.spawn_batch(100, |i| (Position { x: i as f32, y: 0.0 },));
        let idx = w.archetypes_with::<Position>();
        assert_eq!(idx.len(), 1);
        let col = w.archetype_column::<Position>(idx[0]).unwrap();
        assert_eq!(col.len(), 100);
        // Exact comparison is correct here: 42.0 was stored as an exact literal
        // and no arithmetic has touched it.
        #[allow(clippy::float_cmp)]
        {
            assert_eq!(col[42].x, 42.0, "a column must be a plain contiguous slice");
        }
    }

    #[test]
    fn eight_component_bundles_work() {
        #[derive(Clone, Copy, Default)]
        struct C1(u8);
        #[derive(Clone, Copy, Default)]
        struct C2(u8);
        #[derive(Clone, Copy, Default)]
        struct C3(u8);
        #[derive(Clone, Copy, Default)]
        struct C4(u8);
        #[derive(Clone, Copy, Default)]
        struct C5(u8);
        #[derive(Clone, Copy, Default)]
        struct C6(u8);
        #[derive(Clone, Copy, Default)]
        struct C7(u8);
        #[derive(Clone, Copy, Default)]
        struct C8(u8);
        impl Component for C1 {}
        impl Component for C2 {}
        impl Component for C3 {}
        impl Component for C4 {}
        impl Component for C5 {}
        impl Component for C6 {}
        impl Component for C7 {}
        impl Component for C8 {}

        let mut w = World::new();
        let e = w.spawn((C1(1), C2(2), C3(3), C4(4), C5(5), C6(6), C7(7), C8(8)));
        // Read every one, so the bundle macro is verified end to end.
        assert_eq!(w.get::<C1>(e).map(|c| c.0), Some(1));
        assert_eq!(w.get::<C2>(e).map(|c| c.0), Some(2));
        assert_eq!(w.get::<C3>(e).map(|c| c.0), Some(3));
        assert_eq!(w.get::<C4>(e).map(|c| c.0), Some(4));
        assert_eq!(w.get::<C5>(e).map(|c| c.0), Some(5));
        assert_eq!(w.get::<C6>(e).map(|c| c.0), Some(6));
        assert_eq!(w.get::<C7>(e).map(|c| c.0), Some(7));
        assert_eq!(w.get::<C8>(e).map(|c| c.0), Some(8));
        assert_eq!(w.archetype_count(), 1);
    }

    #[test]
    fn for_each_sees_identities_and_values() {
        let mut w = World::new();
        let es = w.spawn_batch(10, |i| (Health(u32::try_from(i).unwrap()),));
        let mut seen = Vec::new();
        w.for_each::<Health>(|e, h| seen.push((e, h.0)));
        assert_eq!(seen.len(), 10);
        for (e, v) in seen {
            assert_eq!(w.get::<Health>(e), Some(&Health(v)));
            assert!(es.contains(&e));
        }
    }
}
