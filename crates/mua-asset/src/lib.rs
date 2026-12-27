// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Asset storage: loading, sharing, reloading and letting go.
//!
//! Importing a file is [`mua-assets`](https://github.com/MUAEngine/assets)'
//! job. This is what happens *after*: one copy of each asset however many
//! times it is asked for, a handle that keeps it alive, a record of what
//! depends on what, and a way to notice the file changed on disk and load it
//! again without restarting.
//!
//! # One store per type, not a type-erased registry
//!
//! [`Assets<T>`] is generic, and there is one per asset type rather than a
//! single registry holding `Box<dyn Any>`. The engine's dispatch rule
//! ([ADR-0009](https://github.com/MUAEngine/docs/blob/main/adr/0009-compile-time-polymorphism.md))
//! asks whether the implementation is known at compile time: a mesh store
//! holds meshes, so it is. Type erasure would buy a prettier `server.load()`
//! at the cost of a downcast on every access, for no gain the caller can see.
//!
//! # Handles are reference-counted, not indices
//!
//! A [`Handle<T>`] keeps its asset alive and is cheap to clone. A
//! [`WeakHandle<T>`] is a `Copy` index that does not — for a component in the
//! ECS, where a `Copy` field is worth more than an ownership claim, and where
//! the thing that owns the asset is a level or a system rather than each
//! entity.
//!
//! Dropping the last handle does **not** free the asset. [`Assets::collect`]
//! does, when it is called. Freeing at drop would make a brief gap between two
//! owners — the frame where a level unloads before the next one loads — into a
//! reload of everything they share.
//!
//! ```
//! use mua_asset::{Assets, Loader, LoadContext};
//! use mua_vfs::Vfs;
//!
//! struct Text;
//! impl Loader for Text {
//!     type Output = String;
//!     fn load(&self, bytes: &[u8], _: &mut LoadContext) -> Result<String, String> {
//!         String::from_utf8(bytes.to_vec()).map_err(|e| e.to_string())
//!     }
//! }
//!
//! let mut vfs = Vfs::new();
//! vfs.mount_memory("");
//! vfs.write("greeting.txt", b"hello".to_vec()).unwrap();
//!
//! let mut assets: Assets<String> = Assets::new();
//! let handle = assets.load(&vfs, &Text, "greeting.txt").unwrap();
//! assert_eq!(assets.get(&handle).map(String::as_str), Some("hello"));
//!
//! // Asking again gives the same asset, not a second copy.
//! let again = assets.load(&vfs, &Text, "greeting.txt").unwrap();
//! assert_eq!(assets.len(), 1);
//! # drop((handle, again));
//! ```

use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::Arc;

use mua_vfs::{Stamp, Vfs, VfsError};

/// Why loading failed.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AssetError {
    /// The file could not be read.
    Vfs(VfsError),
    /// The loader rejected the bytes.
    Decode {
        /// The path that was being loaded.
        path: String,
        /// What the loader said.
        detail: String,
    },
    /// A dependency could not be loaded.
    ///
    /// Carried separately so a failure reports the asset that was *asked* for
    /// as well as the one that actually failed, which is what a caller holding
    /// only the first path needs to make sense of it.
    Dependency {
        /// What was asked for.
        path: String,
        /// What it needed.
        dependency: String,
        /// Why that failed.
        detail: String,
    },
}

impl std::fmt::Display for AssetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Vfs(e) => write!(f, "{e}"),
            Self::Decode { path, detail } => write!(f, "'{path}' could not be loaded: {detail}"),
            Self::Dependency { path, dependency, detail } => {
                write!(f, "'{path}' needs '{dependency}', which failed: {detail}")
            }
        }
    }
}

impl std::error::Error for AssetError {}

impl From<VfsError> for AssetError {
    fn from(e: VfsError) -> Self {
        Self::Vfs(e)
    }
}

/// Turns bytes into an asset.
///
/// Implemented per format, outside this crate: that is what keeps the asset
/// system from knowing what a mesh or a texture is.
pub trait Loader {
    /// What this produces.
    type Output;

    /// Decodes `bytes`.
    ///
    /// Anything the asset refers to is declared through `context`, which is how
    /// a reload knows that changing a texture should reload the model using it.
    ///
    /// # Errors
    ///
    /// Returns a description of what was wrong with the bytes.
    fn load(&self, bytes: &[u8], context: &mut LoadContext) -> Result<Self::Output, String>;
}

/// What a loader is told, and what it can declare.
pub struct LoadContext {
    path: String,
    dependencies: Vec<String>,
}

impl LoadContext {
    /// The path being loaded.
    #[must_use]
    pub fn path(&self) -> &str {
        &self.path
    }

    /// The directory the asset came from, for resolving its own references.
    #[must_use]
    pub fn directory(&self) -> &str {
        mua_vfs::parent_of(&self.path)
    }

    /// Resolves a reference relative to this asset.
    #[must_use]
    pub fn relative(&self, reference: &str) -> String {
        mua_vfs::join_relative(&self.path, reference)
    }

    /// Declares that this asset depends on another file.
    ///
    /// The path is recorded as given, so declare it resolved — use
    /// [`LoadContext::relative`] first.
    pub fn depend(&mut self, path: impl Into<String>) {
        let path = path.into();
        if !self.dependencies.contains(&path) {
            self.dependencies.push(path);
        }
    }

    /// What has been declared so far.
    #[must_use]
    pub fn dependencies(&self) -> &[String] {
        &self.dependencies
    }
}

/// A reference-counted handle to an asset.
///
/// Cloning is cheap and keeps the asset alive. Dropping the last one makes the
/// asset *collectable*, not collected — see [`Assets::collect`].
pub struct Handle<T> {
    index: u32,
    generation: u32,
    /// The reference count, shared with the slot. The `Arc` itself is the
    /// count; there is no separate integer to keep in step with it.
    alive: Arc<()>,
    marker: PhantomData<fn() -> T>,
}

impl<T> Handle<T> {
    /// A handle that does not keep the asset alive.
    #[must_use]
    pub fn weak(&self) -> WeakHandle<T> {
        WeakHandle { index: self.index, generation: self.generation, marker: PhantomData }
    }

    /// How many handles share this asset, including this one.
    #[must_use]
    pub fn reference_count(&self) -> usize {
        // One of the `Arc`'s owners is the slot itself.
        Arc::strong_count(&self.alive) - 1
    }
}

impl<T> Clone for Handle<T> {
    fn clone(&self) -> Self {
        Self {
            index: self.index,
            generation: self.generation,
            alive: Arc::clone(&self.alive),
            marker: PhantomData,
        }
    }
}

impl<T> std::fmt::Debug for Handle<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Handle({}.{})", self.index, self.generation)
    }
}

impl<T> PartialEq for Handle<T> {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.generation == other.generation
    }
}

impl<T> Eq for Handle<T> {}

/// A handle that does not keep its asset alive.
///
/// `Copy`, so it can sit in a component without making every entity an owner.
/// Generational, like every other handle in the engine: after the asset is
/// collected, this resolves to `None` rather than to whoever reused the slot.
pub struct WeakHandle<T> {
    index: u32,
    generation: u32,
    marker: PhantomData<fn() -> T>,
}

impl<T> Clone for WeakHandle<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for WeakHandle<T> {}

impl<T> std::fmt::Debug for WeakHandle<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "WeakHandle({}.{})", self.index, self.generation)
    }
}

impl<T> PartialEq for WeakHandle<T> {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.generation == other.generation
    }
}

impl<T> Eq for WeakHandle<T> {}

impl<T> std::hash::Hash for WeakHandle<T> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.index.hash(state);
        self.generation.hash(state);
    }
}

struct Slot<T> {
    value: Option<T>,
    generation: u32,
    alive: Arc<()>,
    /// Where it came from, for reloading. `None` for an asset inserted
    /// directly rather than loaded.
    path: Option<String>,
    /// The stamp when it was loaded.
    stamp: Option<Stamp>,
    /// Files this asset reads besides its own.
    dependencies: Vec<String>,
    /// Stamps of those files when it was loaded.
    dependency_stamps: Vec<Option<Stamp>>,
}

/// What a reload did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reloaded {
    /// The asset's path.
    pub path: String,
    /// `Some` when the reload failed, in which case the **old asset is still
    /// in place**.
    pub error: Option<String>,
    /// Which file changed — the asset itself, or one of its dependencies.
    pub trigger: String,
}

/// Storage for every asset of one type.
pub struct Assets<T> {
    slots: Vec<Slot<T>>,
    free: Vec<u32>,
    by_path: HashMap<String, u32>,
    loaded: usize,
}

impl<T> Default for Assets<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Assets<T> {
    /// An empty store.
    #[must_use]
    pub fn new() -> Self {
        Self { slots: Vec::new(), free: Vec::new(), by_path: HashMap::new(), loaded: 0 }
    }

    /// How many assets are held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.loaded
    }

    /// `true` when nothing is held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.loaded == 0
    }

    /// Adds an asset that did not come from a file.
    ///
    /// For generated content — a procedural mesh, a solid-colour fallback
    /// texture — which the rest of the system should be able to hold a handle
    /// to without pretending it has a path.
    pub fn insert(&mut self, value: T) -> Handle<T> {
        let slot = Slot {
            value: Some(value),
            generation: 0,
            alive: Arc::new(()),
            path: None,
            stamp: None,
            dependencies: Vec::new(),
            dependency_stamps: Vec::new(),
        };
        self.push(slot)
    }

    fn push(&mut self, mut slot: Slot<T>) -> Handle<T> {
        self.loaded += 1;
        if let Some(index) = self.free.pop() {
            let existing = &mut self.slots[index as usize];
            slot.generation = existing.generation;
            let alive = Arc::clone(&slot.alive);
            *existing = slot;
            return Handle { index, generation: existing.generation, alive, marker: PhantomData };
        }
        let index = u32::try_from(self.slots.len()).expect("more than 4 billion assets");
        let alive = Arc::clone(&slot.alive);
        let generation = slot.generation;
        self.slots.push(slot);
        Handle { index, generation, alive, marker: PhantomData }
    }

    /// Borrows an asset.
    #[must_use]
    pub fn get(&self, handle: &Handle<T>) -> Option<&T> {
        self.slot(handle.index, handle.generation)?.value.as_ref()
    }

    /// Borrows an asset through a weak handle, which may have outlived it.
    #[must_use]
    pub fn get_weak(&self, handle: WeakHandle<T>) -> Option<&T> {
        self.slot(handle.index, handle.generation)?.value.as_ref()
    }

    /// Mutably borrows an asset.
    pub fn get_mut(&mut self, handle: &Handle<T>) -> Option<&mut T> {
        let (index, generation) = (handle.index, handle.generation);
        let slot = self.slots.get_mut(index as usize)?;
        if slot.generation == generation {
            slot.value.as_mut()
        } else {
            None
        }
    }

    fn slot(&self, index: u32, generation: u32) -> Option<&Slot<T>> {
        let slot = self.slots.get(index as usize)?;
        if slot.generation == generation {
            Some(slot)
        } else {
            None
        }
    }

    /// The path an asset was loaded from, if it was.
    #[must_use]
    pub fn path_of(&self, handle: &Handle<T>) -> Option<&str> {
        self.slot(handle.index, handle.generation)?.path.as_deref()
    }

    /// The handle for an already-loaded path.
    #[must_use]
    pub fn handle_for(&self, path: &str) -> Option<Handle<T>> {
        let index = *self.by_path.get(path)?;
        let slot = self.slots.get(index as usize)?;
        slot.value.as_ref()?;
        Some(Handle {
            index,
            generation: slot.generation,
            alive: Arc::clone(&slot.alive),
            marker: PhantomData,
        })
    }

    /// Loads an asset, or returns the handle to one already loaded.
    ///
    /// # Errors
    ///
    /// Returns an error when the file cannot be read or the loader rejects it.
    pub fn load<L: Loader<Output = T>>(
        &mut self,
        vfs: &Vfs,
        loader: &L,
        path: &str,
    ) -> Result<Handle<T>, AssetError> {
        // The whole point of a store: the second request for a path is free,
        // and gives the *same* asset rather than a second copy of it.
        if let Some(existing) = self.handle_for(path) {
            return Ok(existing);
        }
        let (value, dependencies) = Self::decode(vfs, loader, path)?;
        let dependency_stamps = dependencies.iter().map(|d| vfs.stamp(d)).collect();
        let slot = Slot {
            value: Some(value),
            generation: 0,
            alive: Arc::new(()),
            path: Some(path.to_owned()),
            stamp: vfs.stamp(path),
            dependencies,
            dependency_stamps,
        };
        let handle = self.push(slot);
        self.by_path.insert(path.to_owned(), handle.index);
        Ok(handle)
    }

    fn decode<L: Loader<Output = T>>(
        vfs: &Vfs,
        loader: &L,
        path: &str,
    ) -> Result<(T, Vec<String>), AssetError> {
        let bytes = vfs.read(path)?;
        let mut context = LoadContext { path: path.to_owned(), dependencies: Vec::new() };
        let value = loader
            .load(&bytes, &mut context)
            .map_err(|detail| AssetError::Decode { path: path.to_owned(), detail })?;
        Ok((value, context.dependencies))
    }

    /// Reloads every asset whose file — or whose dependency's file — changed.
    ///
    /// A failed reload **keeps the old asset**. The alternative is that saving
    /// a broken file makes the thing disappear from the running game, which is
    /// precisely when hot reload is least welcome. The failure is reported, and
    /// the next save is tried again.
    ///
    /// Returns what it did, in path order, so the result does not depend on
    /// hash iteration order (NFR-06).
    pub fn reload_changed<L: Loader<Output = T>>(
        &mut self,
        vfs: &Vfs,
        loader: &L,
    ) -> Vec<Reloaded> {
        let mut paths: Vec<(String, u32)> =
            self.by_path.iter().map(|(p, i)| (p.clone(), *i)).collect();
        paths.sort_unstable();

        let mut out = Vec::new();
        for (path, index) in paths {
            let Some(slot) = self.slots.get(index as usize) else {
                continue;
            };
            if slot.value.is_none() {
                continue;
            }

            let trigger = if vfs.stamp(&path) == slot.stamp {
                // A model whose texture changed has not changed itself, and
                // reloading only the texture would leave the model holding the
                // old one. This is what "dependency resolution" buys.
                slot.dependencies
                    .iter()
                    .zip(&slot.dependency_stamps)
                    .find(|(dependency, was)| vfs.stamp(dependency) != **was)
                    .map(|(dependency, _)| dependency.clone())
            } else {
                Some(path.clone())
            };
            let Some(trigger) = trigger else {
                continue;
            };

            match Self::decode(vfs, loader, &path) {
                Ok((value, dependencies)) => {
                    let dependency_stamps = dependencies.iter().map(|d| vfs.stamp(d)).collect();
                    let slot = &mut self.slots[index as usize];
                    slot.value = Some(value);
                    slot.stamp = vfs.stamp(&path);
                    slot.dependencies = dependencies;
                    slot.dependency_stamps = dependency_stamps;
                    out.push(Reloaded { path, error: None, trigger });
                }
                Err(e) => {
                    // The old asset stays. Only the stamps move forward, so a
                    // file that is still broken is not retried every frame —
                    // and the next *edit* is.
                    let slot = &mut self.slots[index as usize];
                    slot.stamp = vfs.stamp(&path);
                    slot.dependency_stamps =
                        slot.dependencies.iter().map(|d| vfs.stamp(d)).collect();
                    out.push(Reloaded { path, error: Some(e.to_string()), trigger });
                }
            }
        }
        out
    }

    /// Frees every asset no handle refers to any more.
    ///
    /// Returns how many were freed. Call it between levels, or on a timer —
    /// not every frame, and that is the point: an asset that briefly has no
    /// owner, because one level let go before the next asked, should not be
    /// read from disk twice.
    pub fn collect(&mut self) -> usize {
        let mut freed = 0;
        // Indexed rather than iterated so the slot index is already a `u32`:
        // `push` guarantees the store never holds more than `u32::MAX` slots,
        // so this conversion cannot fail and needs no panic to say so.
        let count = u32::try_from(self.slots.len()).unwrap_or(u32::MAX);
        for index in 0..count {
            let slot = &mut self.slots[index as usize];
            if slot.value.is_none() {
                continue;
            }
            // One owner is the slot itself; anything more is a live handle.
            if Arc::strong_count(&slot.alive) > 1 {
                continue;
            }
            slot.value = None;
            slot.dependencies.clear();
            slot.dependency_stamps.clear();
            slot.stamp = None;
            if let Some(path) = slot.path.take() {
                self.by_path.remove(&path);
            }
            // Bumping the generation is what makes a stale weak handle
            // detectable rather than silently addressing the next asset to use
            // this slot.
            slot.generation = slot.generation.wrapping_add(1);
            slot.alive = Arc::new(());
            self.free.push(index);
            freed += 1;
            self.loaded -= 1;
        }
        freed
    }

    /// Every live asset with its path, in path order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &T)> {
        let mut paths: Vec<(&str, u32)> =
            self.by_path.iter().map(|(p, i)| (p.as_str(), *i)).collect();
        paths.sort_unstable();
        paths.into_iter().filter_map(move |(path, index)| {
            let slot = self.slots.get(index as usize)?;
            Some((path, slot.value.as_ref()?))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Counts how many times it was asked to decode, so a test can tell a
    /// cache hit from a reload.
    struct Counting {
        loads: std::cell::Cell<usize>,
    }

    impl Counting {
        fn new() -> Self {
            Self { loads: std::cell::Cell::new(0) }
        }
    }

    impl Loader for Counting {
        type Output = String;
        fn load(&self, bytes: &[u8], context: &mut LoadContext) -> Result<String, String> {
            self.loads.set(self.loads.get() + 1);
            let text = String::from_utf8(bytes.to_vec()).map_err(|e| e.to_string())?;
            if text.starts_with("broken") {
                return Err("the file says it is broken".to_owned());
            }
            // A line beginning `needs:` declares a dependency, the way a glTF
            // declares its textures.
            for line in text.lines() {
                if let Some(reference) = line.strip_prefix("needs:") {
                    let resolved = context.relative(reference.trim());
                    context.depend(resolved);
                }
            }
            Ok(text)
        }
    }

    fn vfs_with(files: &[(&str, &str)]) -> Vfs {
        let mut vfs = Vfs::new();
        vfs.mount_memory("");
        for (path, contents) in files {
            vfs.write(path, contents.as_bytes().to_vec()).expect("write");
        }
        vfs
    }

    #[test]
    fn loading_the_same_path_twice_gives_one_asset() {
        let vfs = vfs_with(&[("a.txt", "hello")]);
        let loader = Counting::new();
        let mut assets: Assets<String> = Assets::new();

        let first = assets.load(&vfs, &loader, "a.txt").expect("loads");
        let second = assets.load(&vfs, &loader, "a.txt").expect("loads");

        assert_eq!(loader.loads.get(), 1, "the second request must not read the file again");
        assert_eq!(first, second);
        assert_eq!(assets.len(), 1);
        assert_eq!(first.reference_count(), 2);
    }

    #[test]
    fn a_handle_keeps_its_asset_alive_and_dropping_it_does_not_free_it() {
        // Freeing at drop would turn the gap between two owners — the frame
        // where a level unloads before the next loads — into a reload of
        // everything they share.
        let vfs = vfs_with(&[("a.txt", "hello")]);
        let loader = Counting::new();
        let mut assets: Assets<String> = Assets::new();

        let handle = assets.load(&vfs, &loader, "a.txt").expect("loads");
        drop(handle);
        assert_eq!(assets.len(), 1, "still held until collected");

        // And a new request in the meantime costs nothing.
        let again = assets.load(&vfs, &loader, "a.txt").expect("loads");
        assert_eq!(loader.loads.get(), 1, "it was never dropped, so never re-read");
        drop(again);

        assert_eq!(assets.collect(), 1);
        assert_eq!(assets.len(), 0);
    }

    #[test]
    fn collect_frees_only_what_nothing_refers_to() {
        let vfs = vfs_with(&[("a.txt", "a"), ("b.txt", "b"), ("c.txt", "c")]);
        let loader = Counting::new();
        let mut assets: Assets<String> = Assets::new();

        let keep = assets.load(&vfs, &loader, "a.txt").expect("loads");
        let _also_keep = assets.load(&vfs, &loader, "b.txt").expect("loads");
        drop(assets.load(&vfs, &loader, "c.txt").expect("loads"));

        assert_eq!(assets.collect(), 1, "only c had no handle");
        assert_eq!(assets.len(), 2);
        assert_eq!(assets.get(&keep).map(String::as_str), Some("a"));
    }

    #[test]
    fn a_weak_handle_does_not_keep_an_asset_alive_and_knows_when_it_is_gone() {
        // Generational, like every other handle in the engine: after the asset
        // is collected this resolves to None rather than to whoever reused the
        // slot.
        let vfs = vfs_with(&[("a.txt", "hello"), ("b.txt", "other")]);
        let loader = Counting::new();
        let mut assets: Assets<String> = Assets::new();

        let handle = assets.load(&vfs, &loader, "a.txt").expect("loads");
        let weak = handle.weak();
        assert_eq!(assets.get_weak(weak).map(String::as_str), Some("hello"));

        drop(handle);
        assert_eq!(assets.collect(), 1);
        assert_eq!(assets.get_weak(weak), None, "a collected asset is gone, not stale");

        // Reusing the slot must not resurrect the old handle.
        let _new = assets.load(&vfs, &loader, "b.txt").expect("loads");
        assert_eq!(assets.get_weak(weak), None, "the generation moved on");
    }

    #[test]
    fn an_inserted_asset_needs_no_path() {
        // Generated content — a procedural mesh, a fallback texture — should be
        // holdable without pretending it came from a file.
        let mut assets: Assets<String> = Assets::new();
        let handle = assets.insert("generated".to_owned());
        assert_eq!(assets.get(&handle).map(String::as_str), Some("generated"));
        assert_eq!(assets.path_of(&handle), None);
        assert_eq!(assets.len(), 1);
    }

    #[test]
    fn an_asset_can_be_modified_in_place() {
        let mut assets: Assets<String> = Assets::new();
        let handle = assets.insert("before".to_owned());
        assets.get_mut(&handle).expect("alive").push_str(" and after");
        assert_eq!(assets.get(&handle).map(String::as_str), Some("before and after"));
    }

    #[test]
    fn a_changed_file_is_reloaded() {
        let mut vfs = vfs_with(&[("a.txt", "first")]);
        let loader = Counting::new();
        let mut assets: Assets<String> = Assets::new();
        let handle = assets.load(&vfs, &loader, "a.txt").expect("loads");

        assert!(assets.reload_changed(&vfs, &loader).is_empty(), "nothing changed yet");

        vfs.write("a.txt", b"second".to_vec()).expect("write");
        let done = assets.reload_changed(&vfs, &loader);
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].path, "a.txt");
        assert_eq!(done[0].error, None);
        assert_eq!(
            assets.get(&handle).map(String::as_str),
            Some("second"),
            "same handle, new content"
        );
    }

    #[test]
    fn a_failed_reload_keeps_the_old_asset() {
        // Saving a broken file must not make the thing vanish from the running
        // game — which is exactly when hot reload would be least welcome.
        let mut vfs = vfs_with(&[("a.txt", "good")]);
        let loader = Counting::new();
        let mut assets: Assets<String> = Assets::new();
        let handle = assets.load(&vfs, &loader, "a.txt").expect("loads");

        vfs.write("a.txt", b"broken now".to_vec()).expect("write");
        let done = assets.reload_changed(&vfs, &loader);
        assert_eq!(done.len(), 1);
        assert!(done[0].error.is_some(), "the failure must be reported");
        assert_eq!(assets.get(&handle).map(String::as_str), Some("good"), "the old asset stays");

        // A broken file is not retried every frame.
        let before = loader.loads.get();
        assert!(assets.reload_changed(&vfs, &loader).is_empty());
        assert_eq!(loader.loads.get(), before);

        // And fixing it works.
        vfs.write("a.txt", b"fixed".to_vec()).expect("write");
        let done = assets.reload_changed(&vfs, &loader);
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].error, None);
        assert_eq!(assets.get(&handle).map(String::as_str), Some("fixed"));
    }

    #[test]
    fn changing_a_dependency_reloads_what_depends_on_it() {
        // A model whose texture changed has not changed itself. Reloading only
        // the texture would leave the model holding the old one.
        let mut vfs =
            vfs_with(&[("models/car.txt", "needs: paint.png\ncar"), ("models/paint.png", "red")]);
        let loader = Counting::new();
        let mut assets: Assets<String> = Assets::new();
        let handle = assets.load(&vfs, &loader, "models/car.txt").expect("loads");
        assert_eq!(loader.loads.get(), 1);

        vfs.write("models/paint.png", b"blue".to_vec()).expect("write");
        let done = assets.reload_changed(&vfs, &loader);
        assert_eq!(done.len(), 1, "the model should have reloaded");
        assert_eq!(done[0].path, "models/car.txt");
        assert_eq!(done[0].trigger, "models/paint.png", "and say which file caused it");
        assert_eq!(loader.loads.get(), 2);
        assert!(assets.get(&handle).is_some());
    }

    #[test]
    fn a_dependency_is_resolved_relative_to_the_asset_that_declared_it() {
        // `needs: paint.png` inside `models/car.txt` means `models/paint.png`,
        // which is how every asset format references its siblings.
        let vfs = vfs_with(&[("models/car.txt", "needs: paint.png"), ("models/paint.png", "red")]);
        let loader = Counting::new();
        let mut assets: Assets<String> = Assets::new();
        assets.load(&vfs, &loader, "models/car.txt").expect("loads");

        let mut context =
            LoadContext { path: "models/car.txt".to_owned(), dependencies: Vec::new() };
        assert_eq!(context.directory(), "models");
        assert_eq!(context.relative("paint.png"), "models/paint.png");
        context.depend("models/paint.png");
        context.depend("models/paint.png");
        assert_eq!(context.dependencies().len(), 1, "declaring twice records once");
    }

    #[test]
    fn a_missing_file_reports_the_path_and_not_a_decode_error() {
        let vfs = vfs_with(&[]);
        let loader = Counting::new();
        let mut assets: Assets<String> = Assets::new();
        let e = assets.load(&vfs, &loader, "absent.txt").unwrap_err();
        assert!(matches!(e, AssetError::Vfs(_)), "{e:?}");
        assert!(e.to_string().contains("absent.txt"));
    }

    #[test]
    fn a_loader_failure_names_the_path_as_well_as_the_reason() {
        let vfs = vfs_with(&[("a.txt", "broken")]);
        let loader = Counting::new();
        let mut assets: Assets<String> = Assets::new();
        let e = assets.load(&vfs, &loader, "a.txt").unwrap_err();
        assert!(e.to_string().contains("a.txt"), "{e}");
        assert!(e.to_string().contains("says it is broken"), "{e}");
    }

    #[test]
    fn reload_results_are_in_path_order() {
        // Hash iteration order is not specified, and anything built from this
        // list has to be reproducible (NFR-06).
        let mut vfs = vfs_with(&[("z.txt", "z"), ("a.txt", "a"), ("m.txt", "m")]);
        let loader = Counting::new();
        let mut assets: Assets<String> = Assets::new();
        for path in ["z.txt", "a.txt", "m.txt"] {
            let _ = assets.load(&vfs, &loader, path).expect("loads");
        }
        for path in ["z.txt", "a.txt", "m.txt"] {
            vfs.write(path, b"changed".to_vec()).expect("write");
        }
        let done = assets.reload_changed(&vfs, &loader);
        let paths: Vec<&str> = done.iter().map(|r| r.path.as_str()).collect();
        assert_eq!(paths, ["a.txt", "m.txt", "z.txt"]);
    }

    #[test]
    fn iterating_is_in_path_order_and_skips_collected_assets() {
        let vfs = vfs_with(&[("b.txt", "b"), ("a.txt", "a")]);
        let loader = Counting::new();
        let mut assets: Assets<String> = Assets::new();
        let keep = assets.load(&vfs, &loader, "a.txt").expect("loads");
        drop(assets.load(&vfs, &loader, "b.txt").expect("loads"));
        assets.collect();

        let seen: Vec<&str> = assets.iter().map(|(path, _)| path).collect();
        assert_eq!(seen, ["a.txt"]);
        drop(keep);
    }

    #[test]
    fn a_collected_slot_is_reused_rather_than_growing_the_store() {
        let vfs = vfs_with(&[("a.txt", "a"), ("b.txt", "b")]);
        let loader = Counting::new();
        let mut assets: Assets<String> = Assets::new();

        drop(assets.load(&vfs, &loader, "a.txt").expect("loads"));
        assets.collect();
        let second = assets.load(&vfs, &loader, "b.txt").expect("loads");
        assert_eq!(assets.slots.len(), 1, "the freed slot should have been reused");
        assert_eq!(assets.get(&second).map(String::as_str), Some("b"));
    }

    #[test]
    fn a_mod_directory_mounted_on_top_changes_what_loads() {
        // The VFS and the asset store together: mount the override, reload, and
        // the same handle holds the overriding content.
        let mut vfs = vfs_with(&[("a.txt", "base")]);
        let loader = Counting::new();
        let mut assets: Assets<String> = Assets::new();
        let handle = assets.load(&vfs, &loader, "a.txt").expect("loads");
        assert_eq!(assets.get(&handle).map(String::as_str), Some("base"));

        vfs.mount_memory("");
        vfs.write("a.txt", b"from the mod".to_vec()).expect("write");
        let done = assets.reload_changed(&vfs, &loader);

        assert_eq!(done.len(), 1, "mounting an override should look like a change");
        assert_eq!(assets.get(&handle).map(String::as_str), Some("from the mod"));
    }
}
