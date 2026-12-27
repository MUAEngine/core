// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! A virtual filesystem: several sources, one path space.
//!
//! # Why a game needs one
//!
//! Content comes from more than one place. The engine ships defaults, the game
//! ships its own, a player installs a mod, a developer points one folder at a
//! working copy, and a test wants everything in memory with no disk at all.
//! Each of those is a **mount**, and code that reads `"textures/wood.png"`
//! should not know or care which one answered.
//!
//! # Mount order is shadowing order
//!
//! Mounts are searched in **reverse** registration order, so the most recently
//! mounted source wins. That is what makes a patch or a mod directory work:
//! mount the base content, then mount the override on top, and a file present
//! in both resolves to the override. The alternative — first mount wins —
//! would make an override impossible without unmounting.
//!
//! # Paths are not filesystem paths
//!
//! A VFS path is `/`-separated, relative, and **cannot escape its mount**.
//! `..` is rejected outright rather than resolved, absolute paths are refused,
//! and after joining, the resolved path is checked to be inside the mount root
//! — which is what stops a symbolic link from leading out of it.
//!
//! This is not theoretical tidiness. A game that loads a path from a save
//! file, a level, a mod manifest or a network message is one `../../` away
//! from reading whatever the process can read.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Why a read failed.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum VfsError {
    /// The path is not a legal VFS path.
    BadPath {
        /// The path as given.
        path: String,
        /// Why it was refused.
        reason: &'static str,
    },
    /// No mount has this file.
    NotFound {
        /// The path as given.
        path: String,
    },
    /// The file exists but could not be read.
    Io {
        /// The path as given.
        path: String,
        /// What the operating system said.
        detail: String,
    },
}

impl std::fmt::Display for VfsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadPath { path, reason } => write!(f, "'{path}' is not a valid path: {reason}"),
            Self::NotFound { path } => write!(f, "'{path}' was not found in any mount"),
            Self::Io { path, detail } => write!(f, "'{path}': {detail}"),
        }
    }
}

impl std::error::Error for VfsError {}

/// How a file is detected as changed.
///
/// Size as well as modification time, because a file written twice inside the
/// same filesystem timestamp granularity — which a build script or an exporter
/// routinely does — changes size far more often than not. Neither is a
/// guarantee; a content hash would be, and costs a full read of every watched
/// file every poll.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stamp {
    /// Modification time, as nanoseconds since the epoch, or a mount-local
    /// revision counter for an in-memory mount.
    pub modified: u128,
    /// Size in bytes.
    pub size: u64,
}

/// Where a mount's files live.
enum Source {
    /// A directory on the real filesystem.
    Directory(PathBuf),
    /// Files held in memory. For tests, for embedded defaults, and for a tool
    /// that generates content rather than reading it.
    ///
    /// A `BTreeMap` so that listing is ordered, which keeps anything built from
    /// a listing deterministic (NFR-06).
    Memory {
        /// Each file with the revision it was written at.
        ///
        /// Per file, not per mount: a mount-wide counter would make writing one
        /// file look like a change to every file in it, and hot reload would
        /// then reload a model because its neighbour moved.
        files: BTreeMap<String, (Vec<u8>, u128)>,
        /// The next revision to hand out.
        next_revision: u128,
    },
}

struct Mount {
    /// The path prefix this mount answers for. Empty means all paths.
    prefix: String,
    source: Source,
}

/// A set of mounted sources sharing one path space.
#[derive(Default)]
pub struct Vfs {
    mounts: Vec<Mount>,
}

impl Vfs {
    /// An empty filesystem with nothing mounted.
    #[must_use]
    pub fn new() -> Self {
        Self { mounts: Vec::new() }
    }

    /// Mounts a directory at `prefix`.
    ///
    /// A path is served by this mount when it starts with `prefix`; the
    /// remainder is the path within the directory. An empty prefix serves
    /// everything.
    pub fn mount_directory(&mut self, prefix: &str, directory: impl Into<PathBuf>) {
        self.mounts.push(Mount {
            prefix: normalize_prefix(prefix),
            source: Source::Directory(directory.into()),
        });
    }

    /// Mounts an empty in-memory source at `prefix`.
    pub fn mount_memory(&mut self, prefix: &str) {
        self.mounts.push(Mount {
            prefix: normalize_prefix(prefix),
            source: Source::Memory { files: BTreeMap::new(), next_revision: 1 },
        });
    }

    /// How many mounts there are.
    #[must_use]
    pub fn mount_count(&self) -> usize {
        self.mounts.len()
    }

    /// Removes the most recently added mount, undoing a shadow.
    pub fn unmount_last(&mut self) -> bool {
        self.mounts.pop().is_some()
    }

    /// Writes to the most recently mounted in-memory source that serves `path`.
    ///
    /// # Errors
    ///
    /// Returns an error when the path is not legal or no in-memory mount
    /// serves it.
    pub fn write(&mut self, path: &str, bytes: Vec<u8>) -> Result<(), VfsError> {
        let clean = clean_path(path)?;
        for mount in self.mounts.iter_mut().rev() {
            let Some(relative) = strip_prefix(&mount.prefix, &clean) else {
                continue;
            };
            if let Source::Memory { files, next_revision } = &mut mount.source {
                files.insert(relative.to_owned(), (bytes, *next_revision));
                *next_revision += 1;
                return Ok(());
            }
        }
        Err(VfsError::NotFound { path: path.to_owned() })
    }

    /// Reads a file from the first mount that has it, searching newest first.
    ///
    /// # Errors
    ///
    /// Returns an error when the path is not legal, no mount has the file, or
    /// the read itself failed.
    pub fn read(&self, path: &str) -> Result<Vec<u8>, VfsError> {
        let clean = clean_path(path)?;
        for mount in self.mounts.iter().rev() {
            let Some(relative) = strip_prefix(&mount.prefix, &clean) else {
                continue;
            };
            match &mount.source {
                Source::Memory { files, .. } => {
                    if let Some((bytes, _)) = files.get(relative) {
                        return Ok(bytes.clone());
                    }
                }
                Source::Directory(root) => {
                    let Some(full) = resolve(root, relative) else {
                        continue;
                    };
                    match std::fs::read(&full) {
                        Ok(bytes) => return Ok(bytes),
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                        // A file that exists but cannot be read — permissions,
                        // a directory, a broken device — is a different answer
                        // from "not found", and saying "not found" would send
                        // a reader looking for a missing file that is there.
                        Err(e) => {
                            return Err(VfsError::Io {
                                path: path.to_owned(),
                                detail: e.to_string(),
                            })
                        }
                    }
                }
            }
        }
        Err(VfsError::NotFound { path: path.to_owned() })
    }

    /// `true` when some mount has this file.
    #[must_use]
    pub fn exists(&self, path: &str) -> bool {
        self.stamp(path).is_some()
    }

    /// The change stamp of a file, or `None` if it is not there.
    #[must_use]
    pub fn stamp(&self, path: &str) -> Option<Stamp> {
        let clean = clean_path(path).ok()?;
        for mount in self.mounts.iter().rev() {
            let relative = strip_prefix(&mount.prefix, &clean)?;
            match &mount.source {
                Source::Memory { files, .. } => {
                    if let Some((bytes, revision)) = files.get(relative) {
                        return Some(Stamp { modified: *revision, size: bytes.len() as u64 });
                    }
                }
                Source::Directory(root) => {
                    let full = resolve(root, relative)?;
                    if let Ok(meta) = std::fs::metadata(&full) {
                        if meta.is_file() {
                            let modified = meta
                                .modified()
                                .ok()
                                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                                .map_or(0, |d| d.as_nanos());
                            return Some(Stamp { modified, size: meta.len() });
                        }
                    }
                }
            }
        }
        None
    }

    /// Lists the files an in-memory mount holds, for diagnostics and tests.
    ///
    /// Directory mounts are not walked: listing a content directory is a
    /// separate concern from reading from it, and doing it lazily and wrongly
    /// is worse than not doing it.
    #[must_use]
    pub fn list_memory(&self) -> Vec<String> {
        let mut out = Vec::new();
        for mount in &self.mounts {
            if let Source::Memory { files, .. } = &mount.source {
                for name in files.keys() {
                    out.push(if mount.prefix.is_empty() {
                        name.clone()
                    } else {
                        format!("{}/{name}", mount.prefix)
                    });
                }
            }
        }
        out.sort();
        out
    }
}

/// Trims a prefix to the canonical form: no leading or trailing slash.
fn normalize_prefix(prefix: &str) -> String {
    prefix.replace('\\', "/").trim_matches('/').to_owned()
}

/// Returns the part of `path` inside a mount with this prefix, or `None` when
/// the mount does not serve it.
fn strip_prefix<'a>(prefix: &str, path: &'a str) -> Option<&'a str> {
    if prefix.is_empty() {
        return Some(path);
    }
    let rest = path.strip_prefix(prefix)?;
    // A prefix must match whole components: `tex` must not serve `textures/a`.
    rest.strip_prefix('/')
}

/// Checks a VFS path and returns it in canonical form.
///
/// Rejects rather than resolves: `a/../b` is refused even though it names `b`,
/// because a path that needs resolving came from somewhere that should have
/// resolved it, and accepting one form of escape means arguing about the rest.
fn clean_path(path: &str) -> Result<String, VfsError> {
    let refuse = |reason: &'static str| VfsError::BadPath { path: path.to_owned(), reason };
    if path.is_empty() {
        return Err(refuse("it is empty"));
    }
    if path.contains('\0') {
        return Err(refuse("it contains a null byte"));
    }
    let unified = path.replace('\\', "/");
    if unified.starts_with('/') {
        return Err(refuse("it is absolute; VFS paths are relative to a mount"));
    }
    // `C:` and friends.
    if unified.len() >= 2 && unified.as_bytes()[1] == b':' {
        return Err(refuse("it names a drive; VFS paths are relative to a mount"));
    }
    for part in unified.split('/') {
        match part {
            ".." => return Err(refuse("it contains '..', which cannot leave a mount")),
            "." => return Err(refuse("it contains '.', which does nothing")),
            "" => return Err(refuse("it has an empty component")),
            _ => {}
        }
    }
    Ok(unified)
}

/// Joins a checked relative path onto a mount root, refusing anything that
/// ends up outside it.
///
/// The path has already been checked for `..`, so this guards against the
/// remaining route out: a **symbolic link** inside the mount pointing
/// somewhere else. Comparing canonical paths is the only way to catch that,
/// and it costs one `realpath` per read.
fn resolve(root: &Path, relative: &str) -> Option<PathBuf> {
    let joined = root.join(relative);
    // A path that does not exist cannot be canonicalized; it is also not a
    // link out of the mount, so the join stands and the read reports "not
    // found" as it should.
    let Ok(real) = joined.canonicalize() else {
        return Some(joined);
    };
    let real_root = root.canonicalize().ok()?;
    if real.starts_with(&real_root) {
        Some(real)
    } else {
        // Deliberately silent: a link out of the mount reads as "not found",
        // which is what it is from inside the path space, and a louder answer
        // would tell a caller something about the host filesystem.
        None
    }
}

/// Splits a path into its parent directory and file name, in VFS terms.
///
/// For resolving a reference *relative to another asset* — a glTF naming its
/// texture, an OBJ naming its material library.
#[must_use]
pub fn parent_of(path: &str) -> &str {
    match path.rfind('/') {
        Some(at) => &path[..at],
        None => "",
    }
}

/// Joins a path relative to another asset's directory.
///
/// `join("models/car.gltf", "textures/paint.png")` is
/// `"models/textures/paint.png"` — the texture is relative to the model, which
/// is how every asset format references its siblings.
#[must_use]
pub fn join_relative(base_asset: &str, relative: &str) -> String {
    let dir = parent_of(base_asset);
    if dir.is_empty() {
        relative.to_owned()
    } else {
        format!("{dir}/{relative}")
    }
}

/// Checks whether a path is legal, without reading anything.
///
/// # Errors
///
/// Returns the reason it is not.
pub fn check_path(path: &str) -> Result<(), VfsError> {
    clean_path(path).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn memory_vfs() -> Vfs {
        let mut vfs = Vfs::new();
        vfs.mount_memory("");
        vfs.write("textures/wood.png", b"wood".to_vec()).expect("write");
        vfs.write("models/car.gltf", b"car".to_vec()).expect("write");
        vfs
    }

    #[test]
    fn a_memory_mount_reads_back_what_was_written() {
        let vfs = memory_vfs();
        assert_eq!(vfs.read("textures/wood.png").unwrap(), b"wood");
        assert!(vfs.exists("models/car.gltf"));
        assert!(!vfs.exists("models/missing.gltf"));
    }

    #[test]
    fn a_missing_file_says_so_rather_than_returning_nothing() {
        let e = memory_vfs().read("nope.png").unwrap_err();
        assert!(matches!(e, VfsError::NotFound { .. }), "{e:?}");
        assert!(e.to_string().contains("nope.png"));
    }

    #[test]
    fn a_later_mount_shadows_an_earlier_one() {
        // This is what makes a patch or a mod directory work.
        let mut vfs = Vfs::new();
        vfs.mount_memory("");
        vfs.write("a.txt", b"base".to_vec()).expect("write");
        vfs.mount_memory("");
        vfs.write("a.txt", b"override".to_vec()).expect("write");

        assert_eq!(vfs.read("a.txt").unwrap(), b"override");
        // And a file only the base has still resolves.
        assert_eq!(vfs.mount_count(), 2);
        vfs.unmount_last();
        assert_eq!(vfs.read("a.txt").unwrap(), b"base", "unmounting undoes the shadow");
    }

    #[test]
    fn a_prefix_mount_only_answers_for_its_own_paths() {
        let mut vfs = Vfs::new();
        vfs.mount_memory("mods/extra");
        vfs.write("mods/extra/thing.txt", b"inside".to_vec()).expect("write");

        assert_eq!(vfs.read("mods/extra/thing.txt").unwrap(), b"inside");
        assert!(vfs.read("thing.txt").is_err(), "the prefix is part of the path");
        assert!(vfs.write("elsewhere/thing.txt", b"x".to_vec()).is_err());
    }

    #[test]
    fn a_prefix_matches_whole_components_only() {
        // `tex` must not serve `textures/a.png`, which a plain string prefix
        // test would let through.
        let mut vfs = Vfs::new();
        vfs.mount_memory("tex");
        assert!(vfs.write("textures/a.png", b"x".to_vec()).is_err());
        vfs.write("tex/a.png", b"x".to_vec()).expect("write");
        assert!(vfs.exists("tex/a.png"));
    }

    #[test]
    fn paths_that_could_escape_a_mount_are_refused() {
        // A game that loads a path from a save file, a level, a mod manifest
        // or a network message is one `../../` away from reading whatever the
        // process can read.
        let vfs = memory_vfs();
        for path in [
            "../secret",
            "a/../../secret",
            "/etc/passwd",
            "C:/Windows/System32",
            "",
            "a//b",
            "./a",
            "a/./b",
        ] {
            let e = vfs.read(path).unwrap_err();
            assert!(matches!(e, VfsError::BadPath { .. }), "{path:?} should be refused: {e:?}");
        }
        // Including through a backslash, which is a separator on the platform
        // that uses it and must not be a way around the check.
        assert!(matches!(vfs.read("..\\secret"), Err(VfsError::BadPath { .. })));
    }

    #[test]
    fn a_null_byte_is_refused() {
        // It truncates a C string, so a path containing one means something
        // different to the operating system than it does here.
        assert!(matches!(memory_vfs().read("a\0b"), Err(VfsError::BadPath { .. })));
    }

    #[test]
    fn a_legal_path_with_dots_in_a_name_is_fine() {
        // `..` as a component is an escape; `..` inside a name is not.
        let mut vfs = Vfs::new();
        vfs.mount_memory("");
        vfs.write("weird..name.png", b"x".to_vec()).expect("write");
        assert!(vfs.exists("weird..name.png"));
        assert!(check_path("a.b.c/d.e").is_ok());
    }

    #[test]
    fn a_directory_mount_reads_real_files() {
        let dir = std::env::temp_dir().join("mua-vfs-directory");
        std::fs::create_dir_all(dir.join("textures")).expect("temp dir");
        std::fs::write(dir.join("textures/real.txt"), b"on disk").expect("write");

        let mut vfs = Vfs::new();
        vfs.mount_directory("", &dir);
        assert_eq!(vfs.read("textures/real.txt").unwrap(), b"on disk");
        assert!(vfs.read("textures/absent.txt").is_err());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_symlink_out_of_a_mount_reads_as_not_found() {
        // `..` is already refused, so a link is the remaining route out. Only
        // comparing canonical paths catches it.
        let base = std::env::temp_dir().join("mua-vfs-symlink");
        let inside = base.join("content");
        std::fs::create_dir_all(&inside).expect("temp dir");
        std::fs::write(base.join("outside.txt"), b"should not be reachable").expect("write");

        let mut vfs = Vfs::new();
        vfs.mount_directory("", &inside);

        #[cfg(unix)]
        {
            let link = inside.join("escape.txt");
            std::fs::remove_file(&link).ok();
            std::os::unix::fs::symlink(base.join("outside.txt"), &link).expect("symlink");
            // The file is right there and readable, and the VFS still refuses.
            assert!(std::fs::read(&link).is_ok(), "the link itself works");
            assert!(
                matches!(vfs.read("escape.txt"), Err(VfsError::NotFound { .. })),
                "a link out of the mount must not resolve"
            );
        }

        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn a_directory_mount_does_not_serve_a_directory_as_a_file() {
        let dir = std::env::temp_dir().join("mua-vfs-isdir");
        std::fs::create_dir_all(dir.join("folder")).expect("temp dir");
        let mut vfs = Vfs::new();
        vfs.mount_directory("", &dir);
        assert!(!vfs.exists("folder"), "a directory is not a file");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_stamp_changes_when_a_file_does() {
        let mut vfs = Vfs::new();
        vfs.mount_memory("");
        vfs.write("a.txt", b"one".to_vec()).expect("write");
        let before = vfs.stamp("a.txt").expect("stamped");

        vfs.write("a.txt", b"two".to_vec()).expect("write");
        let after = vfs.stamp("a.txt").expect("stamped");
        assert_ne!(before, after, "a rewritten file must look changed");
        assert_eq!(vfs.stamp("missing.txt"), None);
    }

    #[test]
    fn a_stamp_includes_size_not_only_time() {
        // A file written twice inside one filesystem timestamp tick is common;
        // its size usually differs.
        let a = Stamp { modified: 7, size: 10 };
        let b = Stamp { modified: 7, size: 11 };
        assert_ne!(a, b);
    }

    #[test]
    fn listing_a_memory_mount_is_ordered() {
        // Anything built from a listing has to be deterministic (NFR-06).
        let mut vfs = Vfs::new();
        vfs.mount_memory("");
        for name in ["z.txt", "a.txt", "m.txt"] {
            vfs.write(name, b"x".to_vec()).expect("write");
        }
        assert_eq!(vfs.list_memory(), ["a.txt", "m.txt", "z.txt"]);
    }

    #[test]
    fn relative_references_resolve_against_the_asset_that_made_them() {
        // Every asset format names its siblings this way: a glTF's texture, an
        // OBJ's material library.
        assert_eq!(
            join_relative("models/car.gltf", "textures/paint.png"),
            "models/textures/paint.png"
        );
        assert_eq!(join_relative("car.gltf", "paint.png"), "paint.png");
        assert_eq!(parent_of("a/b/c.txt"), "a/b");
        assert_eq!(parent_of("c.txt"), "");
    }

    #[test]
    fn nothing_mounted_means_nothing_found() {
        let vfs = Vfs::new();
        assert!(matches!(vfs.read("a.txt"), Err(VfsError::NotFound { .. })));
        assert!(!vfs.exists("a.txt"));
        assert_eq!(vfs.mount_count(), 0);
        assert!(!Vfs::new().unmount_last());
    }
}
