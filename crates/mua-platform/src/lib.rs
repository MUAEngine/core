// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Window, input and platform services for MUA Engine.
//!
//! **Layer L1.** Depends on nothing above it, and the engine core depends on
//! this rather than on any platform API directly.
//!
//! # The engine does not own your event loop
//!
//! [`Window::poll_events`] drains pending events and returns; it never blocks
//! and never calls back into application code. A host application keeps its own
//! loop and asks the window what happened — which is what makes the engine
//! embeddable ([goal G4]) rather than a framework that owns `main()`.
//!
//! ```no_run
//! use mua_platform::{Event, Window, WindowDesc};
//!
//! let mut window = Window::new(&WindowDesc { title: "demo", width: 800, height: 600 })?;
//! let mut running = true;
//! while running {
//!     for event in window.poll_events() {
//!         if matches!(event, Event::CloseRequested) {
//!             running = false;
//!         }
//!     }
//!     // ... your frame ...
//! }
//! # Ok::<(), mua_platform::PlatformError>(())
//! ```
//!
//! # Platform support
//!
//! | Platform | Status |
//! |----------|--------|
//! | Linux / X11 | working |
//! | Linux / Wayland | not yet |
//! | Windows | not yet |
//! | macOS | not yet |
//!
//! Everything is behind the same [`Window`] type, so adding a backend does not
//! change the API. The X11 implementation loads `libX11` at runtime through
//! `dlopen` rather than link-time, so a binary built with window support still
//! runs on a machine with no X11 — [`Window::new`] returns an error instead of
//! failing to load.
//!
//! [goal G4]: https://github.com/MUAEngine/docs/blob/main/analysis/01-goals-and-non-goals.md

mod error;
mod event;

#[cfg(target_os = "linux")]
mod x11;

pub use error::PlatformError;
pub use event::{Button, Event, Key};

/// How to create a window.
#[derive(Clone, Copy, Debug)]
pub struct WindowDesc<'a> {
    /// Title bar text.
    pub title: &'a str,
    /// Initial width in pixels.
    pub width: u32,
    /// Initial height in pixels.
    pub height: u32,
}

impl Default for WindowDesc<'_> {
    fn default() -> Self {
        Self { title: "MUA Engine", width: 1280, height: 720 }
    }
}

/// Opaque native handles a graphics backend needs to create a surface.
///
/// Deliberately not a trait: a backend matches on this once at surface
/// creation, which is the only place it needs to know what platform it is on.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum RawHandle {
    /// An X11 window and its display connection.
    X11 {
        /// `Display*` from `XOpenDisplay`.
        display: *mut std::ffi::c_void,
        /// The `Window` XID.
        window: u64,
    },
}

impl RawHandle {
    /// The X11 display pointer and window id, or `None` on another platform.
    ///
    /// [`RawHandle`] is `#[non_exhaustive]`, so matching on it from another
    /// crate needs a wildcard arm. A backend that only supports one platform
    /// should ask for that platform directly rather than writing an
    /// unreachable arm.
    #[must_use]
    pub const fn x11(self) -> Option<(*mut std::ffi::c_void, u64)> {
        match self {
            Self::X11 { display, window } => Some((display, window)),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }
}

// SAFETY: these are opaque handles passed back to the platform API. They are
// only valid on the thread that created the window, which `Window` enforces by
// not being `Send` itself.
unsafe impl Send for RawHandle {}
unsafe impl Sync for RawHandle {}

/// A platform window.
///
/// Not `Send`: X11 and every other windowing API expect their display
/// connection to be used from the thread that opened it.
pub struct Window {
    #[cfg(target_os = "linux")]
    inner: x11::X11Window,
    #[cfg(not(target_os = "linux"))]
    inner: Unsupported,
}

#[cfg(not(target_os = "linux"))]
struct Unsupported;

impl Window {
    /// Opens a window.
    ///
    /// # Errors
    ///
    /// Returns [`PlatformError::Unsupported`] on a platform without a backend,
    /// or [`PlatformError::NoDisplay`] when there is no display server to
    /// connect to — which is the normal case over SSH or in a container, and
    /// should be handled rather than treated as fatal.
    pub fn new(desc: &WindowDesc<'_>) -> Result<Self, PlatformError> {
        #[cfg(target_os = "linux")]
        {
            Ok(Self { inner: x11::X11Window::new(desc)? })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = desc;
            Err(PlatformError::Unsupported {
                platform: std::env::consts::OS,
                detail: "no window backend is implemented for this platform yet".to_owned(),
            })
        }
    }

    /// Drains pending events. Never blocks.
    pub fn poll_events(&mut self) -> std::vec::IntoIter<Event> {
        self.inner.poll_events()
    }

    /// Current client-area size in pixels.
    #[must_use]
    pub fn size(&self) -> (u32, u32) {
        self.inner.size()
    }

    /// Native handles for surface creation.
    #[must_use]
    pub fn raw_handle(&self) -> RawHandle {
        self.inner.raw_handle()
    }

    /// Sets the title bar text.
    pub fn set_title(&mut self, title: &str) {
        self.inner.set_title(title);
    }

    /// Whether a close has been requested.
    ///
    /// Convenience over watching for [`Event::CloseRequested`]; the flag stays
    /// set once raised.
    #[must_use]
    pub fn close_requested(&self) -> bool {
        self.inner.close_requested()
    }
}

impl std::fmt::Debug for Window {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (w, h) = self.size();
        f.debug_struct("Window").field("width", &w).field("height", &h).finish_non_exhaustive()
    }
}

/// `true` when a window can probably be opened here.
///
/// Checks for a display server without creating anything, so a program can
/// choose a headless path up front instead of handling an error.
#[must_use]
pub fn display_available() -> bool {
    #[cfg(target_os = "linux")]
    {
        std::env::var_os("DISPLAY").is_some() || std::env::var_os("WAYLAND_DISPLAY").is_some()
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}
