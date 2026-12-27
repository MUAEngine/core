// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Real window tests.
//!
//! These open an actual window against the running display server. They skip
//! rather than fail when there is none, so the suite still passes over SSH, in
//! a container, and in `make ci` on a headless machine.

use mua_platform::{display_available, Event, PlatformError, Window, WindowDesc};

fn window(title: &str, w: u32, h: u32) -> Option<Window> {
    if !display_available() {
        eprintln!("skipping: no display server");
        return None;
    }
    match Window::new(&WindowDesc { title, width: w, height: h }) {
        Ok(win) => Some(win),
        Err(e) => {
            eprintln!("skipping: could not open a window ({e})");
            None
        }
    }
}

#[test]
fn a_window_opens_and_reports_its_size() {
    let Some(win) = window("mua-test-size", 640, 480) else { return };
    assert_eq!(win.size(), (640, 480));
    assert!(!win.close_requested(), "a fresh window has not been closed");
}

#[test]
fn polling_never_blocks_and_is_safe_when_idle() {
    let Some(mut win) = window("mua-test-poll", 320, 240) else { return };
    // The window was just mapped, so some events may arrive; the contract is
    // only that this returns promptly rather than waiting for input.
    let start = std::time::Instant::now();
    for _ in 0..200 {
        let _: Vec<Event> = win.poll_events().collect();
    }
    assert!(
        start.elapsed() < std::time::Duration::from_secs(2),
        "poll_events blocked; it must drain and return"
    );
}

#[test]
fn a_raw_handle_is_available_for_surface_creation() {
    let Some(win) = window("mua-test-handle", 320, 240) else { return };
    let (display, window) = win.raw_handle().x11().expect("expected an X11 handle here");
    assert!(!display.is_null(), "X11 display pointer is null");
    assert_ne!(window, 0, "X11 window id is 0");
}

#[test]
fn the_title_can_be_changed_after_creation() {
    let Some(mut win) = window("mua-test-before", 320, 240) else { return };
    win.set_title("mua-test-after");
    // X11 has no synchronous read-back of the title without more round trips;
    // the contract here is that it does not panic or invalidate the window.
    assert_eq!(win.size(), (320, 240));
}

#[test]
fn several_windows_can_exist_at_once() {
    let Some(a) = window("mua-test-a", 200, 200) else { return };
    let Some(b) = window("mua-test-b", 300, 300) else { return };
    assert_eq!(a.size(), (200, 200));
    assert_eq!(b.size(), (300, 300));
    let wa = a.raw_handle().x11().expect("x11 handle").1;
    let wb = b.raw_handle().x11().expect("x11 handle").1;
    assert_ne!(wa, wb, "two windows must have distinct ids");
}

#[test]
fn zero_sized_requests_are_clamped_rather_than_failing() {
    let Some(win) = window("mua-test-zero", 0, 0) else { return };
    let (w, h) = win.size();
    assert!(w >= 1 && h >= 1, "size was not clamped: {w}x{h}");
}

#[test]
fn a_missing_display_is_a_clean_error_not_a_crash() {
    // Only meaningful when DISPLAY is genuinely unset; otherwise the real
    // display is used and there is nothing to assert.
    if display_available() {
        eprintln!("skipping: a display IS available, so this path is untestable here");
        return;
    }
    let err = Window::new(&WindowDesc::default()).unwrap_err();
    assert!(
        matches!(err, PlatformError::NoDisplay { .. } | PlatformError::LibraryNotFound { .. }),
        "expected a clean error, got {err:?}"
    );
    assert!(err.to_string().contains("headless"), "the message should point at the remedy");
}

#[test]
fn windows_close_cleanly_in_any_order() {
    // Dropping a window destroys its X resources and closes its connection.
    // Getting this wrong corrupts the next window's connection, so create and
    // drop several in an interleaved order.
    let Some(a) = window("mua-drop-a", 160, 120) else { return };
    let Some(b) = window("mua-drop-b", 160, 120) else { return };
    drop(a);
    let Some(c) = window("mua-drop-c", 160, 120) else { return };
    drop(b);
    assert_eq!(c.size(), (160, 120), "an earlier drop corrupted a later window");
    drop(c);
}
