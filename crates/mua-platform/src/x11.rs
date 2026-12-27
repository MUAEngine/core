// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! The X11 window backend.
//!
//! `libX11` is loaded at **runtime** through `dlopen` rather than linked, so a
//! binary with window support still runs on a machine without X11 — opening a
//! window returns an error there instead of the program failing to start. That
//! is the same rule the build system follows: a missing optional dependency
//! removes a feature, never the binary.

use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void, CString};

use crate::{Button, Event, Key, PlatformError, RawHandle, WindowDesc};

type Display = c_void;
type XWindow = c_ulong;
type Atom = c_ulong;

// X11 event mask bits we subscribe to.
const KEY_PRESS_MASK: c_long = 1 << 0;
const KEY_RELEASE_MASK: c_long = 1 << 1;
const BUTTON_PRESS_MASK: c_long = 1 << 2;
const BUTTON_RELEASE_MASK: c_long = 1 << 3;
const POINTER_MOTION_MASK: c_long = 1 << 6;
const STRUCTURE_NOTIFY_MASK: c_long = 1 << 17;
const FOCUS_CHANGE_MASK: c_long = 1 << 21;

// X11 event type numbers.
const KEY_PRESS: c_int = 2;
const KEY_RELEASE: c_int = 3;
const BUTTON_PRESS: c_int = 4;
const BUTTON_RELEASE: c_int = 5;
const MOTION_NOTIFY: c_int = 6;
const FOCUS_IN: c_int = 9;
const FOCUS_OUT: c_int = 10;
const CONFIGURE_NOTIFY: c_int = 22;
const CLIENT_MESSAGE: c_int = 33;

/// `XEvent` is a union of 24 `c_long`s in practice; we read fields by offset.
///
/// Rather than declaring every member struct, this mirrors the union as a
/// fixed-size buffer and reads the documented offsets. That keeps the FFI
/// surface small and avoids a binding generator for one struct.
#[repr(C)]
#[derive(Clone, Copy)]
struct XEvent {
    kind: c_int,
    _pad: [c_long; 24],
}

/// The `libX11` entry points this backend uses.
struct Lib {
    _handle: libloading::Library,
    open_display: unsafe extern "C" fn(*const c_char) -> *mut Display,
    close_display: unsafe extern "C" fn(*mut Display) -> c_int,
    default_screen: unsafe extern "C" fn(*mut Display) -> c_int,
    root_window: unsafe extern "C" fn(*mut Display, c_int) -> XWindow,
    black_pixel: unsafe extern "C" fn(*mut Display, c_int) -> c_ulong,
    create_simple_window: unsafe extern "C" fn(
        *mut Display,
        XWindow,
        c_int,
        c_int,
        c_uint,
        c_uint,
        c_uint,
        c_ulong,
        c_ulong,
    ) -> XWindow,
    destroy_window: unsafe extern "C" fn(*mut Display, XWindow) -> c_int,
    map_window: unsafe extern "C" fn(*mut Display, XWindow) -> c_int,
    store_name: unsafe extern "C" fn(*mut Display, XWindow, *const c_char) -> c_int,
    select_input: unsafe extern "C" fn(*mut Display, XWindow, c_long) -> c_int,
    intern_atom: unsafe extern "C" fn(*mut Display, *const c_char, c_int) -> Atom,
    set_wm_protocols: unsafe extern "C" fn(*mut Display, XWindow, *mut Atom, c_int) -> c_int,
    pending: unsafe extern "C" fn(*mut Display) -> c_int,
    next_event: unsafe extern "C" fn(*mut Display, *mut XEvent) -> c_int,
    flush: unsafe extern "C" fn(*mut Display) -> c_int,
    lookup_keysym: unsafe extern "C" fn(*mut XEvent, c_int) -> c_ulong,
}

impl Lib {
    fn load() -> Result<Self, PlatformError> {
        // SAFETY: loads a well-known system library by soname. Every symbol
        // below is looked up by name and its signature matches Xlib.h; a
        // missing symbol is an error rather than a null call.
        unsafe {
            let handle = libloading::Library::new("libX11.so.6")
                .or_else(|_| libloading::Library::new("libX11.so"))
                .map_err(|e| PlatformError::LibraryNotFound {
                    library: "libX11.so.6",
                    detail: e.to_string(),
                })?;

            macro_rules! sym {
                ($name:literal) => {
                    *handle.get($name).map_err(|e| PlatformError::LibraryNotFound {
                        library: "libX11.so.6",
                        detail: format!(
                            "missing symbol {}: {e}",
                            String::from_utf8_lossy($name).trim_end_matches(char::from(0))
                        ),
                    })?
                };
            }

            Ok(Self {
                open_display: sym!(b"XOpenDisplay\0"),
                close_display: sym!(b"XCloseDisplay\0"),
                default_screen: sym!(b"XDefaultScreen\0"),
                root_window: sym!(b"XRootWindow\0"),
                black_pixel: sym!(b"XBlackPixel\0"),
                create_simple_window: sym!(b"XCreateSimpleWindow\0"),
                destroy_window: sym!(b"XDestroyWindow\0"),
                map_window: sym!(b"XMapWindow\0"),
                store_name: sym!(b"XStoreName\0"),
                select_input: sym!(b"XSelectInput\0"),
                intern_atom: sym!(b"XInternAtom\0"),
                set_wm_protocols: sym!(b"XSetWMProtocols\0"),
                pending: sym!(b"XPending\0"),
                next_event: sym!(b"XNextEvent\0"),
                flush: sym!(b"XFlush\0"),
                lookup_keysym: sym!(b"XLookupKeysym\0"),
                _handle: handle,
            })
        }
    }
}

pub(crate) struct X11Window {
    lib: Lib,
    display: *mut Display,
    window: XWindow,
    wm_delete: Atom,
    width: u32,
    height: u32,
    close_requested: bool,
}

impl X11Window {
    pub(crate) fn new(desc: &WindowDesc<'_>) -> Result<Self, PlatformError> {
        if std::env::var_os("DISPLAY").is_none() {
            return Err(PlatformError::NoDisplay {
                detail: "the DISPLAY environment variable is not set".to_owned(),
            });
        }
        let lib = Lib::load()?;

        // SAFETY: `lib` holds verified Xlib entry points. The display pointer
        // is checked for null before any further use, and every call below
        // passes it together with a window id this function created.
        unsafe {
            let display = (lib.open_display)(std::ptr::null());
            if display.is_null() {
                return Err(PlatformError::NoDisplay {
                    detail: format!(
                        "XOpenDisplay failed for DISPLAY={}",
                        std::env::var("DISPLAY").unwrap_or_default()
                    ),
                });
            }

            let screen = (lib.default_screen)(display);
            let root = (lib.root_window)(display, screen);
            let black = (lib.black_pixel)(display, screen);

            let window = (lib.create_simple_window)(
                display,
                root,
                0,
                0,
                desc.width.max(1),
                desc.height.max(1),
                0,
                black,
                black,
            );
            if window == 0 {
                (lib.close_display)(display);
                return Err(PlatformError::WindowCreationFailed {
                    detail: "XCreateSimpleWindow returned 0".to_owned(),
                });
            }

            if let Ok(title) = CString::new(desc.title) {
                (lib.store_name)(display, window, title.as_ptr());
            }

            (lib.select_input)(
                display,
                window,
                KEY_PRESS_MASK
                    | KEY_RELEASE_MASK
                    | BUTTON_PRESS_MASK
                    | BUTTON_RELEASE_MASK
                    | POINTER_MOTION_MASK
                    | STRUCTURE_NOTIFY_MASK
                    | FOCUS_CHANGE_MASK,
            );

            // Ask the window manager to send a message instead of killing the
            // connection when the user clicks the close button, so the engine
            // can shut down cleanly.
            let name = CString::new("WM_DELETE_WINDOW").expect("literal has no NUL");
            let mut wm_delete = (lib.intern_atom)(display, name.as_ptr(), 0);
            (lib.set_wm_protocols)(display, window, std::ptr::addr_of_mut!(wm_delete), 1);

            (lib.map_window)(display, window);
            (lib.flush)(display);

            Ok(Self {
                lib,
                display,
                window,
                wm_delete,
                width: desc.width.max(1),
                height: desc.height.max(1),
                close_requested: false,
            })
        }
    }

    pub(crate) fn poll_events(&mut self) -> std::vec::IntoIter<Event> {
        let mut out = Vec::new();
        // SAFETY: display and window are valid for this struct's lifetime.
        // `XPending` bounds the loop, so `XNextEvent` never blocks.
        unsafe {
            while (self.lib.pending)(self.display) > 0 {
                let mut ev = XEvent { kind: 0, _pad: [0; 24] };
                (self.lib.next_event)(self.display, std::ptr::addr_of_mut!(ev));
                let raw = std::ptr::addr_of!(ev).cast::<c_long>();

                match ev.kind {
                    KEY_PRESS | KEY_RELEASE => {
                        let keysym = (self.lib.lookup_keysym)(std::ptr::addr_of_mut!(ev), 0);
                        let key = keysym_to_key(keysym);
                        out.push(if ev.kind == KEY_PRESS {
                            Event::KeyDown(key)
                        } else {
                            Event::KeyUp(key)
                        });
                    }
                    BUTTON_PRESS | BUTTON_RELEASE => {
                        // XButtonEvent::button is the 10th long.
                        let button = *raw.add(9) as u32;
                        match button {
                            4 | 5 if ev.kind == BUTTON_PRESS => {
                                let delta = if button == 4 { 1.0 } else { -1.0 };
                                out.push(Event::MouseWheel { delta });
                            }
                            4 | 5 => {}
                            _ => {
                                let b = match button {
                                    1 => Button::Left,
                                    2 => Button::Middle,
                                    3 => Button::Right,
                                    other => Button::Other(other as u8),
                                };
                                out.push(if ev.kind == BUTTON_PRESS {
                                    Event::MouseDown(b)
                                } else {
                                    Event::MouseUp(b)
                                });
                            }
                        }
                    }
                    MOTION_NOTIFY => {
                        // XMotionEvent::x and ::y are the 8th and 9th longs.
                        let x = *raw.add(7) as i32;
                        let y = *raw.add(8) as i32;
                        out.push(Event::MouseMoved { x, y });
                    }
                    FOCUS_IN => out.push(Event::Focused(true)),
                    FOCUS_OUT => out.push(Event::Focused(false)),
                    CONFIGURE_NOTIFY => {
                        // XConfigureEvent::width and ::height are longs 9 and 10.
                        let w = *raw.add(8) as u32;
                        let h = *raw.add(9) as u32;
                        if (w, h) != (self.width, self.height) && w > 0 && h > 0 {
                            self.width = w;
                            self.height = h;
                            out.push(Event::Resized { width: w, height: h });
                        }
                    }
                    CLIENT_MESSAGE => {
                        // XClientMessageEvent::data.l[0] is the 11th long.
                        let data0 = *raw.add(10) as c_ulong;
                        if data0 == self.wm_delete {
                            self.close_requested = true;
                            out.push(Event::CloseRequested);
                        }
                    }
                    _ => {}
                }
            }
        }
        out.into_iter()
    }

    pub(crate) const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub(crate) const fn raw_handle(&self) -> RawHandle {
        RawHandle::X11 { display: self.display, window: self.window }
    }

    pub(crate) fn set_title(&mut self, title: &str) {
        if let Ok(t) = CString::new(title) {
            // SAFETY: display and window are valid; `t` is NUL-terminated and
            // outlives the call.
            unsafe {
                (self.lib.store_name)(self.display, self.window, t.as_ptr());
                (self.lib.flush)(self.display);
            }
        }
    }

    pub(crate) const fn close_requested(&self) -> bool {
        self.close_requested
    }
}

impl Drop for X11Window {
    fn drop(&mut self) {
        // SAFETY: both handles were created by this struct and are destroyed
        // exactly once, in the reverse order of creation.
        unsafe {
            (self.lib.destroy_window)(self.display, self.window);
            (self.lib.close_display)(self.display);
        }
    }
}

/// Maps an X11 keysym to a physical [`Key`].
///
/// X11 keysyms for letters follow ASCII, which makes the common cases a direct
/// mapping. Keys without an entry become [`Key::Unknown`] carrying the raw
/// keysym, so a missing mapping is visible rather than silently dropped.
fn keysym_to_key(keysym: c_ulong) -> Key {
    match keysym {
        0x0061..=0x007A => {
            // Lowercase a-z.
            const LETTERS: [Key; 26] = [
                Key::A,
                Key::B,
                Key::C,
                Key::D,
                Key::E,
                Key::F,
                Key::G,
                Key::H,
                Key::I,
                Key::J,
                Key::K,
                Key::L,
                Key::M,
                Key::N,
                Key::O,
                Key::P,
                Key::Q,
                Key::R,
                Key::S,
                Key::T,
                Key::U,
                Key::V,
                Key::W,
                Key::X,
                Key::Y,
                Key::Z,
            ];
            LETTERS[(keysym - 0x0061) as usize]
        }
        0x0030..=0x0039 => {
            const NUMBERS: [Key; 10] = [
                Key::Num0,
                Key::Num1,
                Key::Num2,
                Key::Num3,
                Key::Num4,
                Key::Num5,
                Key::Num6,
                Key::Num7,
                Key::Num8,
                Key::Num9,
            ];
            NUMBERS[(keysym - 0x0030) as usize]
        }
        0xFF1B => Key::Escape,
        0x0020 => Key::Space,
        0xFF0D => Key::Enter,
        0xFF09 => Key::Tab,
        0xFF08 => Key::Backspace,
        0xFF51 => Key::Left,
        0xFF52 => Key::Up,
        0xFF53 => Key::Right,
        0xFF54 => Key::Down,
        0xFFE1 | 0xFFE2 => Key::Shift,
        0xFFE3 | 0xFFE4 => Key::Control,
        0xFFE9 | 0xFFEA => Key::Alt,
        0xFFBE..=0xFFC9 => {
            const FUNCS: [Key; 12] = [
                Key::F1,
                Key::F2,
                Key::F3,
                Key::F4,
                Key::F5,
                Key::F6,
                Key::F7,
                Key::F8,
                Key::F9,
                Key::F10,
                Key::F11,
                Key::F12,
            ];
            FUNCS[(keysym - 0xFFBE) as usize]
        }
        other => Key::Unknown(other as u32),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letter_keysyms_map_to_letters() {
        assert_eq!(keysym_to_key(0x0061), Key::A);
        assert_eq!(keysym_to_key(0x0077), Key::W);
        assert_eq!(keysym_to_key(0x007A), Key::Z);
    }

    #[test]
    fn wasd_maps_correctly() {
        // The keys a game actually depends on.
        assert_eq!(keysym_to_key(0x0077), Key::W);
        assert_eq!(keysym_to_key(0x0061), Key::A);
        assert_eq!(keysym_to_key(0x0073), Key::S);
        assert_eq!(keysym_to_key(0x0064), Key::D);
    }

    #[test]
    fn digits_and_specials_map() {
        assert_eq!(keysym_to_key(0x0030), Key::Num0);
        assert_eq!(keysym_to_key(0x0039), Key::Num9);
        assert_eq!(keysym_to_key(0xFF1B), Key::Escape);
        assert_eq!(keysym_to_key(0x0020), Key::Space);
        assert_eq!(keysym_to_key(0xFF0D), Key::Enter);
    }

    #[test]
    fn arrows_and_function_keys_map() {
        assert_eq!(keysym_to_key(0xFF51), Key::Left);
        assert_eq!(keysym_to_key(0xFF54), Key::Down);
        assert_eq!(keysym_to_key(0xFFBE), Key::F1);
        assert_eq!(keysym_to_key(0xFFC9), Key::F12);
    }

    #[test]
    fn modifiers_collapse_to_one_key_each() {
        assert_eq!(keysym_to_key(0xFFE1), Key::Shift);
        assert_eq!(keysym_to_key(0xFFE2), Key::Shift, "right shift is still Shift");
        assert_eq!(keysym_to_key(0xFFE3), Key::Control);
        assert_eq!(keysym_to_key(0xFFE4), Key::Control);
    }

    #[test]
    fn unmapped_keysyms_keep_their_raw_value() {
        // Visible rather than silently dropped, so a missing mapping is
        // debuggable from a log line.
        assert_eq!(keysym_to_key(0x1234_5678), Key::Unknown(0x1234_5678));
        assert!(!keysym_to_key(0xDEAD).is_known());
    }

    #[test]
    fn every_letter_and_digit_is_distinct() {
        let mut seen = std::collections::HashSet::new();
        for k in 0x0061..=0x007A {
            assert!(seen.insert(keysym_to_key(k)), "duplicate mapping at {k:#x}");
        }
        for k in 0x0030..=0x0039 {
            assert!(seen.insert(keysym_to_key(k)), "duplicate mapping at {k:#x}");
        }
    }
}
