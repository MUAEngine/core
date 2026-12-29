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
    rest: [c_long; 24],
}

// ---------------------------------------------------------------------------
//  Reading X event fields
// ---------------------------------------------------------------------------
//
// An `XEvent` is a union of C structs. Every one of them starts with the same
// header — `int type; unsigned long serial; Bool send_event; Display *display;
// Window window;` — and on a 64-bit target each of those occupies one 8-byte
// slot, because the `int`s are padded. Reading a field therefore means knowing
// which slot it is in, and whether it is the **low or high half** of that slot:
// two adjacent `int`s share one slot.
//
// Getting this wrong does not crash. It silently returns a neighbouring
// field — a timestamp read as a coordinate, `x_root` read as a button number —
// which is why these are pure functions over a slice with tests behind them
// rather than pointer arithmetic inline in the event loop.

/// Slot holding `x` and `y` in `XMotionEvent` and `XButtonEvent`.
///
/// `type`(0) `serial`(1) `send_event`(2) `display`(3) `window`(4) `root`(5)
/// `subwindow`(6) `time`(7), then `int x, y` share slot 8.
const SLOT_XY: usize = 8;

/// Slot holding `state` and `button` in `XButtonEvent`.
///
/// After `x_root, y_root` in slot 9 come `unsigned int state` and
/// `unsigned int button`, sharing slot 10.
const SLOT_STATE_BUTTON: usize = 10;

/// Slot holding `width` and `height` in `XConfigureEvent`.
///
/// That struct has `event` and `window` where the others have `window`,
/// `root` and `subwindow`, so its layout diverges: `type`(0) `serial`(1)
/// `send_event`(2) `display`(3) `event`(4) `window`(5), `int x, y` in slot 6,
/// then `int width, height` in slot 7.
const SLOT_CONFIGURE_SIZE: usize = 7;

/// Slot holding `data.l[0]` in `XClientMessageEvent`.
///
/// `type`(0) `serial`(1) `send_event`(2) `display`(3) `window`(4)
/// `message_type`(5) `format`(6), then the data union begins at slot 7. It is
/// the field that
/// carries `WM_DELETE_WINDOW`, so reading it from the wrong slot means the
/// window's close button does nothing.
const SLOT_CLIENT_DATA0: usize = 7;

/// The low half of a slot, as a signed `int`.
const fn low(slot: c_long) -> i32 {
    slot as i32
}

/// The high half of a slot, as a signed `int`.
const fn high(slot: c_long) -> i32 {
    (slot >> 32) as i32
}

/// Pointer position from a motion or button event.
const fn event_xy(slots: &[c_long]) -> (i32, i32) {
    (low(slots[SLOT_XY]), high(slots[SLOT_XY]))
}

/// Which button a button event is about.
const fn event_button(slots: &[c_long]) -> u32 {
    high(slots[SLOT_STATE_BUTTON]) as u32
}

/// The first word of a client message's payload.
const fn client_data0(slots: &[c_long]) -> c_ulong {
    slots[SLOT_CLIENT_DATA0] as c_ulong
}

/// The new size from a configure event.
const fn configure_size(slots: &[c_long]) -> (i32, i32) {
    (low(slots[SLOT_CONFIGURE_SIZE]), high(slots[SLOT_CONFIGURE_SIZE]))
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
                let mut ev = XEvent { kind: 0, rest: [0; 24] };
                (self.lib.next_event)(self.display, std::ptr::addr_of_mut!(ev));
                // The union as slots. 25 of them: the `kind` field plus the
                // padding, which is how `XEvent` is declared above.
                let slots = std::slice::from_raw_parts(
                    std::ptr::addr_of!(ev).cast::<c_long>(),
                    1 + ev.rest.len(),
                );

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
                        let button = event_button(slots);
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
                        let (x, y) = event_xy(slots);
                        out.push(Event::MouseMoved { x, y });
                    }
                    FOCUS_IN => out.push(Event::Focused(true)),
                    FOCUS_OUT => out.push(Event::Focused(false)),
                    CONFIGURE_NOTIFY => {
                        let (width, height) = configure_size(slots);
                        let w = u32::try_from(width).unwrap_or(0);
                        let h = u32::try_from(height).unwrap_or(0);
                        if (w, h) != (self.width, self.height) && w > 0 && h > 0 {
                            self.width = w;
                            self.height = h;
                            out.push(Event::Resized { width: w, height: h });
                        }
                    }
                    CLIENT_MESSAGE => {
                        let data0 = client_data0(slots);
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

#[cfg(test)]
mod layout_tests {
    use super::*;

    /// Builds the slots of an `XEvent` by writing fields at their documented
    /// **byte** offsets, which is the only description of the layout that does
    /// not just restate the code being tested.
    fn event_with(fields: &[(usize, i64, bool)]) -> [c_long; 25] {
        let mut slots = [0_i64; 25];
        for (byte_offset, value, is_int) in fields {
            let slot = byte_offset / 8;
            let half = byte_offset % 8;
            if *is_int {
                let masked = i64::from(*value as u32);
                if half == 0 {
                    slots[slot] |= masked;
                } else {
                    slots[slot] |= masked << 32;
                }
            } else {
                slots[slot] = *value;
            }
        }
        slots
    }

    #[test]
    fn a_motion_events_coordinates_come_from_the_right_slot() {
        // XMotionEvent: `int x` at byte 64, `int y` at byte 68 — two ints
        // sharing one 8-byte slot. Reading y from the next slot returns
        // x_root, and reading x from the previous one returns a timestamp.
        let slots = event_with(&[
            (56, 0x1234_5678_9ABC, false), // time, the field that used to be read as x
            (64, 300, true),               // x
            (68, 180, true),               // y
            (72, 999, true),               // x_root, which must not be mistaken for y
        ]);
        assert_eq!(event_xy(&slots), (300, 180));
    }

    #[test]
    fn a_negative_coordinate_stays_negative() {
        // The pointer leaving the window to the left reports a negative x, and
        // reading it as unsigned turns that into four billion.
        let slots = event_with(&[(64, -12, true), (68, -34, true)]);
        assert_eq!(event_xy(&slots), (-12, -34));
    }

    #[test]
    fn a_button_number_comes_from_the_high_half_of_its_slot() {
        // XButtonEvent: `unsigned int state` at byte 80, `unsigned int button`
        // at byte 84. Reading the whole slot, or the slot before it, gives
        // state or x_root — and then Button::Left is never produced, which is
        // a mouse that does not click.
        let slots = event_with(&[
            (72, 1920, true),   // x_root
            (76, 1080, true),   // y_root
            (80, 0x0100, true), // state
            (84, 1, true),      // button: left
        ]);
        assert_eq!(event_button(&slots), 1);

        let right = event_with(&[(80, 0, true), (84, 3, true)]);
        assert_eq!(event_button(&right), 3);
    }

    #[test]
    fn every_button_this_engine_names_round_trips() {
        for (number, expected) in [(1_u32, Button::Left), (2, Button::Middle), (3, Button::Right)] {
            let slots = event_with(&[(84, i64::from(number), true)]);
            let decoded = match event_button(&slots) {
                1 => Button::Left,
                2 => Button::Middle,
                3 => Button::Right,
                other => Button::Other(other as u8),
            };
            assert_eq!(decoded, expected, "button {number}");
        }
    }

    #[test]
    fn a_configure_events_size_comes_from_the_right_slot() {
        // XConfigureEvent has `event` and `window` where the others have
        // `window`, `root` and `subwindow`, so its fields sit one slot
        // earlier: `int width` at byte 56, `int height` at byte 60.
        let slots = event_with(&[
            (48, 10, true),   // x
            (52, 20, true),   // y
            (56, 1600, true), // width
            (60, 900, true),  // height
            (64, 0, true),    // border_width, which used to be read as width
        ]);
        assert_eq!(configure_size(&slots), (1600, 900));
    }

    #[test]
    fn a_client_messages_first_word_comes_from_the_right_slot() {
        // `data.l[0]` at byte 56, after the padded `int format`. This is the
        // field carrying WM_DELETE_WINDOW: read from the wrong slot, the
        // window's close button does nothing.
        let slots = event_with(&[(40, 0xAA, false), (56, 0x0000_1234, false)]);
        assert_eq!(client_data0(&slots), 0x0000_1234);
    }

    #[test]
    fn the_halves_of_a_slot_do_not_bleed_into_each_other() {
        let slot = event_with(&[(64, -1, true), (68, 7, true)]);
        assert_eq!(low(slot[SLOT_XY]), -1);
        assert_eq!(high(slot[SLOT_XY]), 7);
    }
}
