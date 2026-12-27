// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Input and window events.

/// Something that happened to the window or its input devices.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Event {
    /// The user asked to close the window. The engine decides whether to obey.
    CloseRequested,
    /// The client area changed size.
    Resized {
        /// New width in pixels.
        width: u32,
        /// New height in pixels.
        height: u32,
    },
    /// A key went down. Auto-repeat produces repeated events.
    KeyDown(Key),
    /// A key came up.
    KeyUp(Key),
    /// The pointer moved, in client-area pixels with the origin top-left.
    MouseMoved {
        /// X in pixels from the left edge.
        x: i32,
        /// Y in pixels from the top edge.
        y: i32,
    },
    /// A mouse button went down.
    MouseDown(Button),
    /// A mouse button came up.
    MouseUp(Button),
    /// The wheel moved. Positive is away from the user.
    MouseWheel {
        /// Notches scrolled.
        delta: f32,
    },
    /// The window gained or lost keyboard focus.
    Focused(bool),
}

/// A mouse button.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Button {
    /// Primary button.
    Left,
    /// Tertiary button.
    Middle,
    /// Secondary button.
    Right,
    /// Any other button, by platform index.
    Other(u8),
}

/// Generates [`Key`] with a doc comment on every variant.
///
/// `missing_docs` is denied workspace-wide, and writing 48 near-identical doc
/// comments by hand would be noise that hides the few variants that genuinely
/// need explanation.
macro_rules! keys {
    (
        $(#[$meta:meta])*
        pub enum $name:ident {
            $( $(#[doc = $doc:expr])? $variant:ident $(( $ty:ty ))? ),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        pub enum $name {
            $(
                #[doc = concat!("The ", stringify!($variant), " key.")]
                $( #[doc = ""] #[doc = $doc] )?
                $variant $(( $ty ))?,
            )+
        }
    };
}

keys! {
    /// A keyboard key, identified by **physical position** rather than by the
    /// character it produces.
    ///
    /// Position rather than character so that WASD stays in the same place on
    /// an AZERTY keyboard — which is what a game wants, and what a text field
    /// does not. Text input is a separate concern and is not handled here yet.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    #[non_exhaustive]
    pub enum Key {
        A, B, C, D, E, F, G, H, I, J, K, L, M,
        N, O, P, Q, R, S, T, U, V, W, X, Y, Z,
        #[doc = "Number-row 0, not the numpad."]
        Num0,
        Num1, Num2, Num3, Num4, Num5, Num6, Num7, Num8, Num9,
        Left, Right, Up, Down,
        Escape, Space, Enter, Tab, Backspace,
        #[doc = "Either shift key; left and right are not distinguished yet."]
        Shift,
        #[doc = "Either control key."]
        Control,
        #[doc = "Either alt key."]
        Alt,
        F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12,
        #[doc = "A key with no mapping yet, carrying its raw platform keysym so the gap is visible in a log rather than silently dropped."]
        Unknown(u32),
    }
}

impl Key {
    /// `true` when this key has a known mapping.
    #[inline]
    #[must_use]
    pub const fn is_known(self) -> bool {
        !matches!(self, Self::Unknown(_))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_keys_are_distinguishable() {
        assert!(Key::A.is_known());
        assert!(!Key::Unknown(999).is_known());
        assert_ne!(Key::Unknown(1), Key::Unknown(2));
    }

    #[test]
    fn events_compare_by_value() {
        assert_eq!(Event::KeyDown(Key::W), Event::KeyDown(Key::W));
        assert_ne!(Event::KeyDown(Key::W), Event::KeyUp(Key::W));
        assert_eq!(
            Event::Resized { width: 800, height: 600 },
            Event::Resized { width: 800, height: 600 }
        );
    }
}
