// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Platform errors.

/// Something platform setup can fail with.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PlatformError {
    /// No window backend exists for this platform.
    Unsupported {
        /// The platform, from `std::env::consts::OS`.
        platform: &'static str,
        /// What is missing.
        detail: String,
    },
    /// A platform library could not be loaded.
    LibraryNotFound {
        /// The library's filename.
        library: &'static str,
        /// What the loader reported.
        detail: String,
    },
    /// There is no display server to connect to.
    NoDisplay {
        /// What was tried.
        detail: String,
    },
    /// The window could not be created.
    WindowCreationFailed {
        /// What went wrong.
        detail: String,
    },
}

impl std::fmt::Display for PlatformError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported { platform, detail } => write!(
                f,
                "windowing is not supported on {platform}: {detail}. \
                 Run headless, or build for a supported platform."
            ),
            Self::LibraryNotFound { library, detail } => write!(
                f,
                "could not load {library}: {detail}. \
                 Install the system package that provides it, or run headless."
            ),
            Self::NoDisplay { detail } => write!(
                f,
                "no display server available: {detail}. \
                 This is normal over SSH or in a container — run headless instead."
            ),
            Self::WindowCreationFailed { detail } => {
                write!(f, "could not create a window: {detail}")
            }
        }
    }
}

impl std::error::Error for PlatformError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_name_the_remedy() {
        let e = PlatformError::NoDisplay { detail: "DISPLAY is unset".to_owned() };
        let msg = e.to_string();
        assert!(msg.contains("DISPLAY is unset"), "{msg}");
        assert!(msg.contains("headless"), "should suggest the headless path: {msg}");
    }

    #[test]
    fn is_a_std_error() {
        fn assert_error<E: std::error::Error>(_: &E) {}
        assert_error(&PlatformError::NoDisplay { detail: String::new() });
    }
}
