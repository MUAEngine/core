// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Chrome Trace Event export.
//!
//! The format is a JSON array of events that `chrome://tracing`, Perfetto and
//! several standalone viewers all read. Writing it means the engine ships a
//! flame graph without shipping a flame-graph viewer — which is the right
//! trade for a project with no appetite for a GUI dependency.
//!
//! Only the "complete event" form (`ph: "X"`) is emitted: one record per scope
//! with a start and a duration. Begin/end pairs would halve the file size and
//! double the ways a truncated file can confuse a viewer.

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;

use crate::registry;

/// A trace, ready to write.
pub struct ChromeTrace {
    json: String,
    events: usize,
}

impl ChromeTrace {
    /// Builds a trace from everything recorded since the last export.
    ///
    /// **This drains the events**, so two consecutive calls do not produce the
    /// same file — holding them would grow without bound, and a profiler that
    /// leaks is a profiler that gets turned off.
    #[must_use]
    pub fn capture() -> Self {
        let events = registry::take_events();
        let mut json = String::with_capacity(events.len() * 128 + 64);
        json.push_str("{\"traceEvents\":[\n");
        for (i, event) in events.iter().enumerate() {
            if i > 0 {
                json.push_str(",\n");
            }
            // Microseconds, as the format requires; nanoseconds are silently
            // misread as microseconds by every viewer, which produces a trace
            // that looks a thousand times too slow.
            let start_us = event.start_nanos as f64 / 1000.0;
            let duration_us = event.duration_nanos as f64 / 1000.0;
            let _ = write!(
                json,
                "{{\"name\":\"{}\",\"cat\":\"mua\",\"ph\":\"X\",\"ts\":{start_us:.3},\
                 \"dur\":{duration_us:.3},\"pid\":1,\"tid\":{},\"args\":{{\"frame\":{}}}}}",
                escape(event.name),
                event.thread,
                event.frame
            );
        }
        json.push_str("\n],\"displayTimeUnit\":\"ms\"}\n");
        Self { json, events: events.len() }
    }

    /// How many events it holds.
    #[must_use]
    pub fn event_count(&self) -> usize {
        self.events
    }

    /// The JSON.
    #[must_use]
    pub fn json(&self) -> &str {
        &self.json
    }

    /// Writes it to a file.
    ///
    /// # Errors
    ///
    /// Returns the underlying I/O error.
    pub fn write(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        let mut file = std::fs::File::create(path)?;
        file.write_all(self.json.as_bytes())
    }
}

/// Escapes a scope name for JSON.
///
/// Scope names are `&'static str` written by hand, so a quote in one is a
/// mistake rather than an attack — but an unescaped one produces a file that
/// every viewer rejects with a parse error a hundred lines from the cause.
fn escape(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for c in name.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Captures a trace and writes it to `path`.
///
/// # Errors
///
/// Returns the underlying I/O error.
pub fn write_chrome_trace(path: impl AsRef<Path>) -> std::io::Result<usize> {
    let trace = ChromeTrace::capture();
    trace.write(path)?;
    Ok(trace.event_count())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_with_json_syntax_in_them_are_escaped() {
        // An unescaped quote produces a file every viewer rejects, with a parse
        // error a hundred lines from the cause.
        assert_eq!(escape("plain"), "plain");
        assert_eq!(escape("a\"b"), "a\\\"b");
        assert_eq!(escape("a\\b"), "a\\\\b");
        assert_eq!(escape("a\nb"), "a\\nb");
        assert_eq!(escape("a\u{1}b"), "a\\u0001b");
    }

    #[test]
    fn an_empty_trace_is_still_valid_json() {
        // A viewer handed a truncated file says nothing useful, so the empty
        // case has to produce a complete document.
        crate::reset();
        let trace = ChromeTrace::capture();
        assert_eq!(trace.event_count(), 0);
        assert!(trace.json().starts_with("{\"traceEvents\":["));
        assert!(trace.json().trim_end().ends_with('}'));
    }
}
