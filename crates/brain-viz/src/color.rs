//! ANSI terminal color support for experiment display.
//!
//! Raw escape codes composed directly with `format!` strings.
//! No external dependencies. Falls back to plain text on non-TTY or `--no-color`.

use std::sync::atomic::{AtomicBool, Ordering};

/// Global color toggle. Set once at startup, read everywhere.
static COLOR_ENABLED: AtomicBool = AtomicBool::new(true);

/// Detect TTY and enable/disable colors accordingly.
///
/// Call once at startup before any display output.
pub fn init_color() {
    use std::io::IsTerminal;
    COLOR_ENABLED.store(std::io::stdout().is_terminal(), Ordering::Relaxed);
}

/// Force-disable colors (for `--no-color` flag).
pub fn disable_color() {
    COLOR_ENABLED.store(false, Ordering::Relaxed);
}

/// Check if colors are currently enabled.
pub fn is_color_enabled() -> bool {
    COLOR_ENABLED.load(Ordering::Relaxed)
}

// ────────────────────────────────────────────────────────────────
// ANSI wrappers
// ────────────────────────────────────────────────────────────────

fn wrap(code: &str, s: &str) -> String {
    if COLOR_ENABLED.load(Ordering::Relaxed) {
        format!("\x1b[{code}m{s}\x1b[0m")
    } else {
        s.to_string()
    }
}

pub fn bold(s: &str) -> String { wrap("1", s) }
pub fn dim(s: &str) -> String { wrap("2", s) }
pub fn red(s: &str) -> String { wrap("31", s) }
pub fn green(s: &str) -> String { wrap("32", s) }
pub fn yellow(s: &str) -> String { wrap("33", s) }
pub fn cyan(s: &str) -> String { wrap("36", s) }
pub fn white(s: &str) -> String { wrap("37", s) }
pub fn bold_green(s: &str) -> String { wrap("1;32", s) }
pub fn bold_red(s: &str) -> String { wrap("1;31", s) }
pub fn bold_cyan(s: &str) -> String { wrap("1;36", s) }
pub fn bold_yellow(s: &str) -> String { wrap("1;33", s) }

// ────────────────────────────────────────────────────────────────
// Trend detection
// ────────────────────────────────────────────────────────────────

/// Pick a color function based on whether a value improved, declined, or held steady.
///
/// Returns green if `current` exceeds `previous` by more than `threshold`,
/// red if it declined by more than `threshold`, dim if stable.
pub fn trend_color(current: f32, previous: f32, threshold: f32) -> fn(&str) -> String {
    let delta = current - previous;
    if delta > threshold {
        green
    } else if delta < -threshold {
        red
    } else {
        dim
    }
}

/// Format a trend arrow based on current vs previous value.
pub fn trend_arrow(current: f64, previous: f64) -> &'static str {
    if current > previous * 1.001 {
        "↑"
    } else if current < previous * 0.999 {
        "↓"
    } else {
        "→"
    }
}

// ────────────────────────────────────────────────────────────────
// Progress bar
// ────────────────────────────────────────────────────────────────

/// Build a colored progress bar: cyan filled, dim unfilled.
pub fn colored_bar(progress: f32, width: usize) -> String {
    let filled = (progress * width as f32) as usize;
    let filled_str: String = (0..filled).map(|_| '#').collect();
    let empty_str: String = (0..width.saturating_sub(filled)).map(|_| '.').collect();
    format!("{}{}", cyan(&filled_str), dim(&empty_str))
}

// ────────────────────────────────────────────────────────────────
// Prediction coloring
// ────────────────────────────────────────────────────────────────

/// Color a single prediction triplet: green if correct, red if wrong.
pub fn color_pred_triplet(inp: char, pred: char, correct: bool) -> String {
    let inp_ch = if inp == ' ' { '_' } else { inp };
    let pred_ch = if pred == ' ' { '_' } else { pred };
    let mark = if correct { '+' } else { '.' };
    let triplet = format!("{}{}{}", inp_ch, pred_ch, mark);
    if correct { green(&triplet) } else { red(&triplet) }
}

/// Color a "Got" string: green chars that match expected, red chars that don't.
pub fn color_got_string(predicted: &str, expected: &str) -> String {
    predicted
        .chars()
        .zip(expected.chars().chain(std::iter::repeat_n('\0', predicted.len())))
        .map(|(p, e)| {
            let s = p.to_string();
            if p == e { green(&s) } else { red(&s) }
        })
        .collect()
}

/// Color a generation string: cyan for seed, white for generated.
pub fn color_gen_string(seed: &str, generated: &str) -> String {
    format!("{}{}", cyan(seed), white(generated))
}

// ────────────────────────────────────────────────────────────────
// Numeric formatting helpers
// ────────────────────────────────────────────────────────────────

/// Format a count with K/M suffix, colored by a function.
pub fn format_count(n: u32) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{}K", n / 1_000)
    } else {
        format!("{}", n)
    }
}

// ────────────────────────────────────────────────────────────────
// Tests
// ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Serialize tests that toggle the global COLOR_ENABLED flag.
    static COLOR_LOCK: Mutex<()> = Mutex::new(());

    /// Force colors on for test assertions.
    fn with_color<F: FnOnce()>(f: F) {
        let _lock = COLOR_LOCK.lock().unwrap();
        COLOR_ENABLED.store(true, Ordering::Relaxed);
        f();
    }

    /// Force colors off for test assertions.
    fn without_color<F: FnOnce()>(f: F) {
        let _lock = COLOR_LOCK.lock().unwrap();
        COLOR_ENABLED.store(false, Ordering::Relaxed);
        f();
    }

    // ── ANSI code correctness ──

    #[test]
    fn color_functions_produce_correct_ansi() {
        with_color(|| {
            assert_eq!(bold("x"), "\x1b[1mx\x1b[0m");
            assert_eq!(dim("x"), "\x1b[2mx\x1b[0m");
            assert_eq!(red("x"), "\x1b[31mx\x1b[0m");
            assert_eq!(green("x"), "\x1b[32mx\x1b[0m");
            assert_eq!(yellow("x"), "\x1b[33mx\x1b[0m");
            assert_eq!(cyan("x"), "\x1b[36mx\x1b[0m");
            assert_eq!(white("x"), "\x1b[37mx\x1b[0m");
            assert_eq!(bold_green("x"), "\x1b[1;32mx\x1b[0m");
            assert_eq!(bold_red("x"), "\x1b[1;31mx\x1b[0m");
            assert_eq!(bold_cyan("x"), "\x1b[1;36mx\x1b[0m");
            assert_eq!(bold_yellow("x"), "\x1b[1;33mx\x1b[0m");
        });
    }

    // ── Color disabled produces plain text ──

    #[test]
    fn colors_disabled_produce_plain_text() {
        without_color(|| {
            assert_eq!(bold("hello"), "hello");
            assert_eq!(dim("hello"), "hello");
            assert_eq!(red("hello"), "hello");
            assert_eq!(green("hello"), "hello");
            assert_eq!(yellow("hello"), "hello");
            assert_eq!(cyan("hello"), "hello");
            assert_eq!(white("hello"), "hello");
            assert_eq!(bold_green("hello"), "hello");
            assert_eq!(bold_red("hello"), "hello");
            assert_eq!(bold_cyan("hello"), "hello");
            assert_eq!(bold_yellow("hello"), "hello");
        });
    }

    // ── Trend color detection ──

    #[test]
    fn trend_color_improving() {
        let f = trend_color(1.0, 0.5, 0.01);
        // Should be green (the function pointer)
        with_color(|| {
            assert_eq!(f("x"), green("x"));
        });
    }

    #[test]
    fn trend_color_declining() {
        let f = trend_color(0.5, 1.0, 0.01);
        with_color(|| {
            assert_eq!(f("x"), red("x"));
        });
    }

    #[test]
    fn trend_color_stable() {
        let f = trend_color(1.0, 1.005, 0.01);
        with_color(|| {
            assert_eq!(f("x"), dim("x"));
        });
    }

    // ── Trend arrows ──

    #[test]
    fn trend_arrow_directions() {
        assert_eq!(trend_arrow(1.1, 1.0), "↑");
        assert_eq!(trend_arrow(0.9, 1.0), "↓");
        assert_eq!(trend_arrow(1.0, 1.0), "→");
    }

    // ── Progress bar ──

    #[test]
    fn colored_bar_full_and_empty() {
        with_color(|| {
            let full = colored_bar(1.0, 10);
            assert!(full.contains("##########"));
            assert!(!full.contains('.'));

            let empty = colored_bar(0.0, 10);
            assert!(empty.contains(".........."));
            assert!(!empty.contains('#'));
        });
    }

    #[test]
    fn colored_bar_half() {
        with_color(|| {
            let half = colored_bar(0.5, 10);
            assert!(half.contains("#####"));
            assert!(half.contains("....."));
        });
    }

    #[test]
    fn colored_bar_no_color() {
        without_color(|| {
            let bar = colored_bar(0.5, 10);
            assert_eq!(bar, "#####.....");
            assert!(!bar.contains("\x1b"));
        });
    }

    // ── Prediction coloring ──

    #[test]
    fn pred_triplet_correct_is_green() {
        with_color(|| {
            let s = color_pred_triplet('a', 'b', true);
            assert!(s.starts_with("\x1b[32m")); // green
        });
    }

    #[test]
    fn pred_triplet_wrong_is_red() {
        with_color(|| {
            let s = color_pred_triplet('a', 'b', false);
            assert!(s.starts_with("\x1b[31m")); // red
        });
    }

    #[test]
    fn pred_triplet_space_becomes_underscore() {
        without_color(|| {
            let s = color_pred_triplet(' ', ' ', true);
            assert!(s.contains('_'));
        });
    }

    // ── Got string coloring ──

    #[test]
    fn got_string_matches_green_mismatches_red() {
        with_color(|| {
            let result = color_got_string("ab", "ac");
            // 'a' matches → green, 'b' != 'c' → red
            assert!(result.contains("\x1b[32m"));
            assert!(result.contains("\x1b[31m"));
        });
    }

    #[test]
    fn got_string_no_color() {
        without_color(|| {
            let result = color_got_string("abc", "abc");
            assert_eq!(result, "abc");
        });
    }

    // ── Gen string coloring ──

    #[test]
    fn gen_string_seed_cyan_generated_white() {
        with_color(|| {
            let result = color_gen_string("the", " cat");
            assert!(result.contains("\x1b[36m")); // cyan
            assert!(result.contains("\x1b[37m")); // white
        });
    }

    // ── Format count ──

    #[test]
    fn format_count_units() {
        assert_eq!(format_count(42), "42");
        assert_eq!(format_count(1500), "1K");
        assert_eq!(format_count(2_500_000), "2.5M");
    }

    // ── disable_color ──

    #[test]
    fn disable_color_produces_plain_text() {
        with_color(|| {
            assert!(is_color_enabled());
            disable_color();
            assert!(!is_color_enabled());
            assert_eq!(red("test"), "test");
            assert!(!red("test").contains("\x1b"));
        });
    }
}
