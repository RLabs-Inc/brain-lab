//! Reusable visual components for terminal display.
//!
//! Box drawing, sparklines, histograms, progress bars, and alignment utilities.
//! All functions return `String` — callers handle printing.

use unicode_width::UnicodeWidthStr;

use crate::color;

// ────────────────────────────────────────────────────────────────
// Box Drawing
// ────────────────────────────────────────────────────────────────

/// Box header with double-line top border: `╔══ TITLE ══════════╗`
pub fn box_header(title: &str, width: usize) -> String {
    let inner = width.saturating_sub(2); // 2 for ╔ and ╗
    if title.is_empty() {
        let bar: String = std::iter::repeat_n('═', inner).collect();
        return format!("╔{bar}╗");
    }
    let label = format!(" {title} ");
    let label_w = UnicodeWidthStr::width(label.as_str());
    let remaining = inner.saturating_sub(label_w);
    let left = 2; // always 2 ═ before title
    let right = remaining.saturating_sub(left);
    let left_bar: String = std::iter::repeat_n('═', left).collect();
    let right_bar: String = std::iter::repeat_n('═', right).collect();
    format!("╔{left_bar}{label}{right_bar}╗")
}

/// Box section divider: `├─ TITLE ───────────┤`
pub fn box_section(title: &str, width: usize) -> String {
    let inner = width.saturating_sub(2); // 2 for ├ and ┤
    if title.is_empty() {
        let bar: String = std::iter::repeat_n('─', inner).collect();
        return format!("├{bar}┤");
    }
    let label = format!(" {title} ");
    let label_w = UnicodeWidthStr::width(label.as_str());
    let remaining = inner.saturating_sub(label_w);
    let left = 1; // 1 ─ before title
    let right = remaining.saturating_sub(left);
    let left_bar: String = std::iter::repeat_n('─', left).collect();
    let right_bar: String = std::iter::repeat_n('─', right).collect();
    format!("├{left_bar}{label}{right_bar}┤")
}

/// Box content line: `│ content            │` with right-padding.
pub fn box_line(content: &str, width: usize) -> String {
    let inner = width.saturating_sub(4); // 2 for │ borders + 2 for padding spaces
    let content_w = UnicodeWidthStr::width(content);
    let pad = inner.saturating_sub(content_w);
    let padding: String = std::iter::repeat_n(' ', pad).collect();
    format!("│ {content}{padding} │")
}

/// Box footer: `╚════════════════════╝`
pub fn box_footer(width: usize) -> String {
    let inner = width.saturating_sub(2);
    let bar: String = std::iter::repeat_n('═', inner).collect();
    format!("╚{bar}╝")
}

// ────────────────────────────────────────────────────────────────
// Sparklines
// ────────────────────────────────────────────────────────────────

/// Unicode block sparkline characters (8 levels).
const SPARK_CHARS: [char; 8] = [
    '\u{2581}', '\u{2582}', '\u{2583}', '\u{2584}',
    '\u{2585}', '\u{2586}', '\u{2587}', '\u{2588}',
];

/// Render a sparkline from values, sampling to fit within `width` characters.
pub fn sparkline(values: &[f32], width: usize) -> String {
    if values.is_empty() || width == 0 {
        return String::new();
    }

    let sampled = if values.len() <= width {
        values.to_vec()
    } else {
        let step = values.len() as f32 / width as f32;
        (0..width)
            .map(|i| {
                let idx = (i as f32 * step) as usize;
                values[idx.min(values.len() - 1)]
            })
            .collect()
    };

    let min = sampled.iter().cloned().fold(f32::INFINITY, f32::min);
    let max = sampled.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let range = max - min;

    sampled
        .iter()
        .map(|&v| {
            if range < f32::EPSILON {
                SPARK_CHARS[3] // middle if all same
            } else {
                let normalized = ((v - min) / range).clamp(0.0, 1.0);
                let idx = (normalized * 7.0) as usize;
                SPARK_CHARS[idx.min(7)]
            }
        })
        .collect()
}

/// Sparkline with a label prefix: `C_diff ▁▂▃▅▇█`
pub fn sparkline_labeled(label: &str, values: &[f32], width: usize) -> String {
    let prefix = format!("{label} ");
    let prefix_w = UnicodeWidthStr::width(prefix.as_str());
    let spark_width = width.saturating_sub(prefix_w);
    let spark = sparkline(values, spark_width);
    format!("{prefix}{spark}")
}

// ────────────────────────────────────────────────────────────────
// Histograms
// ────────────────────────────────────────────────────────────────

const HIST_CHARS: [char; 8] = [' ', '▏', '▎', '▍', '▌', '▋', '▊', '█'];

/// Horizontal histogram: each bin gets a labeled bar.
///
/// ```text
/// [0.0,0.1)  ████████████▌  42.3%
/// [0.1,0.2)  ██████▎        21.5%
/// ```
pub fn horizontal_histogram(bins: &[(String, f32)], width: usize) -> Vec<String> {
    if bins.is_empty() {
        return vec![];
    }

    let max_label_w = bins.iter().map(|(l, _)| UnicodeWidthStr::width(l.as_str())).max().unwrap_or(0);
    // "  XX.X%" = 7 chars for percentage, 2 for padding
    let bar_width = width.saturating_sub(max_label_w + 9);
    let max_val = bins.iter().map(|(_, v)| *v).fold(0.0_f32, f32::max);

    bins.iter()
        .map(|(label, value)| {
            let label_pad = max_label_w - UnicodeWidthStr::width(label.as_str());
            let padding: String = std::iter::repeat_n(' ', label_pad).collect();

            let ratio = if max_val > f32::EPSILON { value / max_val } else { 0.0 };
            let full_blocks = (ratio * bar_width as f32) as usize;
            let remainder = ((ratio * bar_width as f32 - full_blocks as f32) * 8.0) as usize;

            let mut bar: String = std::iter::repeat_n('█', full_blocks).collect();
            if remainder > 0 && remainder < 8 {
                bar.push(HIST_CHARS[remainder]);
            }
            let bar_pad = bar_width.saturating_sub(UnicodeWidthStr::width(bar.as_str()));
            let bar_padding: String = std::iter::repeat_n(' ', bar_pad).collect();

            let pct = value * 100.0;
            format!("{label}{padding}  {bar}{bar_padding}  {pct:5.1}%")
        })
        .collect()
}

/// Weight distribution histogram with 6 fixed bins.
pub fn weight_distribution(mean: f32, std: f32, min: f32, max: f32, active: usize, total: usize, width: usize) -> Vec<String> {
    let pct = if total > 0 { active as f64 / total as f64 * 100.0 } else { 0.0 };
    let header = format!(
        "Weights: μ={:.4} σ={:.4} [{:.4}, {:.4}] active={}/{} ({:.1}%)",
        mean, std, min, max, active, total, pct
    );

    // Approximate a normal distribution with 6 bins using mean/std
    let bins = if std > f32::EPSILON {
        let edges = [
            mean - 2.0 * std,
            mean - std,
            mean - 0.5 * std,
            mean + 0.5 * std,
            mean + std,
            mean + 2.0 * std,
        ];
        // Approximate counts from normal CDF
        let fractions = [0.023, 0.136, 0.341, 0.341, 0.136, 0.023];
        (0..6).map(|i| {
            let label = format!("[{:.3},{:.3})", edges[i.min(5)], edges[(i + 1).min(5)]);
            (label, fractions[i])
        }).collect::<Vec<_>>()
    } else {
        vec![(format!("[{:.3},{:.3})", mean, mean), 1.0)]
    };

    let mut lines = vec![header];
    lines.extend(horizontal_histogram(&bins, width));
    lines
}

// ────────────────────────────────────────────────────────────────
// Progress Bars
// ────────────────────────────────────────────────────────────────

/// Chemical progress bar: `DA  +0.24  ████░░░░`
pub fn chemical_bar(label: &str, value: f32, max: f32, width: usize) -> String {
    let val_str = format!("{:+.2}", value);
    // "XX  +0.00  " = label + spacing + value + spacing
    let prefix = format!("{:<4} {:<6} ", label, val_str);
    let prefix_w = UnicodeWidthStr::width(prefix.as_str());
    let bar_width = width.saturating_sub(prefix_w);

    let ratio = if max.abs() > f32::EPSILON {
        (value.abs() / max).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let filled = (ratio * bar_width as f32) as usize;
    let empty = bar_width.saturating_sub(filled);

    let filled_str: String = std::iter::repeat_n('█', filled).collect();
    let empty_str: String = std::iter::repeat_n('░', empty).collect();

    let bar = if value >= 0.0 {
        format!("{}{}", color::green(&filled_str), color::dim(&empty_str))
    } else {
        format!("{}{}", color::red(&filled_str), color::dim(&empty_str))
    };

    format!("{prefix}{bar}")
}

/// Accuracy progress bar with color gradient: green >70%, yellow 30-70%, red <30%.
pub fn accuracy_bar(accuracy: f32, width: usize) -> String {
    let pct_str = format!("{:5.1}%", accuracy * 100.0);
    let prefix = format!("Accuracy {pct_str} ");
    let prefix_w = UnicodeWidthStr::width(prefix.as_str());
    let bar_width = width.saturating_sub(prefix_w);

    let filled = (accuracy.clamp(0.0, 1.0) * bar_width as f32) as usize;
    let empty = bar_width.saturating_sub(filled);

    let filled_str: String = std::iter::repeat_n('█', filled).collect();
    let empty_str: String = std::iter::repeat_n('░', empty).collect();

    let colored_filled = if accuracy >= 0.7 {
        color::bold_green(&filled_str)
    } else if accuracy >= 0.3 {
        color::bold_yellow(&filled_str)
    } else {
        color::bold_red(&filled_str)
    };

    format!("{prefix}{colored_filled}{}", color::dim(&empty_str))
}

// ────────────────────────────────────────────────────────────────
// Alignment
// ────────────────────────────────────────────────────────────────

/// Color-coded Want/Got comparison. Both lines padded to equal length.
///
/// Returns a pair of strings: (want_line, got_line)
pub fn aligned_comparison(want: &str, got: &str, width: usize) -> (String, String) {
    let max_len = want.chars().count().max(got.chars().count());
    let display_len = max_len.min(width);

    let want_padded: String = want.chars().chain(std::iter::repeat(' ')).take(display_len).collect();
    let got_padded: String = got.chars().chain(std::iter::repeat(' ')).take(display_len).collect();

    // Color each Got character: green if matches, red if not
    let colored_got: String = got_padded
        .chars()
        .zip(want_padded.chars())
        .map(|(g, w)| {
            let s = g.to_string();
            if g == w { color::green(&s) } else { color::red(&s) }
        })
        .collect();

    let want_line = format!("Want: \"{}\"", color::cyan(&want_padded));
    let got_line = format!(" Got: \"{}\"", colored_got);

    (want_line, got_line)
}

/// Generation display: colored seed + generated text with per-char confidence coloring.
///
/// High confidence (>0.5) → bright, medium (0.2-0.5) → normal, low (<0.2) → dim.
pub fn generation_display(seed: &str, generated: &str, confidences: &[f32]) -> String {
    let seed_colored = color::cyan(seed);

    let gen_colored: String = generated
        .chars()
        .enumerate()
        .map(|(i, ch)| {
            let s = ch.to_string();
            let conf = confidences.get(i).copied().unwrap_or(0.0);
            if conf >= 0.5 {
                color::bold_green(&s)
            } else if conf >= 0.2 {
                color::white(&s)
            } else {
                color::dim(&s)
            }
        })
        .collect();

    format!("Gen: \"{seed_colored}{gen_colored}\"")
}

// ────────────────────────────────────────────────────────────────
// Tests
// ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Strip ANSI escape codes from a string for clean assertions.
    fn strip_ansi(s: &str) -> String {
        let mut result = String::new();
        let mut chars = s.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '\x1b' {
                // Skip until 'm'
                while let Some(&next) = chars.peek() {
                    chars.next();
                    if next == 'm' { break; }
                }
            } else {
                result.push(c);
            }
        }
        result
    }

    // ── Box Drawing ──

    #[test]
    fn box_header_correct_width() {
        let h = box_header("TITLE", 40);
        assert!(h.starts_with('╔'));
        assert!(h.ends_with('╗'));
        assert_eq!(UnicodeWidthStr::width(h.as_str()), 40);
    }

    #[test]
    fn box_header_empty_title() {
        let h = box_header("", 30);
        assert!(h.starts_with('╔'));
        assert!(h.ends_with('╗'));
        assert!(!h.contains(' '));
        assert_eq!(UnicodeWidthStr::width(h.as_str()), 30);
    }

    #[test]
    fn box_section_correct_width() {
        let s = box_section("Network", 40);
        assert!(s.starts_with('├'));
        assert!(s.ends_with('┤'));
        assert_eq!(UnicodeWidthStr::width(s.as_str()), 40);
    }

    #[test]
    fn box_line_correct_width() {
        let l = box_line("hello world", 40);
        assert!(l.starts_with('│'));
        assert!(l.ends_with('│'));
        assert_eq!(UnicodeWidthStr::width(l.as_str()), 40);
    }

    #[test]
    fn box_footer_correct_width() {
        let f = box_footer(40);
        assert!(f.starts_with('╚'));
        assert!(f.ends_with('╝'));
        assert_eq!(UnicodeWidthStr::width(f.as_str()), 40);
    }

    #[test]
    fn box_line_content_preserved() {
        let l = box_line("test content", 40);
        assert!(l.contains("test content"));
    }

    // ── Sparklines ──

    #[test]
    fn sparkline_empty_input() {
        assert_eq!(sparkline(&[], 10), "");
    }

    #[test]
    fn sparkline_zero_width() {
        assert_eq!(sparkline(&[1.0, 2.0], 0), "");
    }

    #[test]
    fn sparkline_ascending() {
        let values: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let s = sparkline(&values, 8);
        let chars: Vec<char> = s.chars().collect();
        assert_eq!(chars.len(), 8);
        assert_eq!(chars[0], SPARK_CHARS[0]); // lowest
        assert_eq!(chars[7], SPARK_CHARS[7]); // highest
    }

    #[test]
    fn sparkline_constant_values() {
        let values = vec![5.0; 10];
        let s = sparkline(&values, 10);
        assert!(s.chars().all(|c| c == SPARK_CHARS[3]));
    }

    #[test]
    fn sparkline_downsamples() {
        let values: Vec<f32> = (0..100).map(|i| i as f32).collect();
        let s = sparkline(&values, 10);
        assert_eq!(s.chars().count(), 10);
    }

    #[test]
    fn sparkline_labeled_has_prefix() {
        let s = sparkline_labeled("C_diff", &[1.0, 2.0, 3.0], 20);
        assert!(s.starts_with("C_diff "));
    }

    // ── Histograms ──

    #[test]
    fn histogram_empty_bins() {
        let result = horizontal_histogram(&[], 60);
        assert!(result.is_empty());
    }

    #[test]
    fn histogram_single_bin() {
        let bins = vec![("test".to_string(), 0.5)];
        let result = horizontal_histogram(&bins, 40);
        assert_eq!(result.len(), 1);
        assert!(result[0].contains("test"));
        assert!(result[0].contains("50.0%"));
    }

    #[test]
    fn histogram_multiple_bins() {
        let bins = vec![
            ("[0,1)".to_string(), 0.4),
            ("[1,2)".to_string(), 0.35),
            ("[2,3)".to_string(), 0.25),
        ];
        let result = horizontal_histogram(&bins, 60);
        assert_eq!(result.len(), 3);
        assert!(result[0].contains("40.0%"));
    }

    #[test]
    fn weight_distribution_has_header() {
        let lines = weight_distribution(0.05, 0.03, 0.001, 0.8, 7000, 10000, 60);
        assert!(!lines.is_empty());
        assert!(lines[0].contains("Weights:"));
        assert!(lines[0].contains("μ="));
    }

    // ── Progress Bars ──

    #[test]
    fn chemical_bar_positive_value() {
        let bar = chemical_bar("DA", 0.24, 1.0, 40);
        let plain = strip_ansi(&bar);
        assert!(plain.starts_with("DA"));
        assert!(plain.contains("+0.24"));
        assert!(plain.contains('█'));
    }

    #[test]
    fn chemical_bar_negative_value() {
        let bar = chemical_bar("5HT", -0.30, 1.0, 40);
        let plain = strip_ansi(&bar);
        assert!(plain.contains("-0.30"));
        assert!(plain.contains('█'));
    }

    #[test]
    fn chemical_bar_zero_max() {
        let bar = chemical_bar("NE", 0.0, 0.0, 40);
        let plain = strip_ansi(&bar);
        assert!(plain.contains('░'));
        assert!(!plain.contains('█'));
    }

    #[test]
    fn accuracy_bar_high_accuracy() {
        let bar = accuracy_bar(0.85, 50);
        let plain = strip_ansi(&bar);
        assert!(plain.contains("85.0%"));
        assert!(plain.contains('█'));
    }

    #[test]
    fn accuracy_bar_zero() {
        let bar = accuracy_bar(0.0, 50);
        let plain = strip_ansi(&bar);
        assert!(plain.contains("0.0%"));
        assert!(!plain.contains('█'));
    }

    // ── Alignment ──

    #[test]
    fn aligned_comparison_equal_length() {
        let (want, got) = aligned_comparison("rabbit", "rabbxt", 40);
        let want_plain = strip_ansi(&want);
        let got_plain = strip_ansi(&got);
        assert!(want_plain.contains("rabbit"));
        assert!(got_plain.contains("rabbxt"));
    }

    #[test]
    fn aligned_comparison_different_lengths() {
        let (want, got) = aligned_comparison("short", "longer text", 40);
        let want_plain = strip_ansi(&want);
        let got_plain = strip_ansi(&got);
        assert!(want_plain.contains("Want:"));
        assert!(got_plain.contains("Got:"));
    }

    #[test]
    fn aligned_comparison_unicode_safe() {
        let (want, got) = aligned_comparison("café", "cafe", 40);
        let want_plain = strip_ansi(&want);
        let got_plain = strip_ansi(&got);
        assert!(want_plain.contains("café"));
        assert!(got_plain.contains("cafe"));
    }

    // ── Generation Display ──

    #[test]
    fn generation_display_with_confidences() {
        let result = generation_display("rab", "bit", &[0.8, 0.3, 0.1]);
        let plain = strip_ansi(&result);
        assert!(plain.starts_with("Gen: \""));
        assert!(plain.contains("rab"));
        assert!(plain.contains("bit"));
    }

    #[test]
    fn generation_display_empty_confidences() {
        let result = generation_display("the", " cat", &[]);
        let plain = strip_ansi(&result);
        assert!(plain.contains("the"));
        assert!(plain.contains("cat"));
    }
}
