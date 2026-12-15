//! Terminal layout detection and display mode selection.
//!
//! Detects terminal width and selects an appropriate layout mode.
//! Falls back to 120 columns when terminal size cannot be determined.

/// Layout mode based on terminal width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutMode {
    /// Narrow terminals (<100 columns). Minimal decoration, short labels.
    Compact,
    /// Standard terminals (100-140 columns). Full box drawing, standard labels.
    Normal,
    /// Wide terminals (>140 columns). Full decoration with extra detail columns.
    Wide,
}

impl LayoutMode {
    /// Select layout mode from a terminal width in columns.
    pub fn from_width(width: usize) -> Self {
        if width < 100 {
            LayoutMode::Compact
        } else if width <= 140 {
            LayoutMode::Normal
        } else {
            LayoutMode::Wide
        }
    }
}

/// Default display width when terminal size cannot be determined.
const DEFAULT_WIDTH: usize = 120;

/// Detect terminal width, falling back to 120 columns.
pub fn terminal_width() -> usize {
    terminal_size::terminal_size()
        .map(|(w, _)| w.0 as usize)
        .unwrap_or(DEFAULT_WIDTH)
}

/// Detect terminal width and return the corresponding layout mode.
pub fn detect_layout() -> (usize, LayoutMode) {
    let width = terminal_width();
    (width, LayoutMode::from_width(width))
}

// ────────────────────────────────────────────────────────────────
// Tests
// ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_compact_below_100() {
        assert_eq!(LayoutMode::from_width(80), LayoutMode::Compact);
        assert_eq!(LayoutMode::from_width(99), LayoutMode::Compact);
    }

    #[test]
    fn layout_normal_100_to_140() {
        assert_eq!(LayoutMode::from_width(100), LayoutMode::Normal);
        assert_eq!(LayoutMode::from_width(120), LayoutMode::Normal);
        assert_eq!(LayoutMode::from_width(140), LayoutMode::Normal);
    }

    #[test]
    fn layout_wide_above_140() {
        assert_eq!(LayoutMode::from_width(141), LayoutMode::Wide);
        assert_eq!(LayoutMode::from_width(200), LayoutMode::Wide);
    }

    #[test]
    fn layout_boundary_values() {
        assert_eq!(LayoutMode::from_width(0), LayoutMode::Compact);
        assert_eq!(LayoutMode::from_width(usize::MAX), LayoutMode::Wide);
    }

    #[test]
    fn terminal_width_returns_positive() {
        // In test environment, terminal_size may return None → falls back to 120
        let width = terminal_width();
        assert!(width > 0);
    }

    #[test]
    fn detect_layout_returns_consistent_pair() {
        let (width, mode) = detect_layout();
        assert_eq!(mode, LayoutMode::from_width(width));
    }
}
