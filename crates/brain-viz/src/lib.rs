//! # Brain Viz
//!
//! Terminal visualization for the Brain Lab.
//!
//! Provides box-drawn displays, sparklines, histograms, progress bars,
//! streaming epoch output, and color-coded alignment for experiment results.

pub mod color;
pub mod components;
pub mod layout;
pub mod experiment;
pub mod streaming;

pub use color::{
    init_color, disable_color, is_color_enabled,
    bold, dim, red, green, yellow, cyan, white,
    bold_green, bold_red, bold_cyan, bold_yellow,
    trend_color, trend_arrow, colored_bar,
    color_pred_triplet, color_got_string, color_gen_string,
    format_count,
};
pub use components::{
    box_header, box_section, box_line, box_footer,
    sparkline, sparkline_labeled,
    horizontal_histogram, weight_distribution,
    chemical_bar, accuracy_bar,
    aligned_comparison, generation_display,
};
pub use layout::{LayoutMode, terminal_width, detect_layout};
pub use experiment::{
    DisplayMode, ExperimentDisplay, EpochRow,
    PlasticityDisplay, NeurogenesisDisplay,
    WeightDisplay, ChemistryDisplay, AutonomyDisplay,
    GenerationResult, VerifyResult, VerifySummary,
    format_duration, cross_validate, print_generation, print_verify_summary,
};
pub use streaming::{
    StreamingDisplay, HeaderConfig, EpochDisplayData,
    GenerationDisplayData, CharPrediction, BestGeneration,
    NetworkSnapshot, SummaryData,
    ContinuousHeaderConfig, ContinuousDisplayData, ContinuousSummaryData,
    format_number, format_compact,
};
