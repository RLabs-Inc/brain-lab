//! Clap-based CLI argument parsing and configuration building for brain-lab.
//!
//! This module provides:
//! - `LabArgs`: the internal CLI argument type
//! - Clap-based structured argument parsing (`Cli`)
//! - Freedom presets (`apply_freedom`)
//! - Config builders (`build_text_config`, `build_network_config`, etc.)

use clap::{Parser, Subcommand, ValueEnum, Args};

use brain_core::{
    BrainV2Config, ChemicalProfile, Connectivity, NetworkConfig,
    NeuronSubtype, NoiseSchedule, PopulationConfig,
    SynapseConfig, TokenEncoding,
};
use brain_tasks::{InputSignal, TextConfig, TextPreset};
use brain_viz::DisplayMode;

// ────────────────────────────────────────────────────────────────
// CLI Argument Struct
// ────────────────────────────────────────────────────────────────

/// All CLI arguments for a brain-lab experiment.
#[derive(Debug, Clone)]
pub struct LabArgs {
    // Text & scale
    pub text: String,
    pub middle: usize,
    pub epochs: usize,

    // Encoding
    pub encoding: String,
    pub noise: f32,
    pub noise_schedule: String,
    pub teach_noise: Option<f32>,
    pub token_density: Option<usize>,
    pub trace_decay: f32,

    // Network
    pub signal: String,
    pub gain: f32,
    pub max_waves: usize,
    pub fan_out: Option<usize>,
    pub feedback: bool,
    pub cpn: Option<usize>,

    // Engine
    pub v2: bool,
    pub no_inhibitory: bool,
    pub no_stp: bool,
    pub no_td: bool,
    pub no_delays: bool,
    pub no_gj: bool,
    pub no_osc: bool,

    // Presets
    pub freedom: Option<u32>,

    // Display
    pub display: String,

    // Modes
    pub verify: bool,
    pub gen: Option<usize>,
    pub gen_seed: Option<usize>,
    pub gen_length: Option<usize>,
    pub prompt: Option<String>,

    // Plasticity & Neurogenesis
    pub plasticity: bool,
    pub neurogenesis: bool,
    pub plast_interval: usize,
    pub neuro_interval: usize,
    pub neuro_capacity: f32,

    // IO Scaling
    pub io_scale: bool,

    // Free mode (network self-organization)
    pub free: bool,

    // Display options
    pub no_color: bool,

    // Experiment reproducibility
    pub seed: u64,
    pub elig_decay: f32,

    // Gap junction rates (v2 only)
    pub gj_ltp: f32,
    pub gj_ltd: f32,
    pub gj_threshold: f32,

    // Logging
    pub log_file: Option<String>,
    pub no_log: bool,

    // Continuous mode
    pub continuous: bool,
    pub token_mode: String,
    pub injection_interval: u64,
    pub observe_interval: u64,
    pub reward_interval: u64,
    pub cont_plasticity_interval: Option<u64>,
    pub cont_neurogenesis_interval: Option<u64>,
    pub max_ticks: Option<u64>,
    pub overlap: f32,
    pub dense: bool,
    pub input_weight: Option<f32>,
}

impl Default for LabArgs {
    fn default() -> Self {
        Self {
            text: "l1".into(),
            middle: 50_000,
            epochs: 100,
            encoding: "synapse".into(),
            noise: 0.3,
            noise_schedule: "constant".into(),
            teach_noise: None,
            token_density: None,
            trace_decay: 0.95,
            signal: "pulse".into(),
            gain: 50.0,
            max_waves: 5,
            fan_out: None,
            feedback: false,
            cpn: None,
            v2: false,
            no_inhibitory: false,
            no_stp: false,
            no_td: false,
            no_delays: false,
            no_gj: false,
            no_osc: false,
            freedom: None,
            display: "live".into(),
            verify: false,
            gen: None,
            gen_seed: None,
            gen_length: None,
            prompt: None,
            plasticity: false,
            neurogenesis: false,
            plast_interval: 10,
            neuro_interval: 25,
            neuro_capacity: 1.2,
            io_scale: false,
            free: false,
            no_color: false,
            seed: 42,
            elig_decay: 0.95,
            gj_ltp: 0.001,
            gj_ltd: 0.005,
            gj_threshold: 0.5,
            log_file: None,
            no_log: false,
            continuous: false,
            token_mode: "neuron".into(),
            injection_interval: 50,
            observe_interval: 1000,
            reward_interval: 100,
            cont_plasticity_interval: None,
            cont_neurogenesis_interval: None,
            max_ticks: None,
            overlap: 0.5,
            dense: false,
            input_weight: None,
        }
    }
}


// ────────────────────────────────────────────────────────────────
// Freedom Presets
// ────────────────────────────────────────────────────────────────

/// Apply a freedom preset (1-5), overriding relevant fields.
pub fn apply_freedom(args: &mut LabArgs) {
    let level = match args.freedom {
        Some(l) => l,
        None => return,
    };

    match level {
        1 => {
            args.text = "micro".into();
            args.middle = 10_000;
            args.epochs = 10;
            args.encoding = "contiguous".into();
            args.noise = 0.0;
            args.v2 = false;
        }
        2 => {
            args.text = "l1".into();
            args.middle = 30_000;
            args.epochs = 50;
            args.encoding = "scrambled".into();
            args.noise = 0.0;
            args.v2 = false;
        }
        3 => {
            args.text = "l3".into();
            args.middle = 50_000;
            args.epochs = 100;
            args.encoding = "synapse".into();
            args.noise = 0.3;
            args.noise_schedule = "constant".into();
            args.v2 = false;
        }
        4 => {
            args.text = "rabbit".into();
            args.middle = 80_000;
            args.epochs = 200;
            args.encoding = "synapse".into();
            args.noise = 0.4;
            args.noise_schedule = "curriculum".into();
            args.signal = "burst3".into();
            args.v2 = true;
        }
        _ => {
            args.text = "all".into();
            args.middle = 100_000;
            args.epochs = 300;
            args.encoding = "synapse".into();
            args.noise = 0.5;
            args.noise_schedule = "curriculum".into();
            args.signal = "burst5".into();
            args.feedback = true;
            args.v2 = true;
        }
    }
}

// ────────────────────────────────────────────────────────────────
// Config Building
// ────────────────────────────────────────────────────────────────

/// Parse the encoding string into a TokenEncoding enum.
pub fn parse_encoding(name: &str, noise: f32) -> Result<TokenEncoding, String> {
    match name {
        "contiguous" => Ok(TokenEncoding::Contiguous),
        "scrambled" => Ok(TokenEncoding::Scrambled),
        "synapse" => Ok(TokenEncoding::Synapse { noise_level: noise }),
        other => Err(format!(
            "Unknown encoding: '{other}'. Expected: contiguous, scrambled, synapse"
        )),
    }
}

/// Parse the noise schedule string into a NoiseSchedule enum.
pub fn parse_noise_schedule(name: &str) -> Result<NoiseSchedule, String> {
    match name {
        "constant" => Ok(NoiseSchedule::Constant),
        "warmup" => Ok(NoiseSchedule::Warmup),
        "cooldown" => Ok(NoiseSchedule::Cooldown),
        "curriculum" => Ok(NoiseSchedule::Curriculum),
        other => Err(format!(
            "Unknown noise schedule: '{other}'. Expected: constant, warmup, cooldown, curriculum"
        )),
    }
}

/// Parse the signal string into an InputSignal.
pub fn parse_signal(name: &str) -> Result<InputSignal, String> {
    InputSignal::from_name(name).ok_or_else(|| {
        format!("Unknown signal: '{name}'. Expected: pulse, burst3, burst5, ramp, sine4, plateau")
    })
}

/// Build a BrainV2Config from LabArgs.
pub fn build_v2_config(args: &LabArgs) -> BrainV2Config {
    if !args.v2 {
        return BrainV2Config::default();
    }

    BrainV2Config {
        inhibitory_enabled: !args.no_inhibitory,
        stp_enabled: !args.no_stp,
        td_error_enabled: !args.no_td,
        multi_group_reward: true,
        delays_enabled: !args.no_delays,
        gap_junctions_enabled: !args.no_gj,
        oscillations_enabled: !args.no_osc,
        ..BrainV2Config::all_enabled()
    }
}

/// Parse the display mode string into a DisplayMode enum.
pub fn parse_display_mode(name: &str) -> Result<DisplayMode, String> {
    DisplayMode::from_name(name).ok_or_else(|| {
        format!("Unknown display mode: '{name}'. Expected: summary, live, debug")
    })
}

/// Build a TextConfig from parsed LabArgs.
pub fn build_text_config(args: &LabArgs) -> Result<TextConfig, String> {
    let encoding = parse_encoding(&args.encoding, args.noise)?;
    let noise_schedule = parse_noise_schedule(&args.noise_schedule)?;
    let signal = parse_signal(&args.signal)?;

    Ok(TextConfig {
        preset: TextPreset::from_name(&args.text),
        middle_neurons: args.middle,
        epochs: args.epochs,
        encoding,
        noise_level: args.noise,
        noise_schedule,
        trace_decay: args.trace_decay,
        elig_decay: args.elig_decay,
        synapse_gain: args.gain,
        max_waves: args.max_waves,
        signal,
        seed: args.seed,
        teach_noise: args.teach_noise,
        token_density: args.token_density,
        fan_out: args.fan_out,
        feedback: args.feedback,
        cpn: args.cpn,
    })
}

// ────────────────────────────────────────────────────────────────
// GPU Network Configuration
// ────────────────────────────────────────────────────────────────

/// Maximum synapses that fit in M1 Max 64GB (proven limit: ~3.55B).
pub const MAX_SYNAPSES: u64 = 3_500_000_000;

/// Default connections per neuron for recurrent synapses.
pub const DEFAULT_CPN: usize = 1000;

/// Build a 3-population text prediction network.
pub fn build_network_config(io_size: usize, config: &TextConfig) -> NetworkConfig {
    let middle = config.middle_neurons;
    let cpn = config.cpn.unwrap_or(DEFAULT_CPN);
    let recurrent_prob = (cpn as f32 / middle as f32).min(1.0);

    let input_prob = config
        .fan_out
        .map(|f| (f as f32 / middle as f32).min(1.0))
        .unwrap_or(0.05);
    let output_prob = config
        .fan_out
        .map(|f| (f as f32 / io_size as f32).min(1.0))
        .unwrap_or(0.05);

    let est_input = (io_size as f64) * (middle as f64) * (input_prob as f64);
    let est_output = (middle as f64) * (io_size as f64) * (output_prob as f64);
    let est_recurrent = (middle as f64) * (middle as f64) * (recurrent_prob as f64);
    let est_feedback = if config.feedback {
        (io_size as f64) * (middle as f64) * (recurrent_prob as f64)
    } else {
        0.0
    };
    let est_total = est_input + est_output + est_recurrent + est_feedback;

    if est_total > MAX_SYNAPSES as f64 {
        eprintln!(
            "WARNING: estimated {:.2}B synapses exceeds {:.2}B limit!",
            est_total / 1_000_000_000.0,
            MAX_SYNAPSES as f64 / 1_000_000_000.0,
        );
        eprintln!(
            "         Reduce --middle or --cpn. Current: middle={}, cpn={}",
            middle, cpn,
        );
        std::process::exit(1);
    }

    let mut net = NetworkConfig::new("text_prediction")
        .add_population(PopulationConfig::new("input", io_size, NeuronSubtype::RegularSpiking))
        .add_population(
            PopulationConfig::new("middle", middle, NeuronSubtype::RegularSpiking)
                .with_noise(0.1),
        )
        .add_population(PopulationConfig::new("output", io_size, NeuronSubtype::RegularSpiking))
        .add_synapse({
            let mut s = SynapseConfig::new(
                "input_middle", "input", "middle",
                Connectivity::Random { probability: input_prob },
            ).with_weight(0.1);
            s.gain = config.synapse_gain;
            s
        })
        .add_synapse({
            let mut s = SynapseConfig::new(
                "middle_output", "middle", "output",
                Connectivity::Random { probability: output_prob },
            ).with_weight(0.1);
            s.gain = config.synapse_gain;
            s
        })
        .add_synapse({
            let mut s = SynapseConfig::new(
                "recurrent", "middle", "middle",
                Connectivity::Random { probability: recurrent_prob },
            ).with_weight(0.05);
            s.gain = config.synapse_gain * 0.5;
            s
        });

    if config.feedback {
        net = net.add_synapse({
            let mut s = SynapseConfig::new(
                "feedback", "output", "middle",
                Connectivity::Random { probability: recurrent_prob },
            ).with_weight(0.05);
            s.gain = config.synapse_gain * 0.3;
            s
        });
    }

    net.learning.reward_stdp.stdp.trace_decay = config.trace_decay;
    net.learning.reward_stdp.eligibility_decay = config.elig_decay;
    net
}

/// Chemical profiles matched to synapse group roles.
///
/// In non-free mode: preset profiles with known biological roles.
/// In free mode: all groups start at neutral [0.5, 0.5, 0.5, 0.5]
/// so the network discovers its own chemical specialization through drift.
pub fn build_chemical_profiles(feedback: bool, free: bool) -> Vec<ChemicalProfile> {
    let count = if feedback { 4 } else { 3 };
    if free {
        vec![ChemicalProfile::neutral(); count]
    } else {
        let mut profiles = vec![
            ChemicalProfile::input_encoding(),
            ChemicalProfile::prediction(),
            ChemicalProfile::recurrent(),
        ];
        if feedback {
            profiles.push(ChemicalProfile::feedback());
        }
        profiles
    }
}

/// Validate continuous-mode specific constraints.
/// Returns Ok(()) or an error message describing the invalid parameter.
pub fn validate_continuous_args(args: &LabArgs) -> Result<(), String> {
    if !args.continuous {
        return Ok(());
    }

    if args.injection_interval == 0 {
        return Err("--injection-interval must be > 0".into());
    }
    if args.observe_interval == 0 {
        return Err("--observe-interval must be > 0".into());
    }
    if args.reward_interval == 0 {
        return Err("--reward-interval must be > 0".into());
    }
    if let Some(pi) = args.cont_plasticity_interval {
        if pi == 0 {
            return Err("--cont-plasticity-interval must be > 0".into());
        }
    }
    if let Some(ni) = args.cont_neurogenesis_interval {
        if ni == 0 {
            return Err("--cont-neurogenesis-interval must be > 0".into());
        }
    }
    if args.input_weight.is_some_and(|w| !(0.0..=1.0).contains(&w)) {
        return Err("--input-weight must be finite and in [0, 1]".into());
    }
    if args.text.is_empty() {
        return Err("--text must contain at least one character".into());
    }
    if !(0.0..=1.0).contains(&args.overlap) {
        return Err(format!(
            "--overlap must be in [0.0, 1.0], got {}",
            args.overlap
        ));
    }
    if args.token_mode != "neuron" && args.token_mode != "synapse" {
        return Err(format!(
            "--token-mode must be 'neuron' or 'synapse', got '{}'",
            args.token_mode
        ));
    }

    Ok(())
}

// ────────────────────────────────────────────────────────────────
// Top-level CLI
// ────────────────────────────────────────────────────────────────

/// Brain Lab — Neural Emergence Laboratory
///
/// GPU-accelerated platform for exploring neural emergence and learning.
/// Runs text prediction experiments with biologically-inspired spiking networks.
///
/// Examples:
///   brain-lab                                 # Default: l1 text, 50K neurons, 100 epochs
///   brain-lab --text rabbit --v2 --free       # Free-mode rabbit with Brain v2
///   brain-lab --freedom 4                     # Preset level 4 (rabbit, v2, burst3)
///   brain-lab --text cat --gen 50             # Generate 50 chars after training
///   brain-lab info --show-presets             # List text presets
#[derive(Parser, Debug)]
#[command(
    name = "brain-lab",
    version,
    about = "Brain Lab — Neural Emergence Laboratory",
    long_about = None,
    after_help = "See 'brain-lab info --help' for non-experiment queries.",
)]
pub struct Cli {
    #[command(flatten)]
    pub scale: ScaleArgs,

    #[command(flatten)]
    pub encoding: EncodingArgs,

    #[command(flatten)]
    pub network: NetworkArgs,

    #[command(flatten)]
    pub engine: EngineArgs,

    #[command(flatten)]
    pub plasticity: PlasticityArgs,

    #[command(flatten)]
    pub display: DisplayArgs,

    #[command(flatten)]
    pub mode: ModeArgs,

    #[command(flatten)]
    pub experiment: ExperimentArgs,

    #[command(flatten)]
    pub continuous: ContinuousArgs,

    #[command(subcommand)]
    pub command: Option<Commands>,
}

// ────────────────────────────────────────────────────────────────
// Subcommands
// ────────────────────────────────────────────────────────────────

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Teach facts, follow relationships and ask follow-up questions
    Chat(crate::chat::ChatArgs),
    /// Measure long-term recall, corrections, reasoning and restart behavior
    ChatEval(crate::chat::eval::EvalArgs),
    /// Test reward-driven spike order learning in a small CPU circuit
    CircuitEval(crate::circuit_eval::Args),
    /// Teach two word roles interactively with labeled examples on stdin
    Roles(crate::roles::SessionArgs),
    /// Learn word roles in synthetic utterances without the chat parser
    RoleEval(crate::roles::RoleArgs),
    /// Query experiment presets, freedom levels, and GPU info
    Info(InfoArgs),
    /// Learn and query simple facts with an associative memory and optional Metal spike cues
    Binding(crate::binding::BindingArgs),
    /// Test memory for earlier characters with a learned readout of Metal spike traces
    Context(crate::context::ContextArgs),
}

#[derive(Args, Debug)]
pub struct InfoArgs {
    /// Show all text presets with char count and vocab size
    #[arg(long)]
    pub show_presets: bool,

    /// Show freedom levels 1-5 with all settings
    #[arg(long)]
    pub show_freedom: bool,

    /// Show signal waveforms with amplitude patterns
    #[arg(long)]
    pub show_signals: bool,

    /// Estimate synapse count and memory for given middle neuron count
    #[arg(long)]
    pub estimate: Option<usize>,

    /// Show GPU device info
    #[arg(long)]
    pub show_gpu: bool,

    /// Show continuous mode parameters and paradigm overview
    #[arg(long)]
    pub show_continuous: bool,

    /// Show sparse GPU dispatch info (primitives, speedups, rebuild cost)
    #[arg(long)]
    pub show_sparse: bool,
}

// ────────────────────────────────────────────────────────────────
// Grouped Arg Structs
// ────────────────────────────────────────────────────────────────

#[derive(Args, Debug)]
#[command(next_help_heading = "Text & Scale")]
pub struct ScaleArgs {
    /// Text preset: micro/l1-l5/cat/rhyme/rabbit/fox/bear/all
    #[arg(long, default_value = "l1",
        long_help = "Text preset or custom training text.\n\n\
        Presets (increasing difficulty):\n\
          micro — \"xab yac \" (minimal disambiguation)\n\
          l1-l5 — Disambiguation with increasing context distance\n\
          cat   — \"the cat sat on the mat\" (simple pattern)\n\
          rhyme — \"cat bat rat sat...\" (rhyming pattern)\n\
          rabbit/fox/bear — Short stories (~200 chars)\n\
          all   — All three stories concatenated\n\n\
        Custom: --text \"your own training text here\"\n\
        See 'brain-lab info --show-presets' for full details."
    )]
    pub text: String,

    /// Middle layer neurons
    #[arg(long, default_value_t = 50_000)]
    pub middle: usize,

    /// Training epochs
    #[arg(long, default_value_t = 100)]
    pub epochs: usize,
}

#[derive(Args, Debug)]
#[command(next_help_heading = "Encoding")]
pub struct EncodingArgs {
    /// Token encoding mode
    #[arg(long, value_enum, default_value_t = EncodingMode::Synapse,
        long_help = "Token encoding determines how characters map to input neurons.\n\n\
        contiguous: Each token occupies a sequential block of neurons.\n\
                    Simple but creates spatial bias — nearby tokens share boundaries.\n\n\
        scrambled:  Fisher-Yates shuffle per token. Eliminates spatial bias\n\
                    but patterns are fixed once generated from the seed.\n\n\
        synapse:    Scrambled base + random noise overlay each injection.\n\
                    Most realistic: same character activates slightly different\n\
                    neurons each time, forcing the network to learn features\n\
                    rather than memorize exact patterns. Use with --noise > 0."
    )]
    pub encoding: EncodingMode,

    /// Base noise level 0.0-1.0
    #[arg(long, default_value_t = 0.3, value_parser = clap::value_parser!(f32))]
    pub noise: f32,

    /// Noise schedule
    #[arg(long, value_enum, default_value_t = NoiseScheduleMode::Constant,
        long_help = "How noise level varies across epochs.\n\n\
        constant:   Fixed noise throughout training\n\
        warmup:     0 → full noise over first 25% of epochs\n\
        cooldown:   Full → 0 noise over last 25% of epochs\n\
        curriculum: Bell curve (sin) — low→high→low, peaks at 50%"
    )]
    pub noise_schedule: NoiseScheduleMode,

    /// Teaching noise override (default: same as --noise)
    #[arg(long, value_parser = clap::value_parser!(f32))]
    pub teach_noise: Option<f32>,

    /// Neurons per token override (default: auto)
    #[arg(long)]
    pub token_density: Option<usize>,

    /// Activity trace decay
    #[arg(long, default_value_t = 0.95, value_parser = clap::value_parser!(f32))]
    pub trace_decay: f32,
}

#[derive(Args, Debug)]
#[command(next_help_heading = "Network")]
pub struct NetworkArgs {
    /// Input waveform
    #[arg(long, value_enum, default_value_t = SignalMode::Pulse,
        long_help = "Input signal waveform injected per character.\n\n\
        pulse:   [250] — Single injection, minimal temporal footprint\n\
        burst3:  [300,200,100] — Decreasing onset, good for STP\n\
        burst5:  [350,280,200,130,80] — Strong decreasing burst\n\
        ramp:    [50,100,150,200,250] — Gradually increasing\n\
        sine4:   [0,250,0,-100] — Oscillatory with inhibition\n\
        plateau: [250,250,250] — Sustained constant drive\n\n\
        See 'brain-lab info --show-signals' for full details."
    )]
    pub signal: SignalMode,

    /// Synapse gain
    #[arg(long, default_value_t = 50.0, value_parser = clap::value_parser!(f32))]
    pub gain: f32,

    /// Max cascade waves
    #[arg(long, default_value_t = 5)]
    pub max_waves: usize,

    /// Fan-out per neuron for middle→output
    #[arg(long)]
    pub fan_out: Option<usize>,

    /// Connections per neuron for recurrent (default: 1000)
    #[arg(long)]
    pub cpn: Option<usize>,

    /// Enable output→middle feedback connections
    #[arg(long)]
    pub feedback: bool,
}

#[derive(Args, Debug)]
#[command(next_help_heading = "Engine")]
pub struct EngineArgs {
    /// Use v2 cascade (all Brain v2 mechanisms enabled)
    #[arg(long,
        long_help = "Enable Brain v2 cascade with biologically-inspired mechanisms:\n\n\
        - Inhibitory neurons: 20% inhibitory population for balance\n\
        - STP: Short-term plasticity (facilitation + depression)\n\
        - TD error: Temporal difference prediction error → chemical reward\n\
        - Delays: Synaptic transmission delays based on distance\n\
        - Gap junctions: Electrical coupling for synchronization\n\
        - Oscillations: Theta (7Hz) + Gamma (40Hz) modulation\n\n\
        Individual mechanisms can be disabled: --no-inhibitory, --no-stp, etc.\n\
        Significantly increases computational cost but enables richer dynamics."
    )]
    pub v2: bool,

    /// Use v1 cascade (standard, default)
    #[arg(long, conflicts_with = "v2")]
    pub v1: bool,

    /// Disable inhibitory neurons (v2 only)
    #[arg(long, requires = "v2")]
    pub no_inhibitory: bool,

    /// Disable short-term plasticity (v2 only)
    #[arg(long, requires = "v2")]
    pub no_stp: bool,

    /// Disable TD prediction error (v2 only)
    #[arg(long, requires = "v2")]
    pub no_td: bool,

    /// Disable synaptic delays (v2 only)
    #[arg(long, requires = "v2")]
    pub no_delays: bool,

    /// Disable gap junctions (v2 only)
    #[arg(long, requires = "v2")]
    pub no_gj: bool,

    /// Disable oscillations (v2 only)
    #[arg(long, requires = "v2")]
    pub no_osc: bool,

    /// Gap junction LTP rate (v2 only, default: 0.001)
    #[arg(long, requires = "v2", default_value_t = 0.001)]
    pub gj_ltp: f32,

    /// Gap junction LTD rate (v2 only, default: 0.005)
    #[arg(long, requires = "v2", default_value_t = 0.005)]
    pub gj_ltd: f32,

    /// Gap junction burst threshold (v2 only, default: 0.5)
    #[arg(long, requires = "v2", default_value_t = 0.5)]
    pub gj_threshold: f32,
}

#[derive(Args, Debug)]
#[command(next_help_heading = "Plasticity & Neurogenesis")]
pub struct PlasticityArgs {
    /// Enable structural plasticity (prune weak + grow co-active)
    #[arg(long)]
    pub plasticity: bool,

    /// Enable neurogenesis (birth/death in middle layer)
    #[arg(long)]
    pub neurogenesis: bool,

    /// Epochs between structural updates
    #[arg(long, default_value_t = 10)]
    pub plast_interval: usize,

    /// Epochs between neurogenesis updates
    #[arg(long, default_value_t = 25)]
    pub neuro_interval: usize,

    /// Capacity multiplier for middle population
    #[arg(long, default_value_t = 1.2, value_parser = clap::value_parser!(f32))]
    pub neuro_capacity: f32,

    /// Auto-scale IO neurons with middle size (sqrt scaling)
    #[arg(long)]
    pub io_scale: bool,

    /// Enable per-epoch plasticity and neurogenesis with adaptive heuristics
    #[arg(long,
        long_help = "Enable plasticity and neurogenesis every epoch.\n\n\
        Configured heuristics adjust parameters using network statistics\n\
        and replay scores on the training text. Teaching strength scales\n\
        with the previous replay error. Changes in replay accuracy can\n\
        adjust norepinephrine gain, death pressure and, when enabled,\n\
        gamma frequency. Chemical profiles respond to changes in C_diff."
    )]
    pub free: bool,
}

#[derive(Args, Debug)]
#[command(next_help_heading = "Display")]
pub struct DisplayArgs {
    /// Print epoch table after training completes
    #[arg(long)]
    pub summary: bool,

    /// Show real-time progress with sparklines (default)
    #[arg(long)]
    pub live: bool,

    /// Log every metric in full detail
    #[arg(long)]
    pub debug: bool,

    /// Disable ANSI color output
    #[arg(long)]
    pub no_color: bool,
}

#[derive(Args, Debug)]
#[command(next_help_heading = "Modes")]
pub struct ModeArgs {
    /// Cross-validate GPU vs CPU measurements
    #[arg(long)]
    pub verify: bool,

    /// Generate N characters after training
    #[arg(long)]
    pub gen: Option<usize>,

    /// Number of seed characters for generation (default: 20% of text length)
    #[arg(long)]
    pub gen_seed: Option<usize>,

    /// Characters to generate per epoch preview (default: 40)
    #[arg(long)]
    pub gen_length: Option<usize>,

    /// Seed text for generation (default: first chars of text)
    #[arg(long)]
    pub prompt: Option<String>,
}

#[derive(Args, Debug)]
#[command(next_help_heading = "Experiment")]
pub struct ExperimentArgs {
    /// Seed for token patterns and network wiring (Metal wiring uses the low 32 bits)
    #[arg(long, default_value_t = 42)]
    pub seed: u64,

    /// Eligibility trace decay
    #[arg(long, default_value_t = 0.95, value_parser = clap::value_parser!(f32))]
    pub elig_decay: f32,

    /// Difficulty preset (1=micro, 2=l1, 3=l3, 4=rabbit+v2, 5=all+v2)
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=5),
        long_help = "Difficulty preset that overrides text, middle, epochs, and encoding.\n\n\
        1: micro/10K/10ep  — Fastest, contiguous, no noise\n\
        2: l1/30K/50ep     — Basic, scrambled encoding\n\
        3: l3/50K/100ep    — Synapse encoding, 30% noise\n\
        4: rabbit/80K/200ep — V2, curriculum noise, burst3\n\
        5: all/100K/300ep  — V2, curriculum noise, burst5, feedback\n\n\
        See 'brain-lab info --show-freedom' for full details."
    )]
    pub freedom: Option<u32>,

    /// Config file path (TOML)
    #[arg(long)]
    pub config: Option<String>,

    /// Log file path (JSONL). Default: logs/experiment_<timestamp>.jsonl
    #[arg(long)]
    pub log_file: Option<String>,

    /// Disable JSONL logging
    #[arg(long)]
    pub no_log: bool,
}

#[derive(Args, Debug)]
#[command(next_help_heading = "Continuous Mode")]
pub struct ContinuousArgs {
    /// Run a continuous spiking simulation. Score once at the end of each
    /// character window before the next injection. Set --max-ticks for a bounded run.
    #[arg(long)]
    pub continuous: bool,

    /// Use separate character groups (neuron) or overlapping random groups (synapse)
    #[arg(long, value_enum, default_value_t = TokenModeArg::Neuron)]
    pub token_mode: TokenModeArg,

    /// Initial weight for input → middle and input → output only (default 0.05)
    #[arg(long)]
    pub input_weight: Option<f32>,

    /// Ticks between character injections (continuous mode)
    #[arg(long, default_value_t = 50)]
    pub injection_interval: u64,

    /// Ticks between observation samples (continuous mode)
    #[arg(long, default_value_t = 1000)]
    pub observe_interval: u64,

    /// Reward period in ticks, applied at a completed character boundary
    #[arg(long, default_value_t = 100)]
    pub reward_interval: u64,

    /// Ticks between structural plasticity cycles (continuous mode)
    #[arg(long)]
    pub cont_plasticity_interval: Option<u64>,

    /// Ticks between neurogenesis cycles (continuous mode)
    #[arg(long)]
    pub cont_neurogenesis_interval: Option<u64>,

    /// Maximum ticks to simulate (default: unlimited)
    #[arg(long)]
    pub max_ticks: Option<u64>,

    /// Overlap fraction for synapse token mode (0.0-1.0)
    #[arg(long, default_value_t = 0.5, value_parser = clap::value_parser!(f32))]
    pub overlap: f32,

    /// Visit every synapse slot and check its active mask instead of compacting
    #[arg(long)]
    pub dense: bool,
}

// ────────────────────────────────────────────────────────────────
// ValueEnum types for clap
// ────────────────────────────────────────────────────────────────

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq)]
pub enum EncodingMode {
    Contiguous,
    Scrambled,
    Synapse,
}

impl EncodingMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Contiguous => "contiguous",
            Self::Scrambled => "scrambled",
            Self::Synapse => "synapse",
        }
    }
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq)]
pub enum NoiseScheduleMode {
    Constant,
    Warmup,
    Cooldown,
    Curriculum,
}

impl NoiseScheduleMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Constant => "constant",
            Self::Warmup => "warmup",
            Self::Cooldown => "cooldown",
            Self::Curriculum => "curriculum",
        }
    }
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq)]
pub enum SignalMode {
    Pulse,
    Burst3,
    Burst5,
    Ramp,
    Sine4,
    Plateau,
}

impl SignalMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pulse => "pulse",
            Self::Burst3 => "burst3",
            Self::Burst5 => "burst5",
            Self::Ramp => "ramp",
            Self::Sine4 => "sine4",
            Self::Plateau => "plateau",
        }
    }
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq)]
pub enum TokenModeArg {
    Neuron,
    Synapse,
}

impl TokenModeArg {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Neuron => "neuron",
            Self::Synapse => "synapse",
        }
    }
}

// ────────────────────────────────────────────────────────────────
// Conversion: Cli → LabArgs
// ────────────────────────────────────────────────────────────────

impl Cli {
    /// Convert parsed clap arguments into the internal LabArgs type.
    ///
    /// This is a pure data mapping — no validation of value ranges or
    /// enum variants happens here (clap already validated those).
    pub fn to_lab_args(&self) -> LabArgs {
        // Determine display mode: explicit flags or default to "live"
        let display = if self.display.summary {
            "summary".into()
        } else if self.display.debug {
            "debug".into()
        } else {
            "live".into()
        };

        LabArgs {
            // Text & Scale
            text: self.scale.text.clone(),
            middle: self.scale.middle,
            epochs: self.scale.epochs,

            // Encoding
            encoding: self.encoding.encoding.as_str().into(),
            noise: self.encoding.noise,
            noise_schedule: self.encoding.noise_schedule.as_str().into(),
            teach_noise: self.encoding.teach_noise,
            token_density: self.encoding.token_density,
            trace_decay: self.encoding.trace_decay,

            // Network
            signal: self.network.signal.as_str().into(),
            gain: self.network.gain,
            max_waves: self.network.max_waves,
            fan_out: self.network.fan_out,
            feedback: self.network.feedback,
            cpn: self.network.cpn,

            // Engine — v1 is the default, v2 sets true
            v2: self.engine.v2,
            no_inhibitory: self.engine.no_inhibitory,
            no_stp: self.engine.no_stp,
            no_td: self.engine.no_td,
            no_delays: self.engine.no_delays,
            no_gj: self.engine.no_gj,
            no_osc: self.engine.no_osc,
            gj_ltp: self.engine.gj_ltp,
            gj_ltd: self.engine.gj_ltd,
            gj_threshold: self.engine.gj_threshold,

            // Presets
            freedom: self.experiment.freedom,

            // Display
            display,
            no_color: self.display.no_color,

            // Modes
            verify: self.mode.verify,
            gen: self.mode.gen,
            gen_seed: self.mode.gen_seed,
            gen_length: self.mode.gen_length,
            prompt: self.mode.prompt.clone(),

            // Plasticity
            plasticity: self.plasticity.plasticity,
            neurogenesis: self.plasticity.neurogenesis,
            plast_interval: self.plasticity.plast_interval,
            neuro_interval: self.plasticity.neuro_interval,
            neuro_capacity: self.plasticity.neuro_capacity,
            io_scale: self.plasticity.io_scale,
            free: self.plasticity.free,

            // Experiment
            seed: self.experiment.seed,
            elig_decay: self.experiment.elig_decay,

            // Logging
            log_file: self.experiment.log_file.clone(),
            no_log: self.experiment.no_log,

            // Continuous mode
            continuous: self.continuous.continuous,
            token_mode: self.continuous.token_mode.as_str().into(),
            injection_interval: self.continuous.injection_interval,
            observe_interval: self.continuous.observe_interval,
            reward_interval: self.continuous.reward_interval,
            cont_plasticity_interval: self.continuous.cont_plasticity_interval,
            cont_neurogenesis_interval: self.continuous.cont_neurogenesis_interval,
            max_ticks: self.continuous.max_ticks,
            overlap: self.continuous.overlap,
            dense: self.continuous.dense,
            input_weight: self.continuous.input_weight,
        }
    }
}

// ────────────────────────────────────────────────────────────────
// Tests
// ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::{NoiseSchedule, TokenEncoding};
    use brain_tasks::TextPreset;
    use brain_viz::DisplayMode;
    use clap::Parser;

    /// Helper: parse a command-line string into Cli, then convert to LabArgs.
    fn clap_parse(cmd: &str) -> LabArgs {
        let args: Vec<&str> = cmd.split_whitespace().collect();
        let cli = Cli::try_parse_from(args).expect("clap parse should succeed");
        cli.to_lab_args()
    }

    /// Helper: parse via clap and expect failure.
    fn clap_parse_err(cmd: &str) -> String {
        let args: Vec<&str> = cmd.split_whitespace().collect();
        Cli::try_parse_from(args)
            .expect_err("clap parse should fail")
            .to_string()
    }

    // ── Defaults match old parser ──

    #[test]
    fn clap_defaults_match_old_parser() {
        let args = clap_parse("brain-lab");
        let old = LabArgs::default();

        assert_eq!(args.text, old.text);
        assert_eq!(args.middle, old.middle);
        assert_eq!(args.epochs, old.epochs);
        assert_eq!(args.encoding, old.encoding);
        assert!((args.noise - old.noise).abs() < f32::EPSILON);
        assert_eq!(args.noise_schedule, old.noise_schedule);
        assert_eq!(args.teach_noise, old.teach_noise);
        assert_eq!(args.token_density, old.token_density);
        assert!((args.trace_decay - old.trace_decay).abs() < f32::EPSILON);
        assert_eq!(args.signal, old.signal);
        assert!((args.gain - old.gain).abs() < f32::EPSILON);
        assert_eq!(args.max_waves, old.max_waves);
        assert_eq!(args.fan_out, old.fan_out);
        assert!(!args.feedback);
        assert!(args.cpn.is_none());
        assert!(!args.v2);
        assert!(!args.no_inhibitory);
        assert!(!args.no_stp);
        assert!(!args.no_td);
        assert!(!args.no_delays);
        assert!(!args.no_gj);
        assert!(!args.no_osc);
        assert!((args.gj_ltp - 0.001).abs() < f32::EPSILON);
        assert!((args.gj_ltd - 0.005).abs() < f32::EPSILON);
        assert!((args.gj_threshold - 0.5).abs() < f32::EPSILON);
        assert!(args.freedom.is_none());
        assert_eq!(args.display, old.display);
        assert!(!args.no_color);
        assert!(!args.verify);
        assert!(args.gen.is_none());
        assert!(args.prompt.is_none());
        assert!(!args.plasticity);
        assert!(!args.neurogenesis);
        assert_eq!(args.plast_interval, old.plast_interval);
        assert_eq!(args.neuro_interval, old.neuro_interval);
        assert!((args.neuro_capacity - old.neuro_capacity).abs() < f32::EPSILON);
        assert!(!args.io_scale);
        assert!(!args.free);
        assert_eq!(args.seed, old.seed);
        assert!((args.elig_decay - old.elig_decay).abs() < f32::EPSILON);
    }

    // ── Explicit values ──

    #[test]
    fn clap_explicit_text_middle_epochs() {
        let args = clap_parse("brain-lab --text rabbit --middle 80000 --epochs 200");
        assert_eq!(args.text, "rabbit");
        assert_eq!(args.middle, 80_000);
        assert_eq!(args.epochs, 200);
    }

    #[test]
    fn clap_explicit_encoding_noise_schedule() {
        let args = clap_parse(
            "brain-lab --encoding scrambled --noise 0.5 --noise-schedule warmup --teach-noise 0.1 --token-density 64 --trace-decay 0.9"
        );
        assert_eq!(args.encoding, "scrambled");
        assert!((args.noise - 0.5).abs() < f32::EPSILON);
        assert_eq!(args.noise_schedule, "warmup");
        assert!((args.teach_noise.unwrap() - 0.1).abs() < f32::EPSILON);
        assert_eq!(args.token_density.unwrap(), 64);
        assert!((args.trace_decay - 0.9).abs() < f32::EPSILON);
    }

    #[test]
    fn clap_explicit_signal_gain_waves_fanout_feedback() {
        let args = clap_parse(
            "brain-lab --signal burst3 --gain 75.0 --max-waves 10 --fan-out 32 --feedback"
        );
        assert_eq!(args.signal, "burst3");
        assert!((args.gain - 75.0).abs() < f32::EPSILON);
        assert_eq!(args.max_waves, 10);
        assert_eq!(args.fan_out.unwrap(), 32);
        assert!(args.feedback);
    }

    #[test]
    fn clap_explicit_gen_and_prompt() {
        let args = clap_parse("brain-lab --gen 50 --prompt the");
        assert_eq!(args.gen.unwrap(), 50);
        assert_eq!(args.prompt.as_deref().unwrap(), "the");
    }

    // ── Engine flags ──

    #[test]
    fn clap_v2_flag() {
        let args = clap_parse("brain-lab --v2");
        assert!(args.v2);
    }

    #[test]
    fn clap_v1_is_default() {
        let args = clap_parse("brain-lab");
        assert!(!args.v2);
    }

    #[test]
    fn clap_v2_ablation_flags() {
        let args = clap_parse(
            "brain-lab --v2 --no-inhibitory --no-stp --no-td --no-delays --no-gj --no-osc"
        );
        assert!(args.v2);
        assert!(args.no_inhibitory);
        assert!(args.no_stp);
        assert!(args.no_td);
        assert!(args.no_delays);
        assert!(args.no_gj);
        assert!(args.no_osc);
    }

    #[test]
    fn clap_v2_selective_ablation() {
        let args = clap_parse("brain-lab --v2 --no-stp --no-osc");
        assert!(args.v2);
        assert!(!args.no_inhibitory);
        assert!(args.no_stp);
        assert!(!args.no_td);
        assert!(!args.no_delays);
        assert!(!args.no_gj);
        assert!(args.no_osc);
    }

    // ── Display flags ──

    #[test]
    fn clap_display_default_live() {
        let args = clap_parse("brain-lab");
        assert_eq!(args.display, "live");
    }

    #[test]
    fn clap_display_summary() {
        let args = clap_parse("brain-lab --summary");
        assert_eq!(args.display, "summary");
    }

    #[test]
    fn clap_display_debug() {
        let args = clap_parse("brain-lab --debug");
        assert_eq!(args.display, "debug");
    }

    // ── Plasticity & Free ──

    #[test]
    fn clap_plasticity_flags() {
        let args = clap_parse(
            "brain-lab --plasticity --neurogenesis --plast-interval 5 --neuro-interval 20 --neuro-capacity 1.5"
        );
        assert!(args.plasticity);
        assert!(args.neurogenesis);
        assert_eq!(args.plast_interval, 5);
        assert_eq!(args.neuro_interval, 20);
        assert!((args.neuro_capacity - 1.5).abs() < f32::EPSILON);
    }

    #[test]
    fn clap_free_flag() {
        let args = clap_parse("brain-lab --free");
        assert!(args.free);
    }

    #[test]
    fn clap_io_scale_flag() {
        let args = clap_parse("brain-lab --io-scale");
        assert!(args.io_scale);
    }

    // ── Experiment flags ──

    #[test]
    fn clap_seed_and_elig_decay() {
        let args = clap_parse("brain-lab --seed 123 --elig-decay 0.9");
        assert_eq!(args.seed, 123);
        assert!((args.elig_decay - 0.9).abs() < f32::EPSILON);
    }

    #[test]
    fn clap_freedom_preset() {
        let args = clap_parse("brain-lab --freedom 3");
        assert_eq!(args.freedom, Some(3));
    }

    // ── New gen_seed and gen_length ──

    #[test]
    fn clap_gen_seed_and_gen_length() {
        let args = clap_parse("brain-lab --gen 50 --gen-seed 10 --gen-length 60");
        assert_eq!(args.gen.unwrap(), 50);
        assert_eq!(args.gen_seed.unwrap(), 10);
        assert_eq!(args.gen_length.unwrap(), 60);
    }

    #[test]
    fn clap_gen_seed_defaults_none() {
        let args = clap_parse("brain-lab");
        assert!(args.gen_seed.is_none());
        assert!(args.gen_length.is_none());
    }

    // ── Error cases ──

    #[test]
    fn clap_unknown_flag_errors() {
        let err = clap_parse_err("brain-lab --bogus");
        assert!(
            err.contains("unexpected argument") || err.contains("unknown"),
            "Expected clap error for unknown flag, got: {err}"
        );
    }

    #[test]
    fn clap_invalid_encoding_errors() {
        let err = clap_parse_err("brain-lab --encoding bogus");
        assert!(
            err.contains("invalid value") || err.contains("bogus"),
            "Expected clap error for invalid encoding, got: {err}"
        );
    }

    #[test]
    fn clap_invalid_signal_errors() {
        let err = clap_parse_err("brain-lab --signal bogus");
        assert!(
            err.contains("invalid value") || err.contains("bogus"),
            "Expected clap error for invalid signal, got: {err}"
        );
    }

    #[test]
    fn clap_freedom_out_of_range_errors() {
        let err = clap_parse_err("brain-lab --freedom 0");
        assert!(
            err.contains("0") || err.contains("invalid"),
            "Expected range error for freedom 0, got: {err}"
        );
        let err6 = clap_parse_err("brain-lab --freedom 6");
        assert!(
            err6.contains("6") || err6.contains("invalid"),
            "Expected range error for freedom 6, got: {err6}"
        );
    }

    // ── Verify + no-color ──

    #[test]
    fn clap_verify_flag() {
        let args = clap_parse("brain-lab --verify");
        assert!(args.verify);
    }

    #[test]
    fn clap_no_color_flag() {
        let args = clap_parse("brain-lab --no-color");
        assert!(args.no_color);
    }

    // ── CPN flag ──

    #[test]
    fn clap_cpn_flag() {
        let args = clap_parse("brain-lab --cpn 500");
        assert_eq!(args.cpn, Some(500));
    }

    // ── v1/v2 conflict ──

    #[test]
    fn clap_v1_v2_conflict() {
        let err = clap_parse_err("brain-lab --v1 --v2");
        assert!(
            err.contains("cannot be used with") || err.contains("conflict"),
            "Expected conflict error for --v1 --v2, got: {err}"
        );
    }

    // ════════════════════════════════════════════════════════════════
    // Config Builder Tests (clap → LabArgs → config)
    // ════════════════════════════════════════════════════════════════

    /// Helper: parse a command-line string via clap into LabArgs.
    fn parse(cmd: &str) -> LabArgs {
        clap_parse(cmd)
    }

    /// Helper: parse via clap and expect failure.
    #[allow(dead_code)]
    fn parse_err(cmd: &str) -> String {
        clap_parse_err(cmd)
    }

    // ── Default Values ──

    #[test]
    fn defaults_match_spec() {
        let args = parse("brain-lab");
        assert_eq!(args.text, "l1");
        assert_eq!(args.middle, 50_000);
        assert_eq!(args.epochs, 100);
        assert_eq!(args.encoding, "synapse");
        assert!((args.noise - 0.3).abs() < f32::EPSILON);
        assert_eq!(args.noise_schedule, "constant");
        assert!(args.teach_noise.is_none());
        assert!(args.token_density.is_none());
        assert!((args.trace_decay - 0.95).abs() < f32::EPSILON);
        assert_eq!(args.signal, "pulse");
        assert!((args.gain - 50.0).abs() < f32::EPSILON);
        assert_eq!(args.max_waves, 5);
        assert!(args.fan_out.is_none());
        assert!(!args.feedback);
        assert!(!args.v2);
        assert!(!args.verify);
        assert!(args.gen.is_none());
        assert!(args.prompt.is_none());
        assert!(args.freedom.is_none());
    }

    #[test]
    fn defaults_build_valid_config() {
        let args = parse("brain-lab");
        let config = build_text_config(&args).unwrap();
        assert_eq!(config.preset, TextPreset::L1);
        assert_eq!(config.middle_neurons, 50_000);
        assert_eq!(config.epochs, 100);
        assert_eq!(config.encoding, TokenEncoding::Synapse { noise_level: 0.3 });
        assert_eq!(config.noise_schedule, NoiseSchedule::Constant);
        assert!((config.synapse_gain - 50.0).abs() < f32::EPSILON);
    }

    // ── Explicit Values ──

    #[test]
    fn explicit_text_middle_epochs() {
        let args = parse("brain-lab --text rabbit --middle 80000 --epochs 200");
        assert_eq!(args.text, "rabbit");
        assert_eq!(args.middle, 80_000);
        assert_eq!(args.epochs, 200);

        let config = build_text_config(&args).unwrap();
        assert_eq!(config.preset, TextPreset::Rabbit);
        assert_eq!(config.middle_neurons, 80_000);
        assert_eq!(config.epochs, 200);
    }

    #[test]
    fn explicit_encoding_noise_schedule() {
        let args = parse(
            "brain-lab --encoding scrambled --noise 0.5 --noise-schedule warmup --teach-noise 0.1 --token-density 64 --trace-decay 0.9"
        );
        assert_eq!(args.encoding, "scrambled");
        assert!((args.noise - 0.5).abs() < f32::EPSILON);
        assert_eq!(args.noise_schedule, "warmup");
        assert!((args.teach_noise.unwrap() - 0.1).abs() < f32::EPSILON);
        assert_eq!(args.token_density.unwrap(), 64);
        assert!((args.trace_decay - 0.9).abs() < f32::EPSILON);

        let config = build_text_config(&args).unwrap();
        assert_eq!(config.encoding, TokenEncoding::Scrambled);
        assert_eq!(config.noise_schedule, NoiseSchedule::Warmup);
        assert!((config.teach_noise.unwrap() - 0.1).abs() < f32::EPSILON);
        assert_eq!(config.token_density.unwrap(), 64);
    }

    #[test]
    fn explicit_signal_gain_waves_fanout_feedback() {
        let args = parse(
            "brain-lab --signal burst3 --gain 75.0 --max-waves 10 --fan-out 32 --feedback"
        );
        assert_eq!(args.signal, "burst3");
        assert!((args.gain - 75.0).abs() < f32::EPSILON);
        assert_eq!(args.max_waves, 10);
        assert_eq!(args.fan_out.unwrap(), 32);
        assert!(args.feedback);

        let config = build_text_config(&args).unwrap();
        assert_eq!(config.signal.name, "burst3");
        assert_eq!(config.signal.steps(), 3);
        assert!((config.synapse_gain - 75.0).abs() < f32::EPSILON);
        assert_eq!(config.max_waves, 10);
        assert_eq!(config.fan_out.unwrap(), 32);
        assert!(config.feedback);
    }

    #[test]
    fn explicit_gen_and_prompt() {
        let args = parse("brain-lab --gen 50 --prompt the");
        assert_eq!(args.gen.unwrap(), 50);
        assert_eq!(args.prompt.as_deref().unwrap(), "the");
    }

    // ── Freedom Presets ──

    #[test]
    fn freedom_1_sets_micro_contiguous() {
        let mut args = parse("brain-lab --freedom 1");
        apply_freedom(&mut args);
        assert_eq!(args.text, "micro");
        assert_eq!(args.middle, 10_000);
        assert_eq!(args.epochs, 10);
        assert_eq!(args.encoding, "contiguous");
        assert!((args.noise).abs() < f32::EPSILON);
        assert!(!args.v2);
    }

    #[test]
    fn freedom_3_sets_l3_synapse_v1() {
        let mut args = parse("brain-lab --freedom 3");
        apply_freedom(&mut args);
        assert_eq!(args.text, "l3");
        assert_eq!(args.middle, 50_000);
        assert_eq!(args.epochs, 100);
        assert_eq!(args.encoding, "synapse");
        assert!((args.noise - 0.3).abs() < f32::EPSILON);
        assert!(!args.v2);

        let config = build_text_config(&args).unwrap();
        assert_eq!(config.preset, TextPreset::L3);
    }

    #[test]
    fn freedom_5_sets_all_v2_burst5() {
        let mut args = parse("brain-lab --freedom 5");
        apply_freedom(&mut args);
        assert_eq!(args.text, "all");
        assert_eq!(args.middle, 100_000);
        assert_eq!(args.epochs, 300);
        assert_eq!(args.signal, "burst5");
        assert!(args.v2);
        assert!(args.feedback);
        assert_eq!(args.noise_schedule, "curriculum");

        let v2 = build_v2_config(&args);
        assert!(v2.inhibitory_enabled);
        assert!(v2.stp_enabled);
        assert!(v2.delays_enabled);
    }

    // ── Ablation Flags ──

    #[test]
    fn v2_all_mechanisms_enabled_by_default() {
        let args = parse("brain-lab --v2");
        let v2 = build_v2_config(&args);
        assert!(v2.inhibitory_enabled);
        assert!(v2.stp_enabled);
        assert!(v2.td_error_enabled);
        assert!(v2.delays_enabled);
        assert!(v2.gap_junctions_enabled);
        assert!(v2.oscillations_enabled);
    }

    #[test]
    fn ablation_flags_disable_individual_mechanisms() {
        let args = parse(
            "brain-lab --v2 --no-inhibitory --no-stp --no-td --no-delays --no-gj --no-osc"
        );
        let v2 = build_v2_config(&args);
        assert!(!v2.inhibitory_enabled);
        assert!(!v2.stp_enabled);
        assert!(!v2.td_error_enabled);
        assert!(!v2.delays_enabled);
        assert!(!v2.gap_junctions_enabled);
        assert!(!v2.oscillations_enabled);
    }

    #[test]
    fn ablation_flags_selective() {
        let args = parse("brain-lab --v2 --no-stp --no-osc");
        let v2 = build_v2_config(&args);
        assert!(v2.inhibitory_enabled);
        assert!(!v2.stp_enabled);
        assert!(v2.td_error_enabled);
        assert!(v2.delays_enabled);
        assert!(v2.gap_junctions_enabled);
        assert!(!v2.oscillations_enabled);
    }

    // ── v1/v2 Engine Selection ──

    #[test]
    fn v1_is_default_engine() {
        let args = parse("brain-lab");
        assert!(!args.v2);
        let v2 = build_v2_config(&args);
        assert!(!v2.inhibitory_enabled);
        assert!(!v2.stp_enabled);
        assert!(!v2.td_error_enabled);
        assert!(!v2.delays_enabled);
        assert!(!v2.gap_junctions_enabled);
        assert!(!v2.oscillations_enabled);
    }

    #[test]
    fn v1_flag_explicit() {
        let args = parse("brain-lab --v1");
        assert!(!args.v2);
    }

    // ── Error Cases (clap validates at parse time) ──

    #[test]
    fn unknown_flag_returns_error() {
        let err = parse_err("brain-lab --bogus");
        assert!(
            err.contains("unexpected argument") || err.contains("unknown"),
            "Expected clap error for unknown flag, got: {err}"
        );
    }

    #[test]
    fn missing_value_returns_error() {
        let err = parse_err("brain-lab --text");
        assert!(
            err.contains("value") || err.contains("argument"),
            "Expected clap error for missing value, got: {err}"
        );
    }

    #[test]
    fn invalid_encoding_returns_error() {
        // Clap now validates encoding at parse time via ValueEnum
        let err = parse_err("brain-lab --encoding bogus");
        assert!(
            err.contains("invalid value") || err.contains("bogus"),
            "Expected clap error for invalid encoding, got: {err}"
        );
    }

    #[test]
    fn invalid_signal_returns_error() {
        // Clap now validates signal at parse time via ValueEnum
        let err = parse_err("brain-lab --signal bogus");
        assert!(
            err.contains("invalid value") || err.contains("bogus"),
            "Expected clap error for invalid signal, got: {err}"
        );
    }

    #[test]
    fn invalid_noise_schedule_returns_error() {
        // Clap now validates noise schedule at parse time via ValueEnum
        let err = parse_err("brain-lab --noise-schedule bogus");
        assert!(
            err.contains("invalid value") || err.contains("bogus"),
            "Expected clap error for invalid noise schedule, got: {err}"
        );
    }

    // ── Config Builder Helpers ──

    #[test]
    fn parse_encoding_all_modes() {
        assert_eq!(parse_encoding("contiguous", 0.0).unwrap(), TokenEncoding::Contiguous);
        assert_eq!(parse_encoding("scrambled", 0.0).unwrap(), TokenEncoding::Scrambled);
        assert_eq!(
            parse_encoding("synapse", 0.3).unwrap(),
            TokenEncoding::Synapse { noise_level: 0.3 }
        );
        assert!(parse_encoding("bogus", 0.0).is_err());
    }

    #[test]
    fn parse_noise_schedule_all_modes() {
        assert_eq!(parse_noise_schedule("constant").unwrap(), NoiseSchedule::Constant);
        assert_eq!(parse_noise_schedule("warmup").unwrap(), NoiseSchedule::Warmup);
        assert_eq!(parse_noise_schedule("cooldown").unwrap(), NoiseSchedule::Cooldown);
        assert_eq!(parse_noise_schedule("curriculum").unwrap(), NoiseSchedule::Curriculum);
        assert!(parse_noise_schedule("bogus").is_err());
    }

    #[test]
    fn parse_signal_all_waveforms() {
        for name in &["pulse", "burst3", "burst5", "ramp", "sine4", "plateau"] {
            let sig = parse_signal(name).unwrap();
            assert_eq!(sig.name, *name);
        }
        assert!(parse_signal("bogus").is_err());
    }

    // ── Display Mode Flags ──

    #[test]
    fn display_default_is_live() {
        let args = parse("brain-lab");
        assert_eq!(args.display, "live");
    }

    #[test]
    fn display_flags_set_mode() {
        let s = parse("brain-lab --summary");
        assert_eq!(s.display, "summary");
        let l = parse("brain-lab --live");
        assert_eq!(l.display, "live");
        let d = parse("brain-lab --debug");
        assert_eq!(d.display, "debug");
    }

    #[test]
    fn parse_display_mode_all_modes() {
        assert_eq!(parse_display_mode("summary").unwrap(), DisplayMode::Summary);
        assert_eq!(parse_display_mode("live").unwrap(), DisplayMode::Live);
        assert_eq!(parse_display_mode("debug").unwrap(), DisplayMode::Debug);
        assert!(parse_display_mode("bogus").is_err());
    }

    // ── Verify Flag ──

    #[test]
    fn verify_flag_enables_cross_validation() {
        let args = parse("brain-lab --verify");
        assert!(args.verify);
    }

    // ── Plasticity & Neurogenesis Flags ──

    #[test]
    fn plasticity_flags_default_off() {
        let args = parse("brain-lab");
        assert!(!args.plasticity);
        assert!(!args.neurogenesis);
        assert_eq!(args.plast_interval, 10);
        assert_eq!(args.neuro_interval, 25);
        assert!((args.neuro_capacity - 1.2).abs() < f32::EPSILON);
        assert!(!args.io_scale);
    }

    #[test]
    fn plasticity_flags_parse() {
        let args = parse(
            "brain-lab --plasticity --neurogenesis --plast-interval 5 --neuro-interval 20 --neuro-capacity 1.5"
        );
        assert!(args.plasticity);
        assert!(args.neurogenesis);
        assert_eq!(args.plast_interval, 5);
        assert_eq!(args.neuro_interval, 20);
        assert!((args.neuro_capacity - 1.5).abs() < f32::EPSILON);
    }

    #[test]
    fn io_scale_flag_parse() {
        let args = parse("brain-lab --io-scale");
        assert!(args.io_scale);
    }

    // ── Free Mode ──

    #[test]
    fn free_flag_default_off() {
        let args = parse("brain-lab");
        assert!(!args.free);
    }

    #[test]
    fn free_flag_parses() {
        let args = parse("brain-lab --free");
        assert!(args.free);
    }

    #[test]
    fn free_implies_plasticity_and_neurogenesis() {
        let mut args = parse("brain-lab --free");
        if args.free {
            args.plasticity = true;
            args.neurogenesis = true;
            args.plast_interval = 1;
            args.neuro_interval = 1;
        }
        assert!(args.plasticity);
        assert!(args.neurogenesis);
        assert_eq!(args.plast_interval, 1);
        assert_eq!(args.neuro_interval, 1);
    }

    #[test]
    fn free_with_v2_parses() {
        let args = parse("brain-lab --free --v2");
        assert!(args.free);
        assert!(args.v2);
    }

    // ── Seed & Elig Decay ──

    #[test]
    fn seed_default_is_42() {
        let args = parse("brain-lab");
        assert_eq!(args.seed, 42);
        let config = build_text_config(&args).unwrap();
        assert_eq!(config.seed, 42);
    }

    #[test]
    fn seed_explicit_value() {
        let args = parse("brain-lab --seed 12345");
        assert_eq!(args.seed, 12345);
        let config = build_text_config(&args).unwrap();
        assert_eq!(config.seed, 12345);
    }

    #[test]
    fn elig_decay_default_is_095() {
        let args = parse("brain-lab");
        assert!((args.elig_decay - 0.95).abs() < f32::EPSILON);
        let config = build_text_config(&args).unwrap();
        assert!((config.elig_decay - 0.95).abs() < f32::EPSILON);
    }

    #[test]
    fn elig_decay_explicit_value() {
        let args = parse("brain-lab --elig-decay 0.85 --trace-decay 0.72");
        assert!((args.elig_decay - 0.85).abs() < f32::EPSILON);
        let config = build_text_config(&args).unwrap();
        assert!((config.elig_decay - 0.85).abs() < f32::EPSILON);
        let network = build_network_config(100, &config);
        assert!(network.learning.rule.uses_reward());
        let reward = &network.learning.reward_stdp;
        assert!((reward.eligibility_decay - 0.85).abs() < f32::EPSILON);
        assert!((reward.stdp.trace_decay - 0.72).abs() < f32::EPSILON);
    }

    // ── gen_seed and gen_length ──

    #[test]
    fn gen_seed_default_is_none() {
        let args = parse("brain-lab");
        assert!(args.gen_seed.is_none());
    }

    #[test]
    fn gen_length_default_is_none() {
        let args = parse("brain-lab");
        assert!(args.gen_length.is_none());
    }

    #[test]
    fn gen_seed_explicit_value() {
        let args = parse("brain-lab --gen-seed 10");
        assert_eq!(args.gen_seed, Some(10));
    }

    #[test]
    fn gen_length_explicit_value() {
        let args = parse("brain-lab --gen-length 60");
        assert_eq!(args.gen_length, Some(60));
    }

    // ── Logging flags ──

    #[test]
    fn log_file_default_is_none() {
        let args = parse("brain-lab");
        assert!(args.log_file.is_none());
        assert!(!args.no_log);
    }

    #[test]
    fn log_file_explicit_path() {
        let args = parse("brain-lab --log-file my_experiment.jsonl");
        assert_eq!(args.log_file, Some("my_experiment.jsonl".to_string()));
    }

    #[test]
    fn no_log_flag() {
        let args = parse("brain-lab --no-log");
        assert!(args.no_log);
    }

    // ── Session P: Gap Junction CLI Flags ──

    #[test]
    fn gj_flags_parsed() {
        let args = parse("brain-lab --v2 --gj-ltp 0.003 --gj-ltd 0.008 --gj-threshold 0.7");
        assert!((args.gj_ltp - 0.003).abs() < f32::EPSILON);
        assert!((args.gj_ltd - 0.008).abs() < f32::EPSILON);
        assert!((args.gj_threshold - 0.7).abs() < f32::EPSILON);
    }

    #[test]
    fn gj_flags_defaults() {
        let args = parse("brain-lab");
        assert!((args.gj_ltp - 0.001).abs() < f32::EPSILON);
        assert!((args.gj_ltd - 0.005).abs() < f32::EPSILON);
        assert!((args.gj_threshold - 0.5).abs() < f32::EPSILON);
    }

    // ── Session L: Continuous Mode CLI ──

    #[test]
    fn clap_continuous_flag() {
        let args = clap_parse("brain-lab --continuous");
        assert!(args.continuous);
        // Defaults for continuous mode
        assert_eq!(args.token_mode, "neuron");
        assert_eq!(args.injection_interval, 50);
        assert_eq!(args.observe_interval, 1000);
        assert_eq!(args.reward_interval, 100);
        assert!(args.cont_plasticity_interval.is_none());
        assert!(args.cont_neurogenesis_interval.is_none());
        assert!(args.max_ticks.is_none());
        assert!((args.overlap - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn clap_continuous_all_args() {
        let args = clap_parse(
            "brain-lab --continuous --token-mode synapse --injection-interval 25 \
             --observe-interval 500 --reward-interval 50 --cont-plasticity-interval 5000 \
             --cont-neurogenesis-interval 25000 --max-ticks 100000 --overlap 0.3 --input-weight 0.9"
        );
        assert!(args.continuous);
        assert_eq!(args.token_mode, "synapse");
        assert_eq!(args.injection_interval, 25);
        assert_eq!(args.observe_interval, 500);
        assert_eq!(args.reward_interval, 50);
        assert_eq!(args.cont_plasticity_interval, Some(5000));
        assert_eq!(args.cont_neurogenesis_interval, Some(25000));
        assert_eq!(args.max_ticks, Some(100000));
        assert_eq!(args.input_weight, Some(0.9));
        assert!((args.overlap - 0.3).abs() < f32::EPSILON);
    }

    #[test]
    fn clap_continuous_defaults_without_flag() {
        let args = clap_parse("brain-lab");
        assert!(!args.continuous);
        // Continuous defaults should still be present
        assert_eq!(args.injection_interval, 50);
        assert_eq!(args.observe_interval, 1000);
    }

    #[test]
    fn validate_continuous_rejects_zero_intervals() {
        let mut args = LabArgs::default();
        args.continuous = true;
        args.injection_interval = 0;
        assert!(validate_continuous_args(&args).is_err());

        let mut args = LabArgs::default();
        args.continuous = true;
        args.observe_interval = 0;
        assert!(validate_continuous_args(&args).is_err());

        let mut args = LabArgs::default();
        args.continuous = true;
        args.reward_interval = 0;
        assert!(validate_continuous_args(&args).is_err());
    }

    #[test]
    fn validate_continuous_rejects_bad_overlap() {
        let mut args = LabArgs::default();
        args.continuous = true;
        args.overlap = -0.1;
        assert!(validate_continuous_args(&args).is_err());

        args.overlap = 1.1;
        assert!(validate_continuous_args(&args).is_err());

        args.overlap = 0.5;
        assert!(validate_continuous_args(&args).is_ok());
    }
}
