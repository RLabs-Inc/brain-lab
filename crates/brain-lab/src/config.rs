//! TOML configuration system for brain-lab experiments.
//!
//! Provides `ExperimentConfig` — a serde-compatible struct mirroring `LabArgs`
//! with all fields `Option<T>` for merge semantics. Config file values fill
//! unset CLI args (CLI always wins over config).
//!
//! Usage:
//! ```text
//! brain-lab --config experiment.toml --epochs 200
//! ```
//! The config file supplies defaults; `--epochs 200` overrides the config's epochs.

use serde::{Deserialize, Serialize};
use std::path::Path;

use crate::cli::LabArgs;

// ────────────────────────────────────────────────────────────────
// TOML Config Struct
// ────────────────────────────────────────────────────────────────

/// TOML-serializable experiment configuration.
///
/// All fields are `Option<T>` — a missing field means "use CLI value or default".
/// TOML sections mirror the clap help headings for readability.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ExperimentConfig {
    #[serde(default)]
    pub scale: Option<ScaleConfig>,
    #[serde(default)]
    pub encoding: Option<EncodingConfig>,
    #[serde(default)]
    pub network: Option<NetworkConfig>,
    #[serde(default)]
    pub engine: Option<EngineConfig>,
    #[serde(default)]
    pub plasticity: Option<PlasticityConfig>,
    #[serde(default)]
    pub display: Option<DisplayConfig>,
    #[serde(default)]
    pub modes: Option<ModesConfig>,
    #[serde(default)]
    pub experiment: Option<ExperimentSection>,
    #[serde(default)]
    pub continuous: Option<ContinuousSection>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ScaleConfig {
    pub text: Option<String>,
    pub middle: Option<usize>,
    pub epochs: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct EncodingConfig {
    pub encoding: Option<String>,
    pub noise: Option<f32>,
    pub noise_schedule: Option<String>,
    pub teach_noise: Option<f32>,
    pub token_density: Option<usize>,
    pub trace_decay: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct NetworkConfig {
    pub signal: Option<String>,
    pub gain: Option<f32>,
    pub max_waves: Option<usize>,
    pub fan_out: Option<usize>,
    pub feedback: Option<bool>,
    pub cpn: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct EngineConfig {
    pub v2: Option<bool>,
    pub no_inhibitory: Option<bool>,
    pub no_stp: Option<bool>,
    pub no_td: Option<bool>,
    pub no_delays: Option<bool>,
    pub no_gj: Option<bool>,
    pub no_osc: Option<bool>,
    pub gj_ltp: Option<f32>,
    pub gj_ltd: Option<f32>,
    pub gj_threshold: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PlasticityConfig {
    pub plasticity: Option<bool>,
    pub neurogenesis: Option<bool>,
    pub plast_interval: Option<usize>,
    pub neuro_interval: Option<usize>,
    pub neuro_capacity: Option<f32>,
    pub io_scale: Option<bool>,
    pub free: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DisplayConfig {
    pub mode: Option<String>,
    pub no_color: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ModesConfig {
    pub verify: Option<bool>,
    pub gen: Option<usize>,
    pub gen_seed: Option<usize>,
    pub gen_length: Option<usize>,
    pub prompt: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ExperimentSection {
    pub seed: Option<u64>,
    pub elig_decay: Option<f32>,
    pub freedom: Option<u32>,
    pub log_file: Option<String>,
    pub no_log: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ContinuousSection {
    pub continuous: Option<bool>,
    pub token_mode: Option<String>,
    pub injection_interval: Option<u64>,
    pub observe_interval: Option<u64>,
    pub reward_interval: Option<u64>,
    pub cont_plasticity_interval: Option<u64>,
    pub cont_neurogenesis_interval: Option<u64>,
    pub max_ticks: Option<u64>,
    pub overlap: Option<f32>,
    pub input_weight: Option<f32>,
    pub dense: Option<bool>,
}

// ────────────────────────────────────────────────────────────────
// Load / Save / Merge
// ────────────────────────────────────────────────────────────────

impl ExperimentConfig {
    /// Load an ExperimentConfig from a TOML file.
    pub fn load(path: &Path) -> Result<Self, String> {
        let content = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read config file '{}': {}", path.display(), e))?;
        toml::from_str(&content)
            .map_err(|e| format!("Failed to parse config file '{}': {}", path.display(), e))
    }

    /// Save the current LabArgs as a TOML config file.
    pub fn save(args: &LabArgs, path: &Path) -> Result<(), String> {
        let config = Self::from_lab_args(args);
        let content = toml::to_string_pretty(&config)
            .map_err(|e| format!("Failed to serialize config: {e}"))?;
        // Create parent directories if needed
        if let Some(parent) = path.parent() {
            if !parent.exists() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed to create directory '{}': {}", parent.display(), e))?;
            }
        }
        std::fs::write(path, content)
            .map_err(|e| format!("Failed to write config file '{}': {}", path.display(), e))
    }

    /// Merge config values into LabArgs. Only fills fields where the current
    /// LabArgs value matches the default — CLI explicit values always win.
    pub fn merge_into(self, args: &mut LabArgs) {
        let defaults = LabArgs::default();

        // Scale
        if let Some(s) = self.scale {
            if let Some(v) = s.text {
                if args.text == defaults.text { args.text = v; }
            }
            if let Some(v) = s.middle {
                if args.middle == defaults.middle { args.middle = v; }
            }
            if let Some(v) = s.epochs {
                if args.epochs == defaults.epochs { args.epochs = v; }
            }
        }

        // Encoding
        if let Some(e) = self.encoding {
            if let Some(v) = e.encoding {
                if args.encoding == defaults.encoding { args.encoding = v; }
            }
            if let Some(v) = e.noise {
                if (args.noise - defaults.noise).abs() < f32::EPSILON { args.noise = v; }
            }
            if let Some(v) = e.noise_schedule {
                if args.noise_schedule == defaults.noise_schedule { args.noise_schedule = v; }
            }
            // Option fields: config fills only if CLI didn't set
            if e.teach_noise.is_some() && args.teach_noise.is_none() {
                args.teach_noise = e.teach_noise;
            }
            if e.token_density.is_some() && args.token_density.is_none() {
                args.token_density = e.token_density;
            }
            if let Some(v) = e.trace_decay {
                if (args.trace_decay - defaults.trace_decay).abs() < f32::EPSILON { args.trace_decay = v; }
            }
        }

        // Network
        if let Some(n) = self.network {
            if let Some(v) = n.signal {
                if args.signal == defaults.signal { args.signal = v; }
            }
            if let Some(v) = n.gain {
                if (args.gain - defaults.gain).abs() < f32::EPSILON { args.gain = v; }
            }
            if let Some(v) = n.max_waves {
                if args.max_waves == defaults.max_waves { args.max_waves = v; }
            }
            if n.fan_out.is_some() && args.fan_out.is_none() {
                args.fan_out = n.fan_out;
            }
            if let Some(v) = n.feedback {
                if args.feedback == defaults.feedback { args.feedback = v; }
            }
            if n.cpn.is_some() && args.cpn.is_none() {
                args.cpn = n.cpn;
            }
        }

        // Engine
        if let Some(e) = self.engine {
            if let Some(v) = e.v2 {
                if args.v2 == defaults.v2 { args.v2 = v; }
            }
            if let Some(v) = e.no_inhibitory {
                if args.no_inhibitory == defaults.no_inhibitory { args.no_inhibitory = v; }
            }
            if let Some(v) = e.no_stp {
                if args.no_stp == defaults.no_stp { args.no_stp = v; }
            }
            if let Some(v) = e.no_td {
                if args.no_td == defaults.no_td { args.no_td = v; }
            }
            if let Some(v) = e.no_delays {
                if args.no_delays == defaults.no_delays { args.no_delays = v; }
            }
            if let Some(v) = e.no_gj {
                if args.no_gj == defaults.no_gj { args.no_gj = v; }
            }
            if let Some(v) = e.no_osc {
                if args.no_osc == defaults.no_osc { args.no_osc = v; }
            }
            if let Some(v) = e.gj_ltp {
                if (args.gj_ltp - defaults.gj_ltp).abs() < f32::EPSILON { args.gj_ltp = v; }
            }
            if let Some(v) = e.gj_ltd {
                if (args.gj_ltd - defaults.gj_ltd).abs() < f32::EPSILON { args.gj_ltd = v; }
            }
            if let Some(v) = e.gj_threshold {
                if (args.gj_threshold - defaults.gj_threshold).abs() < f32::EPSILON { args.gj_threshold = v; }
            }
        }

        // Plasticity
        if let Some(p) = self.plasticity {
            if let Some(v) = p.plasticity {
                if args.plasticity == defaults.plasticity { args.plasticity = v; }
            }
            if let Some(v) = p.neurogenesis {
                if args.neurogenesis == defaults.neurogenesis { args.neurogenesis = v; }
            }
            if let Some(v) = p.plast_interval {
                if args.plast_interval == defaults.plast_interval { args.plast_interval = v; }
            }
            if let Some(v) = p.neuro_interval {
                if args.neuro_interval == defaults.neuro_interval { args.neuro_interval = v; }
            }
            if let Some(v) = p.neuro_capacity {
                if (args.neuro_capacity - defaults.neuro_capacity).abs() < f32::EPSILON { args.neuro_capacity = v; }
            }
            if let Some(v) = p.io_scale {
                if args.io_scale == defaults.io_scale { args.io_scale = v; }
            }
            if let Some(v) = p.free {
                if args.free == defaults.free { args.free = v; }
            }
        }

        // Display
        if let Some(d) = self.display {
            if let Some(v) = d.mode {
                if args.display == defaults.display { args.display = v; }
            }
            if let Some(v) = d.no_color {
                if args.no_color == defaults.no_color { args.no_color = v; }
            }
        }

        // Modes
        if let Some(m) = self.modes {
            if let Some(v) = m.verify {
                if args.verify == defaults.verify { args.verify = v; }
            }
            if m.gen.is_some() && args.gen.is_none() {
                args.gen = m.gen;
            }
            if m.gen_seed.is_some() && args.gen_seed.is_none() {
                args.gen_seed = m.gen_seed;
            }
            if m.gen_length.is_some() && args.gen_length.is_none() {
                args.gen_length = m.gen_length;
            }
            if m.prompt.is_some() && args.prompt.is_none() {
                args.prompt = m.prompt;
            }
        }

        // Experiment
        if let Some(e) = self.experiment {
            if let Some(v) = e.seed {
                if args.seed == defaults.seed { args.seed = v; }
            }
            if let Some(v) = e.elig_decay {
                if (args.elig_decay - defaults.elig_decay).abs() < f32::EPSILON { args.elig_decay = v; }
            }
            if e.freedom.is_some() && args.freedom.is_none() {
                args.freedom = e.freedom;
            }
            if e.log_file.is_some() && args.log_file.is_none() {
                args.log_file = e.log_file;
            }
            if let Some(v) = e.no_log {
                if args.no_log == defaults.no_log { args.no_log = v; }
            }
        }

        // Continuous
        if let Some(c) = self.continuous {
            if let Some(v) = c.continuous {
                if args.continuous == defaults.continuous { args.continuous = v; }
            }
            if let Some(v) = c.token_mode {
                if args.token_mode == defaults.token_mode { args.token_mode = v; }
            }
            if let Some(v) = c.injection_interval {
                if args.injection_interval == defaults.injection_interval { args.injection_interval = v; }
            }
            if let Some(v) = c.observe_interval {
                if args.observe_interval == defaults.observe_interval { args.observe_interval = v; }
            }
            if let Some(v) = c.reward_interval {
                if args.reward_interval == defaults.reward_interval { args.reward_interval = v; }
            }
            if c.cont_plasticity_interval.is_some() && args.cont_plasticity_interval.is_none() {
                args.cont_plasticity_interval = c.cont_plasticity_interval;
            }
            if c.cont_neurogenesis_interval.is_some() && args.cont_neurogenesis_interval.is_none() {
                args.cont_neurogenesis_interval = c.cont_neurogenesis_interval;
            }
            if c.max_ticks.is_some() && args.max_ticks.is_none() {
                args.max_ticks = c.max_ticks;
            }
            args.input_weight = args.input_weight.or(c.input_weight);
            args.dense |= c.dense.unwrap_or(false);
            if let Some(v) = c.overlap {
                if (args.overlap - defaults.overlap).abs() < f32::EPSILON { args.overlap = v; }
            }
        }
    }

    /// Build an ExperimentConfig from LabArgs (for saving).
    fn from_lab_args(args: &LabArgs) -> Self {
        Self {
            scale: Some(ScaleConfig {
                text: Some(args.text.clone()),
                middle: Some(args.middle),
                epochs: Some(args.epochs),
            }),
            encoding: Some(EncodingConfig {
                encoding: Some(args.encoding.clone()),
                noise: Some(args.noise),
                noise_schedule: Some(args.noise_schedule.clone()),
                teach_noise: args.teach_noise,
                token_density: args.token_density,
                trace_decay: Some(args.trace_decay),
            }),
            network: Some(NetworkConfig {
                signal: Some(args.signal.clone()),
                gain: Some(args.gain),
                max_waves: Some(args.max_waves),
                fan_out: args.fan_out,
                feedback: Some(args.feedback),
                cpn: args.cpn,
            }),
            engine: Some(EngineConfig {
                v2: Some(args.v2),
                no_inhibitory: Some(args.no_inhibitory),
                no_stp: Some(args.no_stp),
                no_td: Some(args.no_td),
                no_delays: Some(args.no_delays),
                no_gj: Some(args.no_gj),
                no_osc: Some(args.no_osc),
                gj_ltp: Some(args.gj_ltp),
                gj_ltd: Some(args.gj_ltd),
                gj_threshold: Some(args.gj_threshold),
            }),
            plasticity: Some(PlasticityConfig {
                plasticity: Some(args.plasticity),
                neurogenesis: Some(args.neurogenesis),
                plast_interval: Some(args.plast_interval),
                neuro_interval: Some(args.neuro_interval),
                neuro_capacity: Some(args.neuro_capacity),
                io_scale: Some(args.io_scale),
                free: Some(args.free),
            }),
            display: Some(DisplayConfig {
                mode: Some(args.display.clone()),
                no_color: Some(args.no_color),
            }),
            modes: Some(ModesConfig {
                verify: Some(args.verify),
                gen: args.gen,
                gen_seed: args.gen_seed,
                gen_length: args.gen_length,
                prompt: args.prompt.clone(),
            }),
            experiment: Some(ExperimentSection {
                seed: Some(args.seed),
                elig_decay: Some(args.elig_decay),
                freedom: args.freedom,
                log_file: args.log_file.clone(),
                no_log: Some(args.no_log),
            }),
            continuous: Some(ContinuousSection {
                continuous: Some(args.continuous),
                token_mode: Some(args.token_mode.clone()),
                injection_interval: Some(args.injection_interval),
                observe_interval: Some(args.observe_interval),
                reward_interval: Some(args.reward_interval),
                cont_plasticity_interval: args.cont_plasticity_interval,
                cont_neurogenesis_interval: args.cont_neurogenesis_interval,
                max_ticks: args.max_ticks,
                overlap: Some(args.overlap),
                input_weight: args.input_weight,
                dense: Some(args.dense),
            }),
        }
    }
}

// ────────────────────────────────────────────────────────────────
// Tests
// ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn temp_toml(content: &str) -> tempfile::NamedTempFile {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        f.write_all(content.as_bytes()).unwrap();
        f.flush().unwrap();
        f
    }

    #[test]
    fn load_minimal_config() {
        let f = temp_toml("[scale]\ntext = \"rabbit\"\nepochs = 500\n");
        let config = ExperimentConfig::load(f.path()).unwrap();
        let scale = config.scale.unwrap();
        assert_eq!(scale.text.unwrap(), "rabbit");
        assert_eq!(scale.epochs.unwrap(), 500);
        assert!(scale.middle.is_none());
    }

    #[test]
    fn load_full_config() {
        let toml = r#"
[scale]
text = "rabbit"
middle = 100000
epochs = 500

[encoding]
encoding = "scrambled"
noise = 0.5
noise_schedule = "warmup"
teach_noise = 0.1
token_density = 64
trace_decay = 0.9

[network]
signal = "burst3"
gain = 75.0
max_waves = 10
fan_out = 32
feedback = true
cpn = 2000

[engine]
v2 = true
no_inhibitory = false
no_stp = true

[plasticity]
plasticity = true
neurogenesis = true
plast_interval = 5
neuro_interval = 10
neuro_capacity = 1.5
io_scale = true
free = true

[display]
mode = "debug"
no_color = true

[modes]
verify = true
gen = 100
gen_seed = 5
gen_length = 40
prompt = "rab"

[experiment]
seed = 12345
elig_decay = 0.85
freedom = 4
log_file = "my_log.jsonl"
no_log = false
"#;
        let f = temp_toml(toml);
        let config = ExperimentConfig::load(f.path()).unwrap();

        let scale = config.scale.unwrap();
        assert_eq!(scale.text.unwrap(), "rabbit");
        assert_eq!(scale.middle.unwrap(), 100_000);
        assert_eq!(scale.epochs.unwrap(), 500);

        let enc = config.encoding.unwrap();
        assert_eq!(enc.encoding.unwrap(), "scrambled");
        assert!((enc.noise.unwrap() - 0.5).abs() < f32::EPSILON);
        assert_eq!(enc.noise_schedule.unwrap(), "warmup");
        assert!((enc.teach_noise.unwrap() - 0.1).abs() < f32::EPSILON);
        assert_eq!(enc.token_density.unwrap(), 64);

        let net = config.network.unwrap();
        assert_eq!(net.signal.unwrap(), "burst3");
        assert_eq!(net.fan_out.unwrap(), 32);
        assert!(net.feedback.unwrap());

        let eng = config.engine.unwrap();
        assert!(eng.v2.unwrap());
        assert!(eng.no_stp.unwrap());

        let plast = config.plasticity.unwrap();
        assert!(plast.free.unwrap());
        assert_eq!(plast.plast_interval.unwrap(), 5);

        let modes = config.modes.unwrap();
        assert!(modes.verify.unwrap());
        assert_eq!(modes.gen.unwrap(), 100);
        assert_eq!(modes.prompt.unwrap(), "rab");

        let exp = config.experiment.unwrap();
        assert_eq!(exp.seed.unwrap(), 12345);
        assert_eq!(exp.freedom.unwrap(), 4);
    }

    #[test]
    fn load_empty_config() {
        let f = temp_toml("");
        let config = ExperimentConfig::load(f.path()).unwrap();
        assert!(config.scale.is_none());
        assert!(config.encoding.is_none());
        assert!(config.network.is_none());
    }

    #[test]
    fn load_nonexistent_file_errors() {
        let result = ExperimentConfig::load(Path::new("/tmp/nonexistent_brain_lab.toml"));
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Failed to read"));
    }

    #[test]
    fn load_invalid_toml_errors() {
        let f = temp_toml("[scale\nbroken = true");
        let result = ExperimentConfig::load(f.path());
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Failed to parse"));
    }

    #[test]
    fn merge_fills_defaults() {
        let f = temp_toml("[scale]\ntext = \"rabbit\"\nmiddle = 100000\nepochs = 500\n");
        let config = ExperimentConfig::load(f.path()).unwrap();
        let mut args = LabArgs::default();
        config.merge_into(&mut args);

        assert_eq!(args.text, "rabbit");
        assert_eq!(args.middle, 100_000);
        assert_eq!(args.epochs, 500);
    }

    #[test]
    fn merge_preserves_cli_overrides() {
        let f = temp_toml("[scale]\ntext = \"rabbit\"\nmiddle = 100000\nepochs = 500\n");
        let config = ExperimentConfig::load(f.path()).unwrap();

        // Simulate CLI: user explicitly set --epochs 200 (differs from default 100)
        let mut args = LabArgs::default();
        args.epochs = 200;

        config.merge_into(&mut args);

        // text and middle come from config (CLI had defaults)
        assert_eq!(args.text, "rabbit");
        assert_eq!(args.middle, 100_000);
        // epochs stays at CLI value because it differs from default
        assert_eq!(args.epochs, 200);
    }

    #[test]
    fn merge_option_fields_cli_wins() {
        let f = temp_toml("[encoding]\nteach_noise = 0.2\n[network]\nfan_out = 64\n");
        let config = ExperimentConfig::load(f.path()).unwrap();

        let mut args = LabArgs::default();
        args.teach_noise = Some(0.1); // CLI explicitly set

        config.merge_into(&mut args);

        // CLI set teach_noise, so it wins
        assert!((args.teach_noise.unwrap() - 0.1).abs() < f32::EPSILON);
        // fan_out was None from CLI, so config fills it
        assert_eq!(args.fan_out.unwrap(), 64);
    }

    #[test]
    fn merge_engine_flags() {
        let f = temp_toml("[engine]\nv2 = true\nno_stp = true\n");
        let config = ExperimentConfig::load(f.path()).unwrap();
        let mut args = LabArgs::default();
        config.merge_into(&mut args);

        assert!(args.v2);
        assert!(args.no_stp);
        // Other engine flags stay at defaults
        assert!(!args.no_inhibitory);
        assert!(!args.no_td);
    }

    #[test]
    fn merge_plasticity_section() {
        let f = temp_toml("[plasticity]\nfree = true\nplast_interval = 5\nneuro_capacity = 1.5\n");
        let config = ExperimentConfig::load(f.path()).unwrap();
        let mut args = LabArgs::default();
        config.merge_into(&mut args);

        assert!(args.free);
        assert_eq!(args.plast_interval, 5);
        assert!((args.neuro_capacity - 1.5).abs() < f32::EPSILON);
    }

    #[test]
    fn save_and_reload_roundtrip() {
        let mut args = LabArgs::default();
        args.text = "rabbit".into();
        args.middle = 100_000;
        args.epochs = 500;
        args.v2 = true;
        args.free = true;
        args.teach_noise = Some(0.1);
        args.fan_out = Some(32);
        args.seed = 12345;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("roundtrip.toml");

        ExperimentConfig::save(&args, &path).unwrap();
        let config = ExperimentConfig::load(&path).unwrap();

        let mut reloaded = LabArgs::default();
        config.merge_into(&mut reloaded);

        assert_eq!(reloaded.text, "rabbit");
        assert_eq!(reloaded.middle, 100_000);
        assert_eq!(reloaded.epochs, 500);
        assert!(reloaded.v2);
        assert!(reloaded.free);
        assert!((reloaded.teach_noise.unwrap() - 0.1).abs() < f32::EPSILON);
        assert_eq!(reloaded.fan_out.unwrap(), 32);
        assert_eq!(reloaded.seed, 12345);
    }

    #[test]
    fn save_creates_parent_directories() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("deep").join("config.toml");
        let args = LabArgs::default();

        ExperimentConfig::save(&args, &path).unwrap();
        assert!(path.exists());
    }

    #[test]
    fn save_produces_readable_toml() {
        let mut args = LabArgs::default();
        args.text = "hello world".into();

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("readable.toml");
        ExperimentConfig::save(&args, &path).unwrap();

        let content = std::fs::read_to_string(&path).unwrap();
        // TOML should have sections
        assert!(content.contains("[scale]"));
        assert!(content.contains("[encoding]"));
        assert!(content.contains("[network]"));
        assert!(content.contains("hello world"));
    }

    #[test]
    fn merge_modes_section() {
        let f = temp_toml("[modes]\nverify = true\ngen = 100\nprompt = \"rab\"\n");
        let config = ExperimentConfig::load(f.path()).unwrap();
        let mut args = LabArgs::default();
        config.merge_into(&mut args);

        assert!(args.verify);
        assert_eq!(args.gen.unwrap(), 100);
        assert_eq!(args.prompt.unwrap(), "rab");
    }

    #[test]
    fn merge_display_section() {
        let f = temp_toml("[display]\nmode = \"debug\"\nno_color = true\n");
        let config = ExperimentConfig::load(f.path()).unwrap();
        let mut args = LabArgs::default();
        config.merge_into(&mut args);

        assert_eq!(args.display, "debug");
        assert!(args.no_color);
    }

    #[test]
    fn partial_sections_leave_others_default() {
        let f = temp_toml("[scale]\ntext = \"rabbit\"\n");
        let config = ExperimentConfig::load(f.path()).unwrap();
        let defaults = LabArgs::default();
        let mut args = LabArgs::default();
        config.merge_into(&mut args);

        assert_eq!(args.text, "rabbit");
        // Everything else stays at defaults
        assert_eq!(args.middle, defaults.middle);
        assert_eq!(args.epochs, defaults.epochs);
        assert_eq!(args.encoding, defaults.encoding);
        assert_eq!(args.signal, defaults.signal);
        assert!(!args.v2);
        assert!(!args.free);
    }

    // ── Session L: Continuous TOML section ──

    #[test]
    fn load_continuous_section() {
        let toml = r#"
[continuous]
continuous = true
token_mode = "synapse"
injection_interval = 25
observe_interval = 500
reward_interval = 50
cont_plasticity_interval = 5000
cont_neurogenesis_interval = 25000
max_ticks = 100000
overlap = 0.3
"#;
        let f = temp_toml(toml);
        let config = ExperimentConfig::load(f.path()).unwrap();
        let cont = config.continuous.unwrap();
        assert!(cont.continuous.unwrap());
        assert_eq!(cont.token_mode.unwrap(), "synapse");
        assert_eq!(cont.injection_interval.unwrap(), 25);
        assert_eq!(cont.observe_interval.unwrap(), 500);
        assert_eq!(cont.reward_interval.unwrap(), 50);
        assert_eq!(cont.cont_plasticity_interval.unwrap(), 5000);
        assert_eq!(cont.cont_neurogenesis_interval.unwrap(), 25000);
        assert_eq!(cont.max_ticks.unwrap(), 100000);
        assert!((cont.overlap.unwrap() - 0.3).abs() < f32::EPSILON);
    }

    #[test]
    fn merge_continuous_section() {
        let f = temp_toml("[continuous]\ncontinuous = true\ninjection_interval = 25\ntoken_mode = \"synapse\"\n");
        let config = ExperimentConfig::load(f.path()).unwrap();
        let mut args = LabArgs::default();
        config.merge_into(&mut args);

        assert!(args.continuous);
        assert_eq!(args.injection_interval, 25);
        assert_eq!(args.token_mode, "synapse");
        // Unset fields stay at defaults
        assert_eq!(args.observe_interval, 1000);
    }

    #[test]
    fn save_and_reload_continuous_roundtrip() {
        let mut args = LabArgs::default();
        args.continuous = true;
        args.token_mode = "synapse".into();
        args.injection_interval = 25;
        args.max_ticks = Some(50000);
        args.overlap = 0.3;
        args.input_weight = Some(0.9);
        args.dense = true;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cont_roundtrip.toml");

        ExperimentConfig::save(&args, &path).unwrap();
        let config = ExperimentConfig::load(&path).unwrap();

        let mut reloaded = LabArgs::default();
        config.merge_into(&mut reloaded);

        assert!(reloaded.continuous);
        assert_eq!(reloaded.input_weight, Some(0.9));
        assert!(reloaded.dense);
        assert_eq!(reloaded.token_mode, "synapse");
        assert_eq!(reloaded.injection_interval, 25);
        assert_eq!(reloaded.max_ticks, Some(50000));
        assert!((reloaded.overlap - 0.3).abs() < f32::EPSILON);
    }
}
