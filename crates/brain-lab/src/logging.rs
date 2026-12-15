//! JSONL structured logging for brain-lab experiments.
//!
//! Each experiment produces a `.jsonl` file where:
//! - Line 1: `ExperimentMetadata` (config snapshot, timestamp, ID)
//! - Lines 2+: `EpochRecord` (per-epoch metrics, one line per epoch)
//!
//! The log file is human-readable (one JSON object per line) and machine-parseable
//! for post-mortem analysis with standard tools (jq, Python, etc.).

use serde::Serialize;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

// ────────────────────────────────────────────────────────────────
// Record Types
// ────────────────────────────────────────────────────────────────

/// First line of the log file — full experiment configuration snapshot.
#[derive(Debug, Serialize)]
pub struct ExperimentMetadata {
    pub record_type: &'static str, // Always "metadata"
    pub experiment_id: String,
    pub timestamp: String,
    pub config: ConfigSnapshot,
}

/// Snapshot of all experiment configuration at start time.
#[derive(Debug, Serialize)]
pub struct ConfigSnapshot {
    pub text: String,
    pub middle_neurons: usize,
    pub epochs: usize,
    pub encoding: String,
    pub noise: f32,
    pub noise_schedule: String,
    pub teach_noise: Option<f32>,
    pub token_density: Option<usize>,
    pub trace_decay: f32,
    pub signal: String,
    pub gain: f32,
    pub max_waves: usize,
    pub fan_out: Option<usize>,
    pub feedback: bool,
    pub cpn: Option<usize>,
    pub v2: bool,
    pub no_inhibitory: bool,
    pub no_stp: bool,
    pub no_td: bool,
    pub no_delays: bool,
    pub no_gj: bool,
    pub no_osc: bool,
    pub gj_ltp: f32,
    pub gj_ltd: f32,
    pub gj_threshold: f32,
    pub plasticity: bool,
    pub neurogenesis: bool,
    pub plast_interval: usize,
    pub neuro_interval: usize,
    pub neuro_capacity: f32,
    pub io_scale: bool,
    pub free: bool,
    pub seed: u64,
    pub elig_decay: f32,
    pub io_size: usize,
    pub npt: usize,
    pub vocab_size: usize,
    pub total_neurons: usize,
    pub total_synapses: usize,
}

/// Per-epoch record — one per line after metadata.
#[derive(Debug, Serialize)]
pub struct EpochRecord {
    pub record_type: &'static str, // Always "epoch"
    pub epoch: usize,
    pub timestamp_ms: u64,
    pub epoch_secs: f32,
    pub elapsed_secs: f32,

    // Core metrics
    pub c_diff: f32,
    pub accuracy: f32,
    pub cvr: f32,
    pub train_spikes: u64,
    pub train_waves: usize,
    pub total_neurons: usize,
    pub firing_rate: f32,

    // Optional detail records
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weights: Option<WeightStatsRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plasticity: Option<PlasticityRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub neurogenesis: Option<NeurogenesisRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chemistry: Option<ChemistryRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub autonomy: Option<AutonomyRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub predictions: Option<PredictionRecord>,
}

#[derive(Debug, Serialize)]
pub struct WeightStatsRecord {
    pub mean: f32,
    pub std: f32,
    pub min: f32,
    pub max: f32,
    pub active: u64,
    pub total: u64,
}

#[derive(Debug, Serialize)]
pub struct PlasticityRecord {
    pub active_synapses: u64,
    pub total_synapses: u64,
    pub last_pruned: u32,
    pub last_grown: u32,
    pub updated: bool,
    pub adaptive_prune_threshold: Option<f32>,
    pub adaptive_growth_weight: Option<f32>,
}

#[derive(Debug, Serialize)]
pub struct NeurogenesisRecord {
    pub alive: usize,
    pub capacity: usize,
    pub peak_alive: usize,
    pub last_born: u32,
    pub last_died: u32,
    pub updated: bool,
    pub adaptive_birth_threshold: Option<f32>,
    pub adaptive_cpn: Option<u32>,
}

#[derive(Debug, Serialize)]
pub struct ChemistryRecord {
    pub dopamine: f32,
    pub norepinephrine: f32,
    pub acetylcholine: f32,
    pub serotonin: f32,
    pub teach_strength: f32,
    pub td_expected_reward: Option<f32>,
}

#[derive(Debug, Serialize)]
pub struct AutonomyRecord {
    pub network_derived_count: usize,
    pub partially_derived_count: usize,
    pub total_params: usize,
    pub prune_source: String,
    pub grow_source: String,
    pub death_source: String,
    pub birth_source: String,
    pub wire_source: String,
    pub ne_mult_source: String,
    pub serotonin_mult_source: String,
    pub profile_source: String,
    pub prune_pct_source: String,
    pub drift_rate_source: String,
    pub dist_cost_source: String,
    pub wt_var_source: String,
    pub breakpoint_source: String,
}

#[derive(Debug, Serialize)]
pub struct PredictionRecord {
    pub want: String,
    pub got: String,
    pub accuracy: f32,
    pub match_count: usize,
    pub total_count: usize,
}

// ────────────────────────────────────────────────────────────────
// Continuous-mode record types
// ────────────────────────────────────────────────────────────────

/// Metadata for a continuous-mode experiment (first line of log file).
#[derive(Debug, Serialize)]
pub struct ContinuousMetadata {
    pub record_type: &'static str, // Always "continuous_metadata"
    pub schema_version: u32,
    pub experiment_id: String,
    pub timestamp: String,
    pub config: ContinuousConfigSnapshot,
}

/// Snapshot of continuous experiment configuration.
#[derive(Debug, Serialize)]
pub struct ContinuousConfigSnapshot {
    pub use_sparse: bool,
    pub input_weight: Option<f32>,
    pub overlap: Option<f32>,
    pub scoring_window: usize,
    pub text: String,
    pub token_mode: String,
    pub input_size: usize,
    pub network_size: usize,
    pub output_size: usize,
    pub cpn: usize,
    pub injection_interval: u64,
    pub observe_interval: u64,
    pub reward_interval: u64,
    pub plasticity_interval: Option<u64>,
    pub neurogenesis_interval: Option<u64>,
    pub max_ticks: Option<u64>,
    pub seed: u32,
    /// Allocated capacity including any headroom for neurogenesis.
    pub total_neurons: usize,
    pub total_synapses: usize,
}

/// Per-observation record for continuous mode (one per observe_interval).
#[derive(Debug, Serialize)]
pub struct ContinuousObservationRecord {
    pub record_type: &'static str, // Always "observation"
    pub tick: u64,
    pub timestamp_ms: u64,
    pub elapsed_secs: f32,

    // Latest completed character. Multiple observations may share a scored_tick.
    pub scored_tick: u64,
    pub injected_char: char,
    /// Null for silence or a tie. An abstention counts as a miss.
    pub predicted_char: Option<char>,
    pub expected_char: char,
    pub correct: bool,
    pub confidence: f32,

    // Rolling metrics
    pub window_count: usize,
    pub abstentions: usize,
    pub coverage: f32,
    pub majority_accuracy: f32,
    pub beats_majority: bool,
    pub accuracy: f32,
    pub separation: f32,
    pub stability: f32,

    pub trend_slope: f64,

    // Spike counts by zone (input, middle, output) in the completed window.
    pub zone_spikes: [u64; 3],
    pub firing_rate: f32,
    pub alive_neurons: usize,
    pub active_synapses: usize,

    // Optional detail records
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weights: Option<WeightStatsRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chemistry: Option<ChemistryRecord>,
}

/// One final record even when the display interval outlasts the experiment.
#[derive(Debug, Serialize)]
pub struct ContinuousSummaryRecord {
    pub record_type: &'static str,
    pub total_ticks: u64,
    pub total_predictions: u64,
    pub total_abstentions: u64,
    pub total_correct: u64,
    pub total_zone_spikes: [u64; 3],
    /// Final metrics use the same rolling window as the observations.
    pub window_count: usize,
    pub final_accuracy: f32,
    pub majority_accuracy: f32,
    pub coverage: f32,
    pub beats_majority: bool,
}

// ────────────────────────────────────────────────────────────────
// EpochRecord builder from display data
// ────────────────────────────────────────────────────────────────

impl EpochRecord {
    /// Build an EpochRecord from display data + a few extra metrics.
    ///
    /// This maps the display-layer `EpochDisplayData` to the logging-layer
    /// `EpochRecord`, converting each optional display struct to its log record.
    pub fn from_display_data(
        data: &brain_viz::EpochDisplayData,
        firing_rate: f32,
        correct_count: usize,
        test_count: usize,
    ) -> Self {
        Self {
            record_type: "epoch",
            epoch: data.epoch,
            timestamp_ms: now_ms(),
            epoch_secs: data.epoch_secs,
            elapsed_secs: data.elapsed_secs,
            c_diff: data.c_diff,
            accuracy: data.accuracy,
            cvr: data.cvr,
            train_spikes: data.train_spikes,
            train_waves: data.train_waves,
            total_neurons: data.total_neurons,
            firing_rate,
            weights: data.weights.as_ref().map(|w| WeightStatsRecord {
                mean: w.mean,
                std: w.std,
                min: w.min,
                max: w.max,
                active: w.active,
                total: w.total,
            }),
            plasticity: data.plasticity.as_ref().map(|p| PlasticityRecord {
                active_synapses: p.active_synapses,
                total_synapses: p.total_synapses,
                last_pruned: p.last_pruned,
                last_grown: p.last_grown,
                updated: p.updated_this_epoch,
                adaptive_prune_threshold: p.adaptive_prune_threshold,
                adaptive_growth_weight: p.adaptive_growth_weight,
            }),
            neurogenesis: data.neurogenesis.as_ref().map(|n| NeurogenesisRecord {
                alive: n.alive,
                capacity: n.capacity,
                peak_alive: n.peak_alive,
                last_born: n.last_born,
                last_died: n.last_died,
                updated: n.updated_this_epoch,
                adaptive_birth_threshold: n.adaptive_birth_threshold,
                adaptive_cpn: n.adaptive_cpn,
            }),
            chemistry: data.chemistry.as_ref().map(|c| ChemistryRecord {
                dopamine: c.dopamine,
                norepinephrine: c.norepinephrine,
                acetylcholine: c.acetylcholine,
                serotonin: c.serotonin,
                teach_strength: c.teach_strength,
                td_expected_reward: c.td_expected_reward,
            }),
            autonomy: data.autonomy.as_ref().map(|a| AutonomyRecord {
                network_derived_count: a.network_derived_count,
                partially_derived_count: a.partially_derived_count,
                total_params: a.total_params,
                prune_source: a.prune_source.clone(),
                grow_source: a.grow_source.clone(),
                death_source: a.death_source.clone(),
                birth_source: a.birth_source.clone(),
                wire_source: a.wire_source.clone(),
                ne_mult_source: a.ne_mult_source.clone(),
                serotonin_mult_source: a.serotonin_mult_source.clone(),
                profile_source: a.profile_source.clone(),
                prune_pct_source: a.prune_pct_source.clone(),
                drift_rate_source: a.drift_rate_source.clone(),
                dist_cost_source: a.dist_cost_source.clone(),
                wt_var_source: a.wt_var_source.clone(),
                breakpoint_source: a.breakpoint_source.clone(),
            }),
            predictions: Some(PredictionRecord {
                want: data.want.clone(),
                got: data.got.clone(),
                accuracy: data.accuracy,
                match_count: correct_count,
                total_count: test_count,
            }),
        }
    }
}

// ────────────────────────────────────────────────────────────────
// ExperimentLog
// ────────────────────────────────────────────────────────────────

/// Buffered JSONL writer for experiment logs.
///
/// Usage:
/// 1. `ExperimentLog::create(path, metadata)` — opens file, writes metadata line
/// 2. `log.log_epoch(record)` — writes one epoch per line, flushes every 10 epochs
/// 3. `log.finalize()` — final flush + close
pub struct ExperimentLog {
    writer: BufWriter<File>,
    epochs_since_flush: usize,
    path: PathBuf,
}

impl ExperimentLog {
    /// Create a new log file and write the metadata header line.
    pub fn create(path: &Path, metadata: &ExperimentMetadata) -> io::Result<Self> {
        // Auto-create parent directory
        if let Some(parent) = path.parent() {
            if !parent.exists() {
                fs::create_dir_all(parent)?;
            }
        }

        let file = File::create(path)?;
        let mut writer = BufWriter::with_capacity(64 * 1024, file);

        // Write metadata as first line
        let json = serde_json::to_string(metadata)
            .map_err(io::Error::other)?;
        writeln!(writer, "{json}")?;
        writer.flush()?; // Always flush metadata immediately

        Ok(Self {
            writer,
            epochs_since_flush: 0,
            path: path.to_path_buf(),
        })
    }

    /// Log one epoch record. Flushes to disk every 10 epochs.
    pub fn log_epoch(&mut self, record: &EpochRecord) -> io::Result<()> {
        let json = serde_json::to_string(record)
            .map_err(io::Error::other)?;
        writeln!(self.writer, "{json}")?;

        self.epochs_since_flush += 1;
        if self.epochs_since_flush >= 10 {
            self.writer.flush()?;
            self.epochs_since_flush = 0;
        }

        Ok(())
    }

    /// Create a new log file for continuous mode and write the metadata header.
    pub fn create_continuous(
        path: &Path,
        metadata: &ContinuousMetadata,
    ) -> io::Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.exists() {
                fs::create_dir_all(parent)?;
            }
        }

        let file = File::create(path)?;
        let mut writer = BufWriter::with_capacity(64 * 1024, file);

        let json = serde_json::to_string(metadata).map_err(io::Error::other)?;
        writeln!(writer, "{json}")?;
        writer.flush()?;

        Ok(Self {
            writer,
            epochs_since_flush: 0,
            path: path.to_path_buf(),
        })
    }

    /// Log one continuous-mode observation record.
    pub fn log_observation(&mut self, record: &ContinuousObservationRecord) -> io::Result<()> {
        let json = serde_json::to_string(record).map_err(io::Error::other)?;
        writeln!(self.writer, "{json}")?;

        self.epochs_since_flush += 1;
        if self.epochs_since_flush >= 10 {
            self.writer.flush()?;
            self.epochs_since_flush = 0;
        }

        Ok(())
    }

    pub fn log_continuous_summary(&mut self, record: &ContinuousSummaryRecord) -> io::Result<()> {
        let json = serde_json::to_string(record).map_err(io::Error::other)?;
        writeln!(self.writer, "{json}")
    }

    /// Final flush and close.
    pub fn finalize(mut self) -> io::Result<PathBuf> {
        self.writer.flush()?;
        Ok(self.path)
    }

    /// Path to the log file.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

// ────────────────────────────────────────────────────────────────
// Helpers
// ────────────────────────────────────────────────────────────────

/// Generate experiment ID from timestamp: "exp_20260303_065500"
pub fn generate_experiment_id() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    // Simple timestamp-based ID (no uuid dependency)
    format!("exp_{secs}")
}

/// Generate ISO-8601-ish timestamp string.
pub fn timestamp_string() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    // Format as YYYYMMDD_HHMMSS (UTC) without chrono
    let days = secs / 86400;
    let time_of_day = secs % 86400;
    let hours = time_of_day / 3600;
    let minutes = (time_of_day % 3600) / 60;
    let seconds = time_of_day % 60;

    // Approximate date from epoch days (good enough for experiment IDs)
    let (year, month, day) = days_to_ymd(days);
    format!("{year:04}{month:02}{day:02}_{hours:02}{minutes:02}{seconds:02}")
}

/// Convert days since epoch to (year, month, day).
fn days_to_ymd(days: u64) -> (u64, u64, u64) {
    // Simplified civil calendar calculation
    let z = days + 719468;
    let era = z / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m, d)
}

/// Generate default log file path: `logs/experiment_<timestamp>.jsonl`
pub fn default_log_path() -> PathBuf {
    let ts = timestamp_string();
    PathBuf::from(format!("logs/experiment_{ts}.jsonl"))
}

/// Current time in milliseconds since epoch (for epoch records).
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

// ────────────────────────────────────────────────────────────────
// Tests
// ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufRead;

    fn sample_metadata() -> ExperimentMetadata {
        ExperimentMetadata {
            record_type: "metadata",
            experiment_id: "exp_test_001".to_string(),
            timestamp: "20260303_120000".to_string(),
            config: ConfigSnapshot {
                text: "rabbit".to_string(),
                middle_neurons: 50_000,
                epochs: 100,
                encoding: "synapse".to_string(),
                noise: 0.3,
                noise_schedule: "constant".to_string(),
                teach_noise: None,
                token_density: None,
                trace_decay: 0.95,
                signal: "burst5".to_string(),
                gain: 1.0,
                max_waves: 8,
                fan_out: Some(5),
                feedback: true,
                cpn: Some(1000),
                v2: true,
                no_inhibitory: false,
                no_stp: false,
                no_td: false,
                no_delays: false,
                no_gj: false,
                no_osc: false,
                gj_ltp: 0.001,
                gj_ltd: 0.005,
                gj_threshold: 0.5,
                plasticity: true,
                neurogenesis: true,
                plast_interval: 1,
                neuro_interval: 1,
                neuro_capacity: 1.2,
                io_scale: true,
                free: true,
                seed: 42,
                elig_decay: 0.95,
                io_size: 600,
                npt: 100,
                vocab_size: 6,
                total_neurons: 100_600,
                total_synapses: 250_000_000,
            },
        }
    }

    fn sample_epoch(epoch: usize) -> EpochRecord {
        EpochRecord {
            record_type: "epoch",
            epoch,
            timestamp_ms: 1709467200000 + epoch as u64 * 1000,
            epoch_secs: 1.5,
            elapsed_secs: epoch as f32 * 1.5,
            c_diff: 0.01 * (epoch + 1) as f32,
            accuracy: 0.05 * epoch as f32,
            cvr: 0.2,
            train_spikes: 50000,
            train_waves: 3,
            total_neurons: 50000,
            firing_rate: 0.05,
            weights: Some(WeightStatsRecord {
                mean: 0.12,
                std: 0.05,
                min: 0.001,
                max: 0.85,
                active: 800_000,
                total: 1_000_000,
            }),
            plasticity: None,
            neurogenesis: None,
            chemistry: Some(ChemistryRecord {
                dopamine: 0.3,
                norepinephrine: 0.1,
                acetylcholine: 1.0,
                serotonin: 0.0,
                teach_strength: 200.0,
                td_expected_reward: Some(0.02),
            }),
            autonomy: None,
            predictions: Some(PredictionRecord {
                want: "rabbit".to_string(),
                got: "rabxbt".to_string(),
                accuracy: 0.67,
                match_count: 4,
                total_count: 6,
            }),
        }
    }

    #[test]
    fn log_creates_file_and_writes_metadata() {
        let dir = std::env::temp_dir().join("brain_lab_test_log_create");
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("test.jsonl");

        let meta = sample_metadata();
        let log = ExperimentLog::create(&path, &meta).expect("should create log");
        let returned_path = log.finalize().expect("should finalize");

        assert_eq!(returned_path, path);
        assert!(path.exists());

        // Read and verify first line is valid JSON with record_type "metadata"
        let file = File::open(&path).unwrap();
        let reader = io::BufReader::new(file);
        let lines: Vec<String> = reader.lines().map(|l| l.unwrap()).collect();
        assert_eq!(lines.len(), 1, "metadata only, no epochs");

        let val: serde_json::Value = serde_json::from_str(&lines[0]).unwrap();
        assert_eq!(val["record_type"], "metadata");
        assert_eq!(val["experiment_id"], "exp_test_001");
        assert_eq!(val["config"]["text"], "rabbit");
        assert_eq!(val["config"]["middle_neurons"], 50000);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn log_writes_epoch_records_as_valid_json() {
        let dir = std::env::temp_dir().join("brain_lab_test_log_epochs");
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("test.jsonl");

        let meta = sample_metadata();
        let mut log = ExperimentLog::create(&path, &meta).unwrap();
        for i in 0..5 {
            log.log_epoch(&sample_epoch(i)).unwrap();
        }
        log.finalize().unwrap();

        let file = File::open(&path).unwrap();
        let reader = io::BufReader::new(file);
        let lines: Vec<String> = reader.lines().map(|l| l.unwrap()).collect();
        assert_eq!(lines.len(), 6, "1 metadata + 5 epochs");

        // Line 0 = metadata
        let meta_val: serde_json::Value = serde_json::from_str(&lines[0]).unwrap();
        assert_eq!(meta_val["record_type"], "metadata");

        // Lines 1-5 = epoch records
        for (i, line) in lines[1..].iter().enumerate() {
            let val: serde_json::Value = serde_json::from_str(line).unwrap();
            assert_eq!(val["record_type"], "epoch");
            assert_eq!(val["epoch"], i);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn log_auto_creates_parent_directory() {
        let dir = std::env::temp_dir().join("brain_lab_test_auto_dir/nested/deep");
        let _ = fs::remove_dir_all(std::env::temp_dir().join("brain_lab_test_auto_dir"));
        let path = dir.join("test.jsonl");

        assert!(!dir.exists());
        let log = ExperimentLog::create(&path, &sample_metadata()).unwrap();
        log.finalize().unwrap();
        assert!(path.exists());

        let _ = fs::remove_dir_all(std::env::temp_dir().join("brain_lab_test_auto_dir"));
    }

    #[test]
    fn log_flushes_every_10_epochs() {
        let dir = std::env::temp_dir().join("brain_lab_test_flush");
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("test.jsonl");

        let mut log = ExperimentLog::create(&path, &sample_metadata()).unwrap();

        // Write 9 epochs — should NOT have flushed yet (only metadata flushed)
        for i in 0..9 {
            log.log_epoch(&sample_epoch(i)).unwrap();
        }
        assert_eq!(log.epochs_since_flush, 9);

        // Write 10th epoch — should trigger flush
        log.log_epoch(&sample_epoch(9)).unwrap();
        assert_eq!(log.epochs_since_flush, 0);

        log.finalize().unwrap();

        // All 11 lines should be in the file
        let file = File::open(&path).unwrap();
        let reader = io::BufReader::new(file);
        let count = reader.lines().count();
        assert_eq!(count, 11, "1 metadata + 10 epochs");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn epoch_record_optional_fields_omitted_when_none() {
        let record = EpochRecord {
            record_type: "epoch",
            epoch: 0,
            timestamp_ms: 0,
            epoch_secs: 1.0,
            elapsed_secs: 1.0,
            c_diff: 0.01,
            accuracy: 0.1,
            cvr: 0.15,
            train_spikes: 1000,
            train_waves: 2,
            total_neurons: 10000,
            firing_rate: 0.03,
            weights: None,
            plasticity: None,
            neurogenesis: None,
            chemistry: None,
            autonomy: None,
            predictions: None,
        };

        let json = serde_json::to_string(&record).unwrap();
        let val: serde_json::Value = serde_json::from_str(&json).unwrap();

        // Optional fields should not appear in JSON
        assert!(val.get("weights").is_none());
        assert!(val.get("plasticity").is_none());
        assert!(val.get("neurogenesis").is_none());
        assert!(val.get("chemistry").is_none());
        assert!(val.get("autonomy").is_none());
        assert!(val.get("predictions").is_none());

        // Required fields should be present
        assert!(val.get("c_diff").is_some());
        assert!(val.get("accuracy").is_some());
        assert!(val.get("epoch").is_some());
    }

    #[test]
    fn epoch_record_with_all_optional_fields() {
        let record = EpochRecord {
            record_type: "epoch",
            epoch: 10,
            timestamp_ms: 1709467210000,
            epoch_secs: 2.5,
            elapsed_secs: 25.0,
            c_diff: 0.085,
            accuracy: 0.52,
            cvr: 0.41,
            train_spikes: 120000,
            train_waves: 4,
            total_neurons: 50000,
            firing_rate: 0.06,
            weights: Some(WeightStatsRecord {
                mean: 0.12,
                std: 0.05,
                min: 0.001,
                max: 0.85,
                active: 800_000,
                total: 1_000_000,
            }),
            plasticity: Some(PlasticityRecord {
                active_synapses: 800_000,
                total_synapses: 1_000_000,
                last_pruned: 5000,
                last_grown: 3000,
                updated: true,
                adaptive_prune_threshold: Some(0.002),
                adaptive_growth_weight: Some(0.15),
            }),
            neurogenesis: Some(NeurogenesisRecord {
                alive: 48000,
                capacity: 60000,
                peak_alive: 50000,
                last_born: 200,
                last_died: 50,
                updated: true,
                adaptive_birth_threshold: Some(0.45),
                adaptive_cpn: Some(120),
            }),
            chemistry: Some(ChemistryRecord {
                dopamine: 0.35,
                norepinephrine: 0.12,
                acetylcholine: 1.0,
                serotonin: 0.0,
                teach_strength: 120.0,
                td_expected_reward: Some(0.05),
            }),
            autonomy: Some(AutonomyRecord {
                network_derived_count: 27,
                partially_derived_count: 2,
                total_params: 29,
                prune_source: "sigmoid".to_string(),
                grow_source: "med*urg".to_string(),
                death_source: "p25".to_string(),
                birth_source: "mean".to_string(),
                wire_source: "0.62out".to_string(),
                ne_mult_source: "2.05←NE/acc".to_string(),
                serotonin_mult_source: "0.73←sat/20".to_string(),
                profile_source: "neutral+drift".to_string(),
                prune_pct_source: "sigmoid(0.062)".to_string(),
                drift_rate_source: "0.032←|Δ|".to_string(),
                dist_cost_source: "p95=3.2→0.94".to_string(),
                wt_var_source: "0.012←std*0.1".to_string(),
                breakpoint_source: "std/3=0.003".to_string(),
            }),
            predictions: Some(PredictionRecord {
                want: "rabbit".to_string(),
                got: "rabbit".to_string(),
                accuracy: 1.0,
                match_count: 6,
                total_count: 6,
            }),
        };

        let json = serde_json::to_string(&record).unwrap();
        let val: serde_json::Value = serde_json::from_str(&json).unwrap();

        // All optional fields present
        assert!(val.get("weights").is_some());
        assert!(val.get("plasticity").is_some());
        assert!(val.get("neurogenesis").is_some());
        assert!(val.get("chemistry").is_some());
        assert!(val.get("autonomy").is_some());
        assert!(val.get("predictions").is_some());
        assert_eq!(val["predictions"]["accuracy"], 1.0);
    }

    #[test]
    fn metadata_contains_full_config_snapshot() {
        let meta = sample_metadata();
        let json = serde_json::to_string(&meta).unwrap();
        let val: serde_json::Value = serde_json::from_str(&json).unwrap();

        let config = &val["config"];
        assert_eq!(config["text"], "rabbit");
        assert_eq!(config["v2"], true);
        assert_eq!(config["free"], true);
        assert_eq!(config["seed"], 42);
        assert_eq!(config["io_size"], 600);
        assert_eq!(config["total_synapses"], 250_000_000u64);
    }

    #[test]
    fn generate_experiment_id_has_prefix() {
        let id = generate_experiment_id();
        assert!(id.starts_with("exp_"));
        assert!(id.len() > 4);
    }

    #[test]
    fn timestamp_string_format() {
        let ts = timestamp_string();
        // Format: YYYYMMDD_HHMMSS (15 chars)
        assert_eq!(ts.len(), 15, "timestamp should be 15 chars: {ts}");
        assert_eq!(&ts[8..9], "_", "separator at position 8");
    }

    #[test]
    fn default_log_path_format() {
        let path = default_log_path();
        let s = path.to_string_lossy();
        assert!(s.starts_with("logs/experiment_"));
        assert!(s.ends_with(".jsonl"));
    }

    #[test]
    fn days_to_ymd_epoch() {
        // 1970-01-01
        let (y, m, d) = days_to_ymd(0);
        assert_eq!((y, m, d), (1970, 1, 1));
    }

    #[test]
    fn days_to_ymd_known_date() {
        // 2026-03-03 = day 20515 since epoch
        // (2026-1970)*365 + leap_days + (jan=31 + feb=28 + mar=3 - 1)
        // Approximate: check it gives March 2026
        let days_2026_03_03 = 20515;
        let (y, m, d) = days_to_ymd(days_2026_03_03);
        assert_eq!(y, 2026);
        assert_eq!(m, 3);
        assert_eq!(d, 3);
    }

    #[test]
    fn from_display_data_maps_core_fields() {
        use brain_viz::EpochDisplayData;

        let data = EpochDisplayData {
            epoch: 5,
            total_epochs: 100,
            epoch_secs: 2.5,
            elapsed_secs: 12.5,
            c_diff: 0.042,
            accuracy: 0.33,
            cvr: 0.25,
            train_spikes: 80_000,
            total_neurons: 52_000,
            train_waves: 4,
            c_diff_history: vec![0.01, 0.02, 0.03, 0.04, 0.042],
            accuracy_history: vec![0.1, 0.2, 0.25, 0.3, 0.33],
            peak_c_diff: 0.042,
            peak_c_diff_epoch: 5,
            peak_accuracy: 0.33,
            peak_accuracy_epoch: 5,
            want: "rabbit".into(),
            got: "rabxbt".into(),
            gen_seed: None,
            gen_text: None,
            gen_confidences: vec![],
            plasticity: None,
            neurogenesis: None,
            weights: None,
            chemistry: None,
            autonomy: None,
        };

        let record = EpochRecord::from_display_data(&data, 0.05, 4, 6);

        assert_eq!(record.record_type, "epoch");
        assert_eq!(record.epoch, 5);
        assert!((record.c_diff - 0.042).abs() < f32::EPSILON);
        assert!((record.accuracy - 0.33).abs() < f32::EPSILON);
        assert_eq!(record.train_spikes, 80_000);
        assert!((record.firing_rate - 0.05).abs() < f32::EPSILON);
        assert!(record.weights.is_none());
        assert!(record.plasticity.is_none());

        let preds = record.predictions.unwrap();
        assert_eq!(preds.want, "rabbit");
        assert_eq!(preds.got, "rabxbt");
        assert_eq!(preds.match_count, 4);
        assert_eq!(preds.total_count, 6);
    }

    #[test]
    fn from_display_data_maps_optional_details() {
        use brain_viz::{
            EpochDisplayData, WeightDisplay, ChemistryDisplay,
            PlasticityDisplay, NeurogenesisDisplay, AutonomyDisplay,
        };

        let data = EpochDisplayData {
            epoch: 10,
            total_epochs: 100,
            epoch_secs: 3.0,
            elapsed_secs: 30.0,
            c_diff: 0.08,
            accuracy: 0.5,
            cvr: 0.35,
            train_spikes: 120_000,
            total_neurons: 50_000,
            train_waves: 5,
            c_diff_history: vec![0.08],
            accuracy_history: vec![0.5],
            peak_c_diff: 0.08,
            peak_c_diff_epoch: 10,
            peak_accuracy: 0.5,
            peak_accuracy_epoch: 10,
            want: "cat".into(),
            got: "cat".into(),
            gen_seed: None,
            gen_text: None,
            gen_confidences: vec![],
            plasticity: Some(PlasticityDisplay {
                active_synapses: 800_000,
                total_synapses: 1_000_000,
                last_pruned: 5000,
                last_grown: 3000,
                updated_this_epoch: true,
                next_update_epoch: 11,
                adaptive_prune_threshold: Some(0.002),
                adaptive_growth_weight: Some(0.15),
                prev_active_pct: None,
            }),
            neurogenesis: Some(NeurogenesisDisplay {
                alive: 48_000,
                capacity: 60_000,
                peak_alive: 50_000,
                last_born: 200,
                last_died: 50,
                updated_this_epoch: true,
                next_update_epoch: 11,
                adaptive_birth_threshold: Some(0.45),
                adaptive_cpn: Some(120),
                prev_alive: None,
            }),
            weights: Some(WeightDisplay {
                mean: 0.12,
                std: 0.05,
                min: 0.001,
                max: 0.85,
                active: 800_000,
                total: 1_000_000,
                prev_mean: None,
                prev_active_pct: None,
            }),
            chemistry: Some(ChemistryDisplay {
                dopamine: 0.4,
                norepinephrine: 0.1,
                acetylcholine: 1.0,
                serotonin: 0.0,
                teach_strength: 125.0,
                teach_max: 250.0,
                td_expected_reward: Some(0.03),
            }),
            autonomy: Some(AutonomyDisplay {
                prune_source: "sigmoid".into(),
                grow_source: "med*urg".into(),
                death_source: "p25".into(),
                birth_source: "mean".into(),
                wire_source: "0.50".into(),
                ne_mult_source: "2.00←NE/acc".into(),
                serotonin_mult_source: "0.70←sat/0".into(),
                profile_source: "neutral+drift".into(),
                prune_pct_source: "sigmoid(0.05)".into(),
                drift_rate_source: "0.01←|Δ|".into(),
                dist_cost_source: "p95→0.5".into(),
                wt_var_source: "0.01←std*0.1".into(),
                breakpoint_source: "std/3=0.002".into(),
                network_derived_count: 27,
                partially_derived_count: 2,
                total_params: 29,
            }),
        };

        let record = EpochRecord::from_display_data(&data, 0.06, 3, 3);

        // Weights mapped
        let w = record.weights.unwrap();
        assert!((w.mean - 0.12).abs() < f32::EPSILON);
        assert_eq!(w.active, 800_000);

        // Plasticity mapped
        let p = record.plasticity.unwrap();
        assert_eq!(p.active_synapses, 800_000);
        assert_eq!(p.last_pruned, 5000);
        assert!(p.updated);
        assert!((p.adaptive_prune_threshold.unwrap() - 0.002).abs() < f32::EPSILON);

        // Neurogenesis mapped
        let n = record.neurogenesis.unwrap();
        assert_eq!(n.alive, 48_000);
        assert_eq!(n.last_born, 200);

        // Chemistry mapped
        let c = record.chemistry.unwrap();
        assert!((c.dopamine - 0.4).abs() < f32::EPSILON);
        assert!((c.teach_strength - 125.0).abs() < f32::EPSILON);

        // Autonomy mapped
        let a = record.autonomy.unwrap();
        assert_eq!(a.network_derived_count, 27);
        assert_eq!(a.prune_source, "sigmoid");
        assert_eq!(a.ne_mult_source, "2.00←NE/acc");
        assert_eq!(a.serotonin_mult_source, "0.70←sat/0");
        assert_eq!(a.profile_source, "neutral+drift");
        assert_eq!(a.prune_pct_source, "sigmoid(0.05)");
        assert_eq!(a.drift_rate_source, "0.01←|Δ|");
        assert_eq!(a.dist_cost_source, "p95→0.5");
        assert_eq!(a.wt_var_source, "0.01←std*0.1");
        assert_eq!(a.breakpoint_source, "std/3=0.002");
    }

    // ── Session K: Continuous JSONL logging tests ────────────────────────

    fn sample_continuous_metadata() -> ContinuousMetadata {
        ContinuousMetadata {
            record_type: "continuous_metadata",
            schema_version: 2,
            experiment_id: "exp_cont_001".to_string(),
            timestamp: "20260304_160000".to_string(),
            config: ContinuousConfigSnapshot {
                use_sparse: true,
                input_weight: None,
                overlap: None,
                scoring_window: 100,
                text: "hello".to_string(),
                token_mode: "neuron".to_string(),
                input_size: 500,
                network_size: 10_000,
                output_size: 500,
                cpn: 100,
                injection_interval: 50,
                observe_interval: 1000,
                reward_interval: 100,
                plasticity_interval: Some(10_000),
                neurogenesis_interval: None,
                max_ticks: Some(100_000),
                seed: 42,
                total_neurons: 11_000,
                total_synapses: 1_100_000,
            },
        }
    }

    fn sample_observation(tick: u64) -> ContinuousObservationRecord {
        ContinuousObservationRecord {
            record_type: "observation",
            tick,
            timestamp_ms: 1709467200000 + tick,
            elapsed_secs: tick as f32 * 0.001,
            scored_tick: tick,
            injected_char: 'h',
            predicted_char: Some('e'),
            expected_char: 'l',
            window_count: 100,
            abstentions: 18,
            coverage: 0.82,
            majority_accuracy: 0.4,
            beats_majority: false,
            zone_spikes: [10, 20, 3],
            correct: false,
            confidence: 0.12,
            accuracy: 0.25,
            separation: 0.18,
            stability: 0.45,
            firing_rate: 0.042,
            alive_neurons: 11_000,
            active_synapses: 1_050_000,
            trend_slope: 0.002,
            weights: Some(WeightStatsRecord {
                mean: 0.05,
                std: 0.02,
                min: 0.001,
                max: 0.15,
                active: 1_050_000,
                total: 1_100_000,
            }),
            chemistry: None,
        }
    }

    #[test]
    fn continuous_log_creates_with_metadata() {
        let dir = std::env::temp_dir().join("brain_lab_test_cont_meta");
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("test.jsonl");

        let meta = sample_continuous_metadata();
        let log = ExperimentLog::create_continuous(&path, &meta).expect("should create log");
        log.finalize().expect("should finalize");

        let file = File::open(&path).unwrap();
        let reader = io::BufReader::new(file);
        let lines: Vec<String> = reader.lines().map(|l| l.unwrap()).collect();
        assert_eq!(lines.len(), 1);

        let val: serde_json::Value = serde_json::from_str(&lines[0]).unwrap();
        assert_eq!(val["record_type"], "continuous_metadata");
        assert_eq!(val["config"]["token_mode"], "neuron");
        assert_eq!(val["config"]["input_size"], 500);
        assert_eq!(val["config"]["observe_interval"], 1000);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn continuous_log_writes_observation_records() {
        let dir = std::env::temp_dir().join("brain_lab_test_cont_obs");
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("test.jsonl");

        let meta = sample_continuous_metadata();
        let mut log = ExperimentLog::create_continuous(&path, &meta).unwrap();
        for tick in [1000, 2000, 3000] {
            log.log_observation(&sample_observation(tick)).unwrap();
        }
        log.finalize().unwrap();

        let file = File::open(&path).unwrap();
        let reader = io::BufReader::new(file);
        let lines: Vec<String> = reader.lines().map(|l| l.unwrap()).collect();
        assert_eq!(lines.len(), 4, "1 metadata + 3 observations");

        // Verify observation records
        for (i, tick) in [1000u64, 2000, 3000].iter().enumerate() {
            let val: serde_json::Value = serde_json::from_str(&lines[i + 1]).unwrap();
            assert_eq!(val["record_type"], "observation");
            assert_eq!(val["tick"], *tick);
            assert_eq!(val["predicted_char"], "e");
            assert_eq!(val["correct"], false);
            assert_eq!(val["injected_char"], "h");
            assert_eq!(val["zone_spikes"][2], 3);
            assert_eq!(val["beats_majority"], false);
            assert_eq!(val["abstentions"], 18);
            assert!(val.get("learning_detected").is_none());
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn continuous_observation_record_omits_none_fields() {
        let record = sample_observation(1000);
        let json = serde_json::to_string(&record).unwrap();
        let val: serde_json::Value = serde_json::from_str(&json).unwrap();

        // weights present, chemistry absent
        assert!(val.get("weights").is_some());
        assert!(val.get("chemistry").is_none());

        // Descriptive metrics survive serialization.
        assert!(val.get("majority_accuracy").is_some());
        assert!(val.get("trend_slope").is_some());
    }
}
