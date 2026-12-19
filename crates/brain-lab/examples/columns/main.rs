//! Compare execution of one recurrent circuit. No language model or chat
//! frontend. Verification is separate from the warm timing harness.
mod corrections;
#[cfg(all(target_os = "macos", feature = "metal"))]
mod device;
mod inputs;
#[cfg(all(target_os = "macos", feature = "metal"))]
mod timing;

use brain_core::columns::{Network, Spec, Wiring, COLUMNS, MAX_ROWS, SILENCE};
use clap::Parser;
use inputs::{lessons, shuffled, Mode, Rows};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Parser)]
#[command(
    about = "Check a single recurrent stream with 32 columns and eight candidates per column"
)]
struct Args {
    /// Comma-separated powers of two, 4096..268435456. Largest device test needs over 10 GiB free.
    #[arg(long, value_delimiter = ',', default_value = "1048576")]
    cells: Vec<usize>,
    #[arg(long, default_value_t = 42)]
    seed: u32,
    /// Print one machine-readable record per configuration.
    #[arg(long)]
    json: bool,
    /// Follow one changed member per pair for four corrections.
    #[arg(long)]
    corrections: bool,
    /// Time checked release-build requests instead of auditing every spike.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[arg(long, conflicts_with = "corrections")]
    bench: bool,
}

fn wiring_name(spec: Spec) -> &'static str {
    match spec.wiring {
        Wiring::Plastic => "plastic",
        Wiring::Fixed => "fixed",
    }
}

fn verify(
    spec: Spec,
    #[cfg(all(target_os = "macos", feature = "metal"))] kernels: &brain_gpu::columns::Kernels,
    _trace: bool,
) -> Result<Value> {
    let mut cpu = Network::new(spec);
    #[cfg(all(target_os = "macos", feature = "metal"))]
    let mut fleet = device::Fleet::new(kernels, spec)?;
    let data = lessons(spec.seed, 1025);
    let mut digest = Sha256::new();
    let mut phases = vec![];
    let mut decisions = 0;
    let mut predictions = 0;
    for teacher in 0..2 {
        for (phase, mode) in [
            ("first", Mode::Teach),
            ("second", Mode::Teach),
            ("replay", Mode::Replay),
            ("unfamiliar", Mode::Novel),
            ("insertion", Mode::Insert),
        ] {
            let seed = spec.seed.wrapping_add(phases.len() as u32);
            let mut order = shuffled(&data, seed);
            if !matches!(mode, Mode::Teach) {
                order = data.iter().collect();
            }
            let mut silent = 0;
            let mut correct = 0;
            for (index, chunk) in order.chunks(MAX_ROWS).enumerate() {
                let rows = Rows::new(chunk.iter().copied(), teacher, mode);
                let batch = rows.batch();
                let reference = cpu.run(batch, true);
                #[cfg(all(target_os = "macos", feature = "metal"))]
                fleet
                    .check(batch, &reference, _trace)
                    .map_err(|err| format!("{phase}, teacher {teacher}, command {index}: {err}"))?;
                #[cfg(not(all(target_os = "macos", feature = "metal")))]
                let _ = index;
                decisions += reference.trace.len() * COLUMNS;
                predictions += reference.predictions.len();
                for spikes in &reference.trace {
                    for id in spikes {
                        digest.update(id.to_le_bytes());
                    }
                }
                for (&prediction, &expected) in reference.predictions.iter().zip(&rows.answers) {
                    digest.update(prediction.to_le_bytes());
                    silent += usize::from(prediction == SILENCE);
                    correct += usize::from(prediction == u32::from(expected));
                }
            }
            #[cfg(all(target_os = "macos", feature = "metal"))]
            fleet.audit(&cpu)?;
            // Unfamiliar requests have no target. Do not score coincidences.
            let hits = (!matches!(mode, Mode::Novel)).then_some(correct);
            phases.push(json!({"teacher":teacher,"phase":phase,"rows":data.len(),"silent":silent,"hits":hits}));
        }
    }
    Ok(
        json!({"cells":spec.cells(),"seed":spec.seed,"wiring":wiring_name(spec),
        "column_decisions":decisions,"predictions":predictions,"phases":phases,
        "trace_sha256":format!("{:x}",digest.finalize())}),
    )
}

fn main() -> Result<()> {
    let args = Args::parse();
    #[cfg(all(target_os = "macos", feature = "metal"))]
    let kernels = {
        let kernels = brain_gpu::columns::Kernels::new()?;
        eprintln!("{} · CPU vs 32/64/128/256 Metal threads", kernels.name());
        kernels
    };
    #[cfg(not(all(target_os = "macos", feature = "metal")))]
    eprintln!("CPU reference only");
    for n in args.cells {
        for wiring in [Wiring::Plastic, Wiring::Fixed] {
            let spec = Spec::new(n, args.seed, wiring)?;
            #[cfg(all(target_os = "macos", feature = "metal"))]
            if args.bench {
                timing::run(spec, &kernels, args.json)?;
                continue;
            }
            if args.corrections {
                let report = corrections::verify(
                    spec,
                    #[cfg(all(target_os = "macos", feature = "metal"))]
                    &kernels,
                )?;
                if args.json {
                    println!("{report}");
                } else {
                    println!(
                        "{} cells · {} · paired corrections passed checks",
                        n,
                        wiring_name(spec)
                    );
                    for probe in report["frozen"].as_array().unwrap() {
                        println!("  after {} corrections · old {} · new {} · silent {} · untouched {} / {}",
                            probe["round"], probe["old"], probe["new"], probe["silent"],
                            probe["untouched"], report["pairs"]);
                    }
                }
                continue;
            }
            let report = verify(
                spec,
                #[cfg(all(target_os = "macos", feature = "metal"))]
                &kernels,
                true,
            )?;
            #[cfg(all(target_os = "macos", feature = "metal"))]
            if verify(spec, &kernels, false)? != report {
                return Err("Reference replay changed".into());
            }
            if args.json {
                println!("{report}");
            } else {
                println!(
                    "{} cells · {} · {} reference decisions · {} predictions · checks passed",
                    n,
                    wiring_name(spec),
                    report["column_decisions"],
                    report["predictions"]
                );
            }
        }
    }
    Ok(())
}
