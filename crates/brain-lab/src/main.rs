//! Brain Lab shares the same chat implementation with and without Metal.
mod chat;
mod circuit_eval;
mod roles;

#[cfg(all(target_os = "macos", feature = "metal"))]
#[path = "laboratory.rs"]
mod app;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub use app::*;

#[cfg(not(all(target_os = "macos", feature = "metal")))]
mod app {
    use crate::{chat, circuit_eval, roles};
    use clap::Parser;

    /// Brain Lab · online memory experiments with CPU cues
    #[derive(Parser)]
    #[command(version)]
    enum Command {
        /// Teach facts, follow relationships and ask follow-up questions
        Chat(chat::ChatArgs),
        /// Measure long-term recall, corrections, reasoning and restart behavior
        ChatEval(chat::eval::EvalArgs),
        /// Test reward-driven spike order learning in a small CPU circuit
        CircuitEval(circuit_eval::Args),
        /// Teach two word roles interactively with labeled examples on stdin
        Roles(roles::SessionArgs),
        /// Learn word roles in synthetic utterances without the chat parser
        RoleEval(roles::RoleArgs),
    }

    pub(super) fn run() -> Result<(), Box<dyn std::error::Error>> {
        match Command::parse() {
            Command::Chat(args) => chat::run(args)?,
            Command::ChatEval(args) => chat::eval::run(args)?,
            Command::CircuitEval(args) => circuit_eval::run(args)?,
            Command::Roles(args) => roles::run_session(args)?,
            Command::RoleEval(args) => roles::run(args)?,
        }
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    app::run()
}
