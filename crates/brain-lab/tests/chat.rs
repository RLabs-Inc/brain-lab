//! Exercise the shipped CLI across real process boundaries.
use std::{
    path::Path,
    process::{Command, Output},
};

fn command(path: &Path, text: &str, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_brain-lab"))
        .arg("chat")
        .arg("--memory")
        .arg(path)
        .arg("--text")
        .arg(text)
        .args(args)
        .output()
        .unwrap()
}

fn chat(path: &Path, text: &str, args: &[&str]) -> String {
    let run = command(path, text, args);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    String::from_utf8(run.stdout).unwrap()
}

#[test]
fn corrections_survive_restart_but_focus_does_not() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("case.brain");
    assert_eq!(chat(&path, "Mira has a red key. Sol has a blue key. Which key does Mira have? What about Sol? No, it is green. Which key does she have?", &["--seed","473"]), "red\nblue\ngreen\n");
    let before = std::fs::read(&path).unwrap();
    let reply = chat(
        &path,
        "What about Mira? Which key does Mira have? What about Sol? What about Ian?",
        &[],
    );
    assert!(reply.starts_with("What would you like to know"), "{reply}");
    assert!(reply.ends_with("red\ngreen\nI don't know.\n"));
    for flag in [&["--seed", "42"][..], &["--spiking"]] {
        assert!(!command(&path, "Mira has a black key.", flag)
            .status
            .success());
    }
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

#[test]
fn missing_links_cycles_and_failed_parses_do_not_invent_answers() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("case.brain");
    let reply = chat(&path,"Dante likes dinosaurs. Dinosaurs are animals. Does Dante like animals? Ada owns a Fender. A Fender is a guitar. What kind of instrument does Ada own? A guitar is an instrument. What kind of instrument does Ada own? A guitar is a Fender. Is a Fender a piano? Why?", &[]);
    assert!(
        reply.starts_with("yes\nI don't know.\nguitar\nI don't know.\n"),
        "{reply}"
    );
    assert!(reply.contains("chain repeats"));
    let clarification = chat(
        &path,
        "Dante likes jazz? No, it is rock. What does Dante like?",
        &[],
    );
    assert!(clarification.contains("rephrase"));
    assert!(clarification.contains("Which fact"));
    assert!(clarification.ends_with("dinosaurs\n"));
}

#[test]
fn demo_recomputes_the_path_and_preserves_unrelated_facts() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("case.brain");
    let text = include_str!("../../../examples/relationships.txt");
    let reply = chat(&path, text, &[]);
    assert_eq!(reply, "jazz\nada's son is dante → dante's friend is sol → sol likes jazz.\nsamba\nada's son is dante → dante's friend is mira → mira likes samba.\njazz\nsamba\nI don't know.\n");
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[test]
fn metal_restarts_with_the_same_cues() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("case.brain");
    assert_eq!(
        chat(
            &path,
            "Dante is Ada's son. Dante likes jazz. What does Ada's son like?",
            &["--spiking"]
        ),
        "jazz\n"
    );
    assert_eq!(
        chat(
            &path,
            "What does Ada's son like? Dante likes samba. What does Ada's son like?",
            &[]
        ),
        "jazz\nsamba\n"
    );
}
