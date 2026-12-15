//! Practice uses exclusively the old vocabulary plus one common inserted event.
//! Newly introduced names and their labels occur in just one teaching line.
use super::super::ask;
use super::{arrange, exchange, lesson, train, Forms, Kind, Model, Probes, Replies, Score, Scores};
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Block {
    Repeat,
    Insert,
    Scramble,
}

#[derive(Default, Serialize)]
struct Tests {
    names: Probes,
    pair: Probes,
    inserted_names: Probes,
    inserted_pair: Probes,
    #[serde(skip)]
    hit: Vec<bool>,
}

fn test(f: &Forms, cue: usize, copies: &[Model; 4]) -> Tests {
    let s = &f.study;
    let w = &s.world;
    let name = |i: usize, swap: bool| (s.new[i].0, s.new[i ^ usize::from(swap)].1);
    let mut t = Tests::default();
    for next in 0..4 {
        let template = s.template(next);
        for id in 0..2 {
            for mode in 0..3 {
                let pair = mode == 2;
                if pair && next == cue && id == 0 {
                    continue;
                }
                let [a, b] = [false, true].map(|swap| {
                    if pair {
                        exchange(template, name(id, swap), name(1 - id, swap))
                    } else {
                        arrange(template, name(id, swap), w.names[1], mode == 1)
                    }
                });
                let mut x = f.prompt(&a);
                let (plain, inserted) = if pair {
                    (&mut t.pair, &mut t.inserted_pair)
                } else {
                    (&mut t.names, &mut t.inserted_names)
                };
                let previous = plain.joint;
                plain.check_prompt(copies, w, &x, &a, &b);
                t.hit.push(plain.joint > previous);
                x.insert(x.len() - 1, w.unknown);
                inserted.check_prompt(copies, w, &x, &a, &b);
            }
        }
    }
    t
}

#[derive(Serialize)]
struct Practice {
    block: Block,
    online: Score,
    online_replies: Replies,
    lost: usize,
    after: Tests,
}

#[derive(Serialize)]
struct Run {
    method: Kind,
    background: Score,
    background_replies: Replies,
    cells: usize,
    before: Tests,
    practice: Vec<Practice>,
}

fn trial(f: &Forms, cue: usize, method: Kind) -> Run {
    let s = &f.study;
    let w = &s.world;
    let mut stats = Scores::default();
    let base: [_; 2] = std::array::from_fn(|i| train(w, method, i, &mut stats, |l| f.prompt(l)));
    let initial = std::array::from_fn(|i| {
        let mut n = base[i / 2].clone();
        let line = exchange(s.template(cue), s.new[i % 2], s.new[1 - i % 2]);
        // Exchange the two labels only. Both copies see the same prompt.
        let prompt = exchange(s.template(cue), s.new[0], s.new[1]);
        lesson(
            &mut n,
            &f.prompt(&prompt),
            &line.replies[i / 2],
            w.stop,
            None,
        );
        n
    });
    let before = test(f, cue, &initial);
    let cells = match &initial[0] {
        Model::Circuit(n, _) => n.recruited(),
        _ => unreachable!(),
    };
    let mut practice = Vec::new();
    for block in [Block::Repeat, Block::Insert, Block::Scramble] {
        let mut copies = initial.clone();
        let mut online = Score::default();
        let mut online_replies = Replies::default();
        for (i, n) in copies.iter_mut().enumerate() {
            for (j, line) in w.lessons.iter().enumerate() {
                let mut x = f.prompt(line);
                if block != Block::Repeat {
                    x.insert(x.len() - 1, w.unknown);
                }
                let target = if block == Block::Scramble {
                    w.scrambled[j]
                } else {
                    j
                };
                let y = &w.lessons[target].replies[i / 2];
                online_replies.score(ask(n, &x, w), Some(y));
                lesson(n, &x, y, w.stop, Some(&mut online));
            }
        }
        let after = test(f, cue, &copies);
        let lost = before
            .hit
            .iter()
            .zip(&after.hit)
            .filter(|(old, new)| **old && !**new)
            .count();
        practice.push(Practice {
            block,
            online,
            online_replies,
            lost,
            after,
        });
    }
    Run {
        method,
        background: stats.online,
        background_replies: stats.online_replies,
        cells,
        before,
        practice,
    }
}

pub fn run(
    seed: u64,
    seeds: u32,
    json: bool,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    seed.checked_add(u64::from(seeds - 1))
        .ok_or("seed range overflow")?;
    for i in 0..seeds {
        let seed = seed + u64::from(i);
        let f = Forms::new(seed);
        let cue = (seed % 4) as usize;
        let runs = [Kind::Selected, Kind::Paired, Kind::PairedShifted].map(|m| trial(&f, cue, m));
        if json {
            println!(
                "{}",
                serde_json::json!({"seed":seed,"cue":cue,"layout":f.layout,"runs":runs})
            );
        } else {
            println!("Seed {seed} · paired answers including stop under both teachers");
            println!("method          practice      old form/16   inserted/16   inserted pair/7   lost/23");
            for r in runs {
                for p in r.practice {
                    println!(
                        "{:<15} {:<13} {:>10} {:>13} {:>17} {:>9}",
                        format!("{:?}", r.method),
                        format!("{:?}", p.block),
                        p.after.names.joint,
                        p.after.inserted_names.joint,
                        p.after.inserted_pair.joint,
                        p.lost
                    );
                }
            }
        }
    }
    Ok(())
}
