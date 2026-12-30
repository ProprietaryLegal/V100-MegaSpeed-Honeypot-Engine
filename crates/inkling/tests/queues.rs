// SPDX-License-Identifier: Apache-2.0
//! Three stages, three queues on each. A vector clock per queue establishes
//! which operations must have completed, independent of timing.
use inkling::{Action, Age, Chunk, Half, Parcel, Piece, Stage, Write};
use std::collections::BTreeMap;

type Clock = [usize; 9];

fn check(chunks: [&[Piece]; 3]) -> Result<(), &'static str> {
    let mut clock: [Clock; 9] = [[0; 9]; 9];
    let mut signals = BTreeMap::<(usize, usize), Clock>::new();
    let mut writes = BTreeMap::new();
    let mut reads = BTreeMap::new();
    let mut computed = BTreeMap::new();
    let mut used = BTreeMap::new();
    for (turn, pieces) in chunks.into_iter().enumerate() {
        for p in pieces {
            let stage = p.stage.index();
            let q = stage * 3 + p.action.queue();
            let now = &mut clock[q];
            for wait in &p.waits {
                if let Some(n) = turn.checked_sub(wait.age.back()) {
                    let done = signals.get(&(n, wait.signal)).ok_or("unsignalled event")?;
                    for (a, b) in now.iter_mut().zip(done) {
                        *a = (*a).max(*b);
                    }
                }
            }
            now[q] += 1;
            if let Some(id) = p.signal {
                assert!(signals.insert((turn, id), *now).is_none());
            }
            match &p.action {
                Action::Send(part) => {
                    if turn >= 2 && now[q + 2] < reads[&(turn - 2, stage, part.number)] {
                        return Err("overwriting the host slot");
                    }
                    if now[q - 2] < computed[&(turn, stage, part.behind)] {
                        return Err("layer still writing");
                    }
                    writes.insert((turn, stage, part.number), now[q]);
                }
                Action::Receive(part) => {
                    if now[q - 2] < writes[&(turn, stage - 1, part.number)] {
                        return Err("parcel still in flight");
                    }
                    if turn > 0 && now[q - 1] < used[&(turn - 1, stage)] {
                        return Err("overwriting the landing buffer");
                    }
                    reads.insert((turn, stage - 1, part.number), now[q]);
                }
                Action::Layers(layers) => {
                    if layers.start == p.stage.layers().start {
                        used.insert((turn, stage), now[q]);
                        if stage > 0
                            && reads
                                .iter()
                                .any(|(&(n, s, _), &done)| n == turn && s + 1 == stage && now[q + 1] < done)
                        {
                            return Err("landing incomplete");
                        }
                    }
                    if turn > 0 && stage < 2 {
                        for copy in pieces {
                            if let Action::Send(x) = &copy.action
                                && copy.stage == p.stage
                            {
                                let reuse = if x.data == Parcel::Partial {
                                    layers.end == p.stage.layers().end
                                } else {
                                    layers.start == p.stage.layers().start
                                };
                                if reuse && now[q + 2] < writes[&(turn - 1, stage, x.number)] {
                                    return Err("overwriting a parcel before sending");
                                }
                            }
                        }
                    }
                    for layer in layers.clone() {
                        computed.insert((turn, stage, layer), now[q]);
                    }
                }
                Action::Last => (),
            }
        }
    }
    Ok(())
}

#[test]
fn changing_sizes() {
    let plans = [64, 256, 512, 1024, 2048, 4096].map(|rows| Chunk::try_from(rows).unwrap().pieces());
    let mut spoiled = Chunk::try_from(64).unwrap().pieces();
    let wait = spoiled
        .iter_mut()
        .flat_map(|p| &mut p.waits)
        .find(|w| w.age == Age::TwoBack)
        .unwrap();
    // A stale completion from the sender, before the consumer was done.
    wait.signal = 48;
    assert_eq!(check([&plans[5], &plans[4], &spoiled]), Err("overwriting the host slot"));
    for a in &plans {
        for b in &plans {
            for c in &plans {
                check([a, b, c]).unwrap();
            }
        }
    }
}

#[test]
fn layer_boundaries() {
    let mut experts = Vec::new();
    let mut global = Vec::new();
    for stage in Stage::ALL {
        let mut offset = 0;
        for step in stage.writing() {
            match step {
                Write::Run(run) => {
                    assert_eq!(run.first(), offset);
                    assert!((1..=13).contains(&run.halves().len()));
                    offset += run.halves().len();
                    for half in run.halves() {
                        if let Half::Experts(i) = half {
                            experts.push(*i);
                        }
                    }
                }
                Write::Wide(i) => assert_eq!(i, 17),
                Write::Attend(i) => global.push(i),
                Write::Settle(i) => assert_eq!(i, [16, 32, 47][stage.index()]),
            }
        }
    }
    assert_eq!(experts, (0..48).collect::<Vec<_>>());
    assert_eq!(global, [5, 11, 17, 23, 29, 35, 41, 47]);
}
