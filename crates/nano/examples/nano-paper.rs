// SPDX-License-Identifier: Apache-2.0
//! Send real desk orders, generated launches, and letter bytes to tests/paper.py.
//! The ranks differ only in their weights, vocabulary origin and peer locations.
use desk::{Ask, Desk, Draw, Finish, Question};
use json::{Object, Value, object};
use model::{Family, Launch, Letter, Part, Step, Wishes};
use nano::{Nano, Policy};
use pack::Pack;
use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;
use units::{Pos, Rows, Time, Word};

fn describe(step: &Step) -> Value {
    let op = match step {
        Step::Run(op) => op,
        Step::Copy { to, from } => return object! {"copy"=>vec![to.at,from.at,to.bytes]},
    };
    let mut fields = Object::default();
    for (_, key, spot) in op.touches() {
        fields.set(key, vec![spot.at, spot.bytes]);
    }
    let mut constants = Object::default();
    match op {
        Launch::LinksNanoWide(d) => {
            constants.set("width", d.width);
            constants.set("streams", d.streams);
            constants.set("rows", d.rows);
        }
        Launch::LinksNanoLatent(d) => constants.set("rows", d.rows),
        Launch::MultiplyHalfRows(d) => {
            constants.set("width", d.width);
            constants.set("columns", d.columns);
        }
        Launch::StateGdp(d) => {
            constants.set("heads", d.heads);
            constants.set("groups", d.groups);
        }
        Launch::ExpertsLatent(d) => constants.set("width", d.width),
        Launch::ExpertsSquared(d) => constants.set("width", d.width),
        Launch::AttentionSparseMqa(d) => {
            constants.set("heads", d.heads);
            constants.set("pages", d.pages);
        }
        Launch::HeadShortlist(d) => {
            constants.set("columns", d.columns);
            constants.set("count", d.count);
        }
        Launch::LinksTable(d) => constants.set("entries", d.entries),
        Launch::LinksSum(d) => constants.set("width", d.width),
        Launch::DraftPrior(d) => constants.set("pitch", d.pitch),
        Launch::DraftBranch(d) => {
            constants.set("level", d.level);
            constants.set("pitch", d.pitch);
        }
        Launch::NormRms(d) => constants.set("width", d.width),
        Launch::DraftResidual(_)
        | Launch::DraftPair(_)
        | Launch::HeadWinner(_)
        | Launch::LinksTiles(_)
        | Launch::StateTriple(_)
        | Launch::StateReadThree(_)
        | Launch::StateWriteThree(_)
        | Launch::ExpertsChooseTen(_)
        | Launch::AttentionIndexKeys(_) => (),
        _ => panic!("unhandled Nano launch {}", op.name()),
    }
    object! {"op"=>op.name(),"fields"=>fields,"sizes"=>constants}
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(std::env::args_os().nth(1).ok_or("give the HPK directory")?);
    let packs = (0..4)
        .map(|r| Pack::open(dir.join(format!("rank{r}.hpk"))))
        .collect::<Result<Vec<_>, _>>()?;
    let heads = packs.iter().map(Pack::head).collect::<Vec<_>>();
    let depth = std::env::args().nth(2).ok_or("give the draft count")?.parse::<u32>()?;
    let mut fit = Nano::read(&heads)?.fit(
        32 << 30,
        &Wishes {
            longest: Some(Pos(4096)),
            pass: Some(Rows(128)),
            drafts: Some(Rows(depth)),
            ..Default::default()
        },
    )?;
    let mut desk = Desk::new(Policy(fit.batching), fit.settings);
    let mut input = io::stdin().lock();
    let mut output = io::BufWriter::new(io::stdout().lock());
    let mut line = String::new();
    input.read_line(&mut line)?;
    let prompt = line
        .split_whitespace()
        .map(|s| s.parse::<u32>().map(Word))
        .collect::<Result<Vec<_>, _>>()?;
    let ask = Ask {
        question: Question {
            more: None,
            prompt: prompt.into(),
            most: Rows(32),
            ends: Default::default(),
            draw: Draw::Greedy,
        },
        alone: true,
        every_row: false,
    };
    desk.arrive(ask, Time(0)).map_err(|e| format!("{e:?}"))?;
    let plan = fit.parts[0].plan().clone();
    let fixed = plan.fixed.iter().map(|(s, _)| vec![s.at, s.bytes]).collect::<Vec<_>>();
    let start = packs.iter().map(Pack::data_offset).collect::<Vec<_>>();
    writeln!(
        output,
        "{}",
        object! {"starts"=>start,"bytes"=>plan.weights.bytes,"arena"=>plan.here-plan.weights.bytes,
        "answer"=>vec![plan.answer.at,plan.answer.bytes],"fixed"=>fixed}
    )?;
    for (_, data) in &plan.fixed {
        output.write_all(data)?;
    }
    let mut room = vec![0u8; plan.letter as usize];
    let mut t = 0;
    let mut emitted = Vec::<u32>::new();
    loop {
        room.fill(0);
        let order = desk.next(Time(1_000_000 * (t + 1))).ok_or("no next greedy order")?;
        let mut letter = Letter::new(&mut room);
        let s = fit.parts[0].letter(&order, &mut letter);
        let parts = letter.parts().to_vec();
        let moves = letter.copies().to_vec();
        let pieces = parts
            .iter()
            .map(|(spot, at)| vec![spot.at, spot.bytes, *at as u64])
            .collect::<Vec<_>>();
        let copies = letter
            .copies()
            .iter()
            .map(|(dst, src)| vec![dst.at, src.at, dst.bytes])
            .collect::<Vec<_>>();
        let steps = fit.parts[0].steps(&s);
        plan.audit(&steps)?;
        for part in &mut fit.parts[1..] {
            let mut other = vec![0; room.len()];
            let mut msg = Letter::new(&mut other);
            assert_eq!(part.letter(&order, &mut msg), s);
            assert_eq!(msg.parts(), parts);
            assert_eq!(msg.copies(), moves);
            let launches = part.steps(&s);
            part.plan().audit(&launches)?;
            assert!(steps.iter().map(describe).eq(launches.iter().map(describe)));
            assert_eq!(room, other);
        }
        let description = steps.iter().map(describe).collect::<Vec<_>>();
        writeln!(
            output,
            "{}",
            object! {"order"=>t,"steps"=>description,"pieces"=>pieces,"copies"=>copies}
        )?;
        for (spot, at) in parts {
            output.write_all(&room[at..at + spot.bytes as usize])?;
        }
        output.flush()?;
        let mut answer = vec![0; plan.answer.bytes as usize];
        input.read_exact(&mut answer)?;
        let (words, status) = answer.split_at(answer.len() - 16);
        assert_eq!(&status[..4], &[0; 4], "paper link fault");
        let said = fit.parts[0].said(&order, words)?;
        assert_eq!(said.len(), 1);
        let words = said[0].words.iter().map(|x| x.0).collect::<Vec<_>>();
        let proposals = said[0].drafts.words.iter().map(|x| x.0).collect::<Vec<_>>();
        let batch = desk.done(order.piece(), said);
        let [got] = &batch[..] else {
            return Err("expected a packet for exactly one live chat".into());
        };
        let take = words.len().min(32 - emitted.len());
        assert_eq!(got.words.len(), take);
        assert!(got.words.iter().map(|w| w.0).eq(words[..take].iter().copied()));
        emitted.extend(got.words.iter().map(|w| w.0));
        let done = match got.finish {
            None => Vec::new(),
            Some(Finish::Length) => emitted.clone(),
            Some(Finish::EndWord(_)) => return Err("the test supplied no stop words".into()),
        };
        writeln!(output, "{}", object! {"words"=>words,"proposals"=>proposals,"finished"=>done})?;
        output.flush()?;
        if got.finish.is_some() {
            assert_eq!(emitted.len(), 32);
            break;
        }
        t += 1;
    }
    Ok(())
}
