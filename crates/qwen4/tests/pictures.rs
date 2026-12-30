// SPDX-License-Identifier: Apache-2.0
//! QWEN4_PICTURE_PACK is a four-card pack with pictures.hpk. QWEN4_REFERENCE
//! is the folder written by picture_reference.py and picture_positions.py.
#![cfg(feature = "registered")]

use desk::pictures::{Id, Named, Picture, is_cell};
use desk::{Ask, Chunk, Desk, Draw, More, Order, Pos, Question, Rows, Time, Word};
use model::{Family, Launch, Letter, Part as _, Step, Wishes};
use pack::Pack;
use qwen4::{Chat, Qwen4};
use std::path::PathBuf;
use text::{Choice, Conversation, Form, Message, Part, Thinking, Tokenizer};

#[test]
fn chart_on_both_sides_of_a_cut_and_then_again() {
    let dir = PathBuf::from(std::env::var_os("QWEN4_PICTURE_PACK").unwrap());
    let chart = PathBuf::from(std::env::var_os("QWEN4_REFERENCE").unwrap()).join("bars-plain.png");
    let form = Chat::new(Tokenizer::load(dir.join("tokenizer.json")).unwrap()).unwrap();
    let part = Part::Picture(std::fs::read(chart.join("input.png")).unwrap().into());
    let chat = Conversation {
        messages: vec![Message::User { parts: vec![part.clone(), Part::Text("Compare with ".into()), part] }],
        tools: vec![], choice: Choice::Free, thinking: Thinking::Off, own: json::Object::default(),
    };
    let ids = form.prompt(&chat).unwrap();
    let template = std::fs::read(chart.join("template")).unwrap();
    assert_eq!(ids.iter().flat_map(|w| w.0.to_le_bytes()).collect::<Vec<_>>(), template);
    let angles = std::fs::read(chart.join("angles")).unwrap();
    assert_eq!(ids.windows(3).filter(|w| *w == [Word(248053), Word(248056), Word(248054)]).count(), 2);
    assert_eq!(form.files(&chat).len(), 2);
    let grid = std::fs::read_to_string(chart.join("grid")).unwrap();
    let hw: Vec<usize> = grid.split_whitespace().map(|x| x.parse().unwrap()).collect();
    let (h, w) = (hw[0], hw[1]);
    let data = std::fs::read(chart.join("patches")).unwrap();
    assert_eq!(h * w * 3072, data.len());
    let width = (w * 3072).div_ceil(588);
    let mut blocks = vec![[0u8; 588]; h * width];
    blocks.as_flattened_mut()[..data.len()].copy_from_slice(&data);
    let named = Named::new(Picture::with_rows(Id(pack::sha256(&data)), h, width, h * w, &blocks).unwrap()).unwrap();
    let mut prompt = vec![];
    for id in ids {
        if id.0 == 248056 { prompt.extend(named.words()) } else { prompt.push(id) }
    }
    let packs: Vec<_> = (0..4).map(|i| Pack::open(dir.join(format!("rank{i}.hpk"))).unwrap()).collect();
    let family = Qwen4::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap().with_pictures(&dir).unwrap();
    assert!(family.sees());
    let wishes = Wishes { pass: Some(Rows(256)), longest: Some(Pos(8192)), ..Wishes::default() };
    let mut fit = family.fit(15833 << 20, &wishes).unwrap();
    let part = &mut fit.parts[0];
    part.bind(&dir).unwrap();
    let mut buf = vec![0; part.plan().letter as usize];
    assert_eq!(angles.len(), 256 * (prompt.len() + 1));
    let mut desk = Desk::new(Qwen4::policy(fit.batching), fit.settings);
    let question = Question { prompt: prompt.into(), most: Rows(1), ends: [Word(248046)].into(), draw: Draw::Greedy, more: More::with_pictures(None, vec![named]) };
    desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
    let (mut seen, mut cells) = (0, 0);
    loop {
        let order = desk.next(Time(1)).unwrap();
        let mut letter = Letter::new(&mut buf);
        let shape = part.letter(&order, &mut letter);
        let steps = part.steps(&shape);
        part.plan().audit(&steps).unwrap();
        match &order {
            Order::See { part, of, .. } => {
                assert_eq!(*part, seen);
                seen += 1;
                assert!(seen <= *of);
            }
            Order::Read { chunks, .. } => {
                let Chunk::Read(p) = &chunks[0] else { panic!("expected a read") };
                if p.from == Pos::ZERO {
                    assert_eq!(p.rows.0 as usize, p.words.iter().position(|w| is_cell(*w)).unwrap());
                }
                let table = steps.iter().find_map(|s| match s {
                    Step::Run(Launch::AttentionIndexedPart(d)) => Some(d.angles),
                    _ => None,
                }).unwrap();
                let offset = letter.parts().iter().find_map(|(spot, offset)| {
                    (spot.at..spot.end()).contains(&table.at).then(|| *offset + (table.at - spot.at) as usize)
                }).unwrap();
                // Each group of four keys uses the first row's angles, including
                // when a group crosses the edge of a picture or a chunk.
                for i in 0..p.rows.0 as usize {
                    let pos = p.from.0 as usize + i;
                    for (j, at) in [pos, pos - pos % 4].into_iter().enumerate() {
                        let start = offset + 512 * i + 256 * j;
                        let floats = |bytes: &[u8], at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
                        for k in (0..256).step_by(4) {
                            let got = floats(&buf, start + k);
                            let want = floats(&angles, at * 256 + k);
                            // The maker forms the angle in FP32. Ours rounds only after sin/cos.
                            assert!((got - want).abs() < 2e-5, "row {pos}, angle {k}, {got} instead of {want}");
                        }
                    }
                }
                for at in p.from.0..p.from.0 + p.rows.0 {
                    if is_cell(p.words[at as usize]) {
                        let row = p.shown.iter().find(|s| (s.at.0..s.at.0 + s.rows.0).contains(&at)).unwrap();
                        assert_eq!(row.place + at - row.at.0, cells % (h * w) as u32);
                        cells += 1;
                    }
                }
                if p.last.is_some() { break }
            }
            _ => panic!("unexpected order"),
        }
        assert!(desk.done(order.piece(), vec![]).is_empty());
    }
    assert!(seen > 0);
    assert_eq!(cells, 2 * (h * w) as u32);
}
