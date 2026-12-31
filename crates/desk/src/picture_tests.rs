// SPDX-License-Identifier: Apache-2.0
use crate::chat::History;
use crate::copies::{Copies, Text};
use crate::pictures::{Id, PATCH, Saved, vocabulary};
use crate::{Draw, Question, Rows, Word};

// SHA-256 of the reference photograph grid and patches from compare.py.
const PHOTO: Id = Id([
    0xc8, 0x0c, 0x32, 0x93, 0xb0, 0x63, 0x14, 0xae, 0x2d, 0x57, 0x62, 0xa7, 0xb3, 0xcd, 0xa7, 0x70,
    0x80, 0x7d, 0x0f, 0x71, 0xa1, 0x25, 0x55, 0x01, 0x1e, 0x35, 0x64, 0xae, 0x62, 0xc6, 0x17, 0x9a,
]);

#[test]
fn small_pictures_share_the_row_limit_with_text() {
    use crate::{Pos, pictures::{Named, Picture}};
    // One black 28 x 28 tile and its SHA-256 in the Muse wire format.
    let id = Id([23, 56, 85, 113, 157, 87, 71, 10, 59, 139, 61, 241, 152, 111, 128, 21,
        40, 72, 216, 170, 137, 53, 211, 132, 208, 157, 170, 86, 251, 143, 50, 150]);
    let tile = Named::new(Picture::new(id, 1, 1, &[[-1.; 1176]; 4]).unwrap()).unwrap();
    let mut prompt = vec![];
    for _ in 0..37 {
        prompt.push(Word(200080));
        prompt.extend(tile.words());
        prompt.push(Word(200081));
    }
    prompt.extend((0..4098).map(Word));
    let mut q = Question {
        prompt: prompt.into(), draw: Draw::Greedy, ends: [].into(), most: Rows(1),
        more: talk::More::with_pictures(None, vec![tile]),
    };
    let cut = |q: &Question| super::limit(q, Pos(0), Rows(4209));
    assert_eq!(cut(&q), Rows(4096));
    assert_eq!(super::limit(&q, Pos(4096), Rows(113)), Rows(113));
    q.prompt = (0..4209).map(Word).collect();
    q.more = None;
    assert_eq!(cut(&q), Rows(4209));
}

#[test]
fn portable_cell_and_bad_archive() {
    let hold = crate::pictures::Number::of(PHOTO).unwrap();
    let last = hold.word(23).unwrap();
    assert_eq!(last.0 & 0x80000fff, 0x80000017);
    assert_eq!(vocabulary(last), PATCH);
    assert_eq!(vocabulary(Word(200081)), Word(200081));
    let mut record = vec![23, 0, 0, 128];
    record.extend(PHOTO.0);
    let mut saved = vec![];
    Saved::from_word(last, std::slice::from_ref(&hold)).unwrap().append(&mut saved);
    assert_eq!(saved, record);
    let read = |bytes: &[u8]| Saved::read(&mut bytes.chunks_exact(4).map(|s| u32::from_le_bytes(s.try_into().unwrap())));
    assert_eq!(read(&record), Ok(Saved::Cell(PHOTO, 23)));
    assert_eq!(read(&record).unwrap().word(), Ok(last));
    assert!(read(&record[..32]).is_err());
    record[1] = 16;
    assert!(read(&record).is_err());
    assert!(hold.word(4096).is_err());
    assert!(Saved::Cell(PHOTO, 4096).word().is_err());
}

#[test]
fn no_picture_proposals_or_penalties() {
    let cell = Saved::Cell(PHOTO, 0).word().unwrap();
    let mut prompt: Vec<_> = (100..130).map(Word).collect();
    let answer = prompt[..12].to_vec();
    let offers = |prompt: &[Word]| {
        let text = Text(prompt, &answer);
        let mut copies = Copies::new(prompt.len(), prompt.len() + answer.len(), 32);
        copies.learn(text);
        copies.propose(text, Rows(8), true).is_some()
    };
    assert!(offers(&prompt));
    prompt[18] = cell;
    assert!(!offers(&prompt));
    let question = Question {
        prompt: [Word(200080), cell, Word(200081)].into(), draw: Draw::Greedy, ends: [].into(), most: Rows(1),
        more: talk::More::new([0., 0., 1.2], vec![], 202048, None, None).unwrap(),
    };
    let scores = History::start(&question).unwrap().scores(&question);
    assert_eq!(scores.changes.iter().map(|c| c.word).collect::<Vec<_>>(), [Word(200080), Word(200081)]);
}

#[test]
#[cfg_attr(not(picture), ignore = "needs Muse's picture reference: HONEYPOT_PICTURE, docs/testing.md")]
fn staged_picture_resumes_only_through_the_last_matching_cell() {
    use crate::*;
    use pictures::{Named, Picture};
    let path = env!("PICTURE");
    let bytes = std::fs::read(format!("{path}/images")).unwrap();
    let mut samples: Vec<_> = bytes.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)).collect();
    let photo = |id, data: &[f32]| Named::new(Picture::new(id, 16, 16, data.as_chunks::<1176>().0).unwrap()).unwrap();
    let a = photo(Id(std::fs::read(format!("{path}/ids")).unwrap().try_into().unwrap()), &samples);
    // The first cell of the photograph, hashed with the 1 by 1 grid.
    let id = Id([0x41, 0x27, 0x4a, 0x8b, 0x00, 0xbe, 0x6a, 0x56, 0x7b, 0x9f, 0x3b, 0x87, 0xa9, 0x4b, 0xa3, 0x1a,
                 0xbb, 0xe0, 0x08, 0x7f, 0xf3, 0x0a, 0xd8, 0xfd, 0xed, 0x22, 0x5b, 0x27, 0x67, 0x0e, 0xf1, 0x07]);
    let small = Named::new(Picture::new(id, 1, 1, &samples.as_chunks::<1176>().0[..4]).unwrap()).unwrap();
    let question = Question {
        prompt: small.words().chain(std::iter::repeat_n(Word(200081), 8192)).collect(),
        draw: Draw::Greedy, ends: [].into(), most: Rows(1),
        more: talk::More::with_pictures(None, vec![small.clone()]),
    };
    assert_eq!(super::limit(&question, Pos(0), Rows(8192)), Rows(4096));
    assert_eq!(super::limit(&question, Pos(1), Rows(8192)), Rows(8192));
    // Independent SHA-256 of the same grid with the first patch moved to the end.
    samples.rotate_left(1176);
    let b = photo(
        Id([
            0x5d, 0xfe, 0xcf, 0x41, 0xa3, 0xa5, 0xfe, 0xfb, 0xc0, 0x71, 0x17, 0x9a, 0xd3, 0xcf, 0x0e, 0x8a, 0xc0, 0x43, 0x25, 0xcd, 0xb2, 0x23, 0x1a,
            0x89, 0x44, 0xbd, 0x9f, 0xe2, 0xb1, 0x22, 0xcf, 0xd8,
        ]),
        &samples,
    );
    let plan = Batching {
        company: vec![],
        common: 128,
        window: Window::None,
        read: vec![Pass::new(64, 1000)],
        write: vec![Pass::new(1, 30)],
        max_wait: Time(2000),
        mixed: false,
        drafts: vec![Rows(0)],
    };
    let mut d = Desk::new(plan, Settings { slots: 1, longest: Pos(1024), company_us: 0 });
    for (pass, second) in [&a, &a, &b, &b].into_iter().enumerate() {
        let mut prompt = Vec::new();
        for p in [&a, second] {
            prompt.push(Word(200080));
            prompt.extend(p.words());
            prompt.push(Word(200081));
        }
        let q = Question {
            prompt: prompt.into(),
            draw: Draw::Greedy,
            ends: [].into(),
            most: Rows(1),
            more: talk::More::with_pictures(None, if pass < 2 { vec![a.clone()] } else { vec![a.clone(), b.clone()] }),
        };
        let known = d.look(&q).known.0;
        // Cancel after two passes of cells. Then change only the second
        // image. On an exact repeat the last word still has to be read.
        assert_eq!(known, [0, 1 + 2 * 64, 258 + 1, 516 - 1][pass]);
        let chat = d.arrive(Ask { question: q, alone: false, every_row: false }, Time(0)).unwrap();
        let mut at = known;
        let mut layers = 0;
        while let Some(o) = d.next(Time(0)) {
            match &o {
                Order::Part { work, .. } => {
                    let w = work[0].as_ref().unwrap();
                    assert_eq!(w.first, layers);
                    assert_eq!(w.chunk.pictures[0].picture.id(), if at < 258 { a.picture.id() } else { second.picture.id() });
                    layers = w.end;
                }
                Order::Read { chunks, .. } => {
                    let Chunk::Read(p) = &chunks[0] else { panic!() };
                    assert_eq!(p.from, Pos(at));
                    if pictures::is_cell(p.words[at as usize]) {
                        assert_eq!(layers, 50)
                    }
                    at += p.rows.0;
                    if at == 257 || at == 515 {
                        layers = 0;
                    }
                }
                _ => panic!(),
            }
            d.done(o.piece(), o.answers().iter().map(|_| Said { words: vec![Word(35)], logs: None, drafts: Drafts::default() }).collect());
            if pass == 0 && at >= 129 {
                assert!(d.leave(chat));
                break;
            }
        }
        assert!(d.is_idle());
        assert_eq!(at, if pass == 0 { 129 } else { 516 });
    }
}
