// SPDX-License-Identifier: Apache-2.0
use doors::multiply::InkWide;
use inkling::Round;
use model::{Lay, Letter};
use units::{Pos, SlotNo, Word};

// Positions 38..47 of the published Transformers f49b28c integration
// example. The independent layout is V-12 engine/writing.py head_of.
#[test]
fn a_plain_round_has_exactly_as_many_live_rows_as_words() {
    let words = [
        149879, 151483, 1638, 150033, 158832, 150112, 153490, 150682, 166386,
    ]
    .map(Word);
    let spot = Lay::default().fit(InkWide::head_bytes());
    for n in 0..=8 {
        let mut bytes = [0xff; 64];
        let mut letter = Letter::new(&mut bytes);
        let round = Round::plain(SlotNo(1), Pos(38), &words[..n]).unwrap();
        round.write(spot, &mut letter);
        assert_eq!(letter.parts(), &[(spot, 0)]);
        let mut expected = [0_i32; 16];
        expected[1..4].copy_from_slice(&[1, 38, n as i32]);
        for (i, word) in words[..n].iter().enumerate() {
            expected[4 + i] = word.0 as i32;
        }
        expected[14] = -1;
        assert_eq!(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(i32::from_le_bytes)
                .collect::<Vec<_>>(),
            expected
        );
    }
    assert!(Round::plain(SlotNo(1), Pos(38), &words).is_err());
    assert!(Round::plain(SlotNo(8), Pos(38), &words[..1]).is_err());
    assert!(Round::plain(SlotNo(0), Pos(425_000), &words[..1]).is_err());
    assert!(Round::plain(SlotNo(0), Pos(38), &[Word(200_058)]).is_err());
}
