// SPDX-License-Identifier: Apache-2.0
use desk::{relay::*, *};
use std::collections::HashSet;

#[test]
fn pieces_fill_the_line_without_a_tiny_tail() {
    for (total, expected) in [
        (1157, vec![1157]),
        (6162, vec![1280, 1280, 1280, 1280, 1042]),
        (8136, vec![1280, 1280, 1280, 1280, 1280, 896, 840]),
        (30000, [vec![2048; 13], vec![1792, 1584]].concat()),
        (120000, [vec![4096; 28], vec![2816, 2496]].concat()),
    ] {
        assert_eq!(pieces(Rows(total), Rows(total)).map(|r| r.0).collect::<Vec<_>>(), expected);
    }
    for total in 1..=8192 {
        for prompt in [total, 30000, 120000] {
            let cuts: Vec<_> = pieces(Rows(total), Rows(prompt)).map(|r| r.0).collect();
            assert_eq!(cuts.iter().sum::<u32>(), total);
            assert!(cuts.iter().all(|&n| (total.min(81)..=4096).contains(&n)));
        }
    }
}

#[test]
fn every_loan_drains_even_when_the_reader_leaves() {
    use Event::*;
    use State::*;
    let mut seen = HashSet::new();
    let mut todo = vec![Free];
    while let Some(state) = todo.pop() {
        if !seen.insert(state) { continue }
        let mut exits = vec![];
        for event in [Book, Take, Leave, Return, Fail] {
            let Ok(next) = state.step(event) else { continue };
            exits.push(event);
            todo.push(next);
        }
        // A cancelled pass still owns both sides until every copy has landed.
        assert_eq!(exits, match state {
            Free => vec![Book, Fail],
            Offered => vec![Take, Leave, Fail],
            Running => vec![Leave, Return, Fail],
            DrainingOffer => vec![Take, Fail],
            Draining => vec![Return, Fail],
            Failed => vec![],
        });
    }
    assert_eq!(seen.len(), 6);
    assert_eq!(Offered.step(Leave).unwrap().step(Take).unwrap().step(Return), Ok(Free));
    assert_eq!(Running.step(Leave).unwrap().step(Return), Ok(Free));
    assert_eq!(Running.step(Return), Ok(Free));
}
