// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::round::panels;
use doors::{Launch, experts};
use model::Step;

fn first(rank: usize) -> Memory {
    let config = json::parse(include_bytes!("../../tests/1214.json")).unwrap();
    let sizes = Sizes::read(config.at("config").object().unwrap()).unwrap();
    let image = Image::with_planes(&sizes, Rank::new(rank, 8).unwrap()).unwrap();
    Memory::new(&image, 524288, 1, None, false)
}

#[test]
fn every_budget_fills_exactly_the_requested_number_of_places() {
    for layers in [0..20, 20..40, 0..40] {
        let count = layers.len() as u64;
        for total in 0..=384 * count {
            let slots = Staging::None.allocation(layers.clone(), total);
            assert_eq!(slots.iter().sum::<u64>(), total);
            let local = &slots[layers.clone()];
            assert_eq!(local.iter().sum::<u64>(), total);
            let floor = 16.min(total / count);
            assert!(local.iter().all(|n| (floor..=384).contains(n)));
            assert_eq!(local.iter().filter(|&&n| n > 0).count() as u64, count.min(total));
        }
    }
}

#[test]
fn only_a_grouped_first_stage_reserves_a_panel() {
    let mut last = first(4);
    last.place(33_775_157_248, true).unwrap();
    assert_eq!(last.sweep, None);
    let mut single = first(0);
    single.place(33_775_157_248, false).unwrap();
    assert_eq!(single.sweep, None);
    let mut short = first(0);
    // X's fixed bytes, the temporary panel, one slot and two tables per layer.
    let needed = 6_287_787_776 + 384 * 4_700_160 + 20 * (4_700_160 + 2 * 384 * 4);
    let err = short.place(needed - 1, true).unwrap_err();
    assert!(err.contains("short by 1 "), "{err}");
}

#[test]
fn one_transfer_for_a_group_and_one_update_after_use() {
    for pieces in 2..=8 {
        let mut m = first(0);
        let ids = Spot {
            on: On::Here,
            at: m.plan.here.next_multiple_of(256),
            bytes: pieces as u64 * 4092 * 6 * 4,
        };
        m.plan.here = ids.end();
        // A 23 GiB card has fewer than half the experts. It needs
        // less space for one complete panel than two complements.
        m.place(23 << 30, true).unwrap();
        let bank = m.sweep.unwrap();
        assert_eq!(bank.bytes, 384 * 3 * 5120 * 576 * 17 / 32);
        let [_, _, plan, order] = m.route;
        let (gate, gate_scale) = panels(m.span("15.up"), 384, 1152 * 2560);
        let (down, down_scale) = panels(m.span("15.down"), 384, 5120 * 288);
        let mut batch = Vec::new();
        for index in 0..pieces {
            let read = experts::FlashRead {
                status: m.boxes[0].part(0, 4),
                rows: 4092,
                hidden: m.hidden,
                ids: ids.part(index as u64 * 4092 * 24, 4092 * 24),
                gate,
                gate_scale,
                down,
                down_scale,
                plan,
                order,
                mid: m.q,
                output: m.temp,
            };
            m.caches[&15].sweep(read, ids, index, pieces, &mut batch);
        }
        assert!(m.plan.audit(&batch).unwrap_err().contains("`ids` is read"));
        // A pass has already handed off each piece's input and choices
        // before the first gate. The router posts gains, then six IDs.
        let size = 4092 * 24;
        let mut produced = vec![Step::Copy {
            from: m.read.wide.part(0, 4092 * 5120 * 2),
            to: m.hidden.part(0, 4092 * 5120 * 2),
        }];
        for piece in 0..pieces {
            produced.push(Step::Copy {
                from: m.boxes[0].part(256 + size, size),
                to: ids.part(piece as u64 * size, size),
            });
        }
        produced.extend_from_slice(&batch);
        m.plan.audit(&produced).unwrap();
        assert_eq!(batch.len(), pieces + 2);
        let Step::Run(Launch::ExpertsGatherCold(load)) = batch[0] else {
            panic!("group starts without a fetch")
        };
        assert_eq!(load.rows as usize, pieces * 4092);
        assert_eq!(
            (load.ids, load.panel, load.gate, load.down),
            (ids, bank, gate, down)
        );
        for (index, step) in batch[1..=pieces].iter().enumerate() {
            let Step::Run(Launch::ExpertsPlacedRead(d)) = step else {
                panic!("extra transfer")
            };
            assert_eq!(d.ids.at, ids.at + index as u64 * 4092 * 24);
            assert_eq!((d.gate.at, d.down_scale.end()), (bank.at, bank.end()));
            assert_eq!(d.places, load.places);
            for bytes in [d.gate, d.gate_scale, d.down, d.down_scale] {
                assert_eq!(bytes.on, On::Here);
            }
        }
        let Step::Run(Launch::ExpertsKeep(keep)) = batch[pieces + 1] else {
            panic!("no final promotions")
        };
        assert_eq!(keep.ids, ids);
        assert_eq!((keep.up.at, keep.down_scale.end()), (bank.at, bank.end()));
    }
}

#[test]
fn stage_only_the_missing_quarters_and_begin_the_following_layer() {
    let mut m = first(0);
    // Eight streams on X cost 1,077,015,808 bytes at 4,092 rows.
    let extra = 1_077_015_808;
    let ids = Spot { on: On::Here, at: m.plan.here, bytes: 4092 * 24 * 8 };
    m.plan.here += extra;
    m.place(33_775_157_248, true).unwrap();
    let space = m.sweep.unwrap();
    // 5,619 quarters after fixed bytes, directories and tables. Two
    // banks of 114 leave only 269 places on the smallest layer. It
    // would need 115, so take 115 in each bank and leave 5,389.
    let width = 115;
    assert_eq!(space.bytes, 2 * (640 * 4 + width * 4_700_160));
    let mut total = 0;
    let [_, _, plan, order] = m.route;
    let mut previous = None;
    for layer in 0..20 {
        let (gate, gate_scale) = panels(m.span(&format!("{layer}.up")), 384, 1152 * 2560);
        let (down, down_scale) = panels(m.span(&format!("{layer}.down")), 384, 5120 * 288);
        let mut steps = Vec::new();
        for index in 0..8 {
            let d = experts::FlashRead {
                status: m.boxes[0].part(0, 4), rows: 4092, hidden: m.hidden,
                ids: ids.part(index * 4092 * 24, 4092 * 24), gate, gate_scale,
                down, down_scale, plan, order, mid: m.q, output: m.temp,
            };
            m.caches[&layer].sweep(d, ids, index as usize, 8, &mut steps);
        }
        assert_eq!(steps.len(), 8);
        let mut routed = vec![Step::Copy {
            from: m.read.wide.part(0, 4092 * 5120 * 2),
            to: m.hidden.part(0, 4092 * 5120 * 2),
        }];
        let size = 4092 * 24;
        for index in 0..8 {
            routed.push(Step::Copy {
                from: m.boxes[0].part(256 + size, size),
                to: ids.part(index * size, size),
            });
        }
        routed.extend_from_slice(&steps);
        m.plan.audit(&routed).unwrap();
        // A partially filled group must never send the old IDs from
        // the last piece into selection or the delayed publication.
        routed.remove(8);
        assert!(m.plan.audit(&routed).unwrap_err().contains("group_ids"));
        for (index, step) in steps.iter().enumerate() {
            let Step::Run(Launch::ExpertsAheadRead(d)) = step else { panic!("missing layer-ahead read") };
            assert_eq!((d.layer, d.index, d.pieces), (layer as i32, index as i32, 8));
            assert_eq!(d.width as u64, width);
            assert_eq!(d.group_ids, ids);
            assert_eq!(d.group_rows, 32_736);
            assert_eq!(d.slots, if layer < 9 { 270 } else { 269 });
            assert_eq!((d.tables.at, d.tables.end(), d.pool.end()), (space.at, d.pool.at, space.end()));
            assert_eq!((d.source.at, d.source.end()), (gate.at, down_scale.end()));
            if index == 0 {
                total += d.slots;
                if layer > 0 {
                    assert_eq!(previous, Some((Some(d.places), Some(d.source))));
                }
                previous = Some((d.future_places, d.future));
            }
        }
    }
    assert_eq!(total, 5389);
    assert_eq!(previous, Some((None, None)));
}

#[test]
fn a_full_board_needs_no_lent_slots() {
    let mut m = first(0);
    let room = 6_287_787_776 + 20 * (384 * 4_700_160u64 + 2 * 384 * 4);
    m.place(room, true).unwrap();
    assert_eq!(m.sweep, None);
}
