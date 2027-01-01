// SPDX-License-Identifier: Apache-2.0
//! Goes through the steps of a round as the card would, and says what is wrong with them. For the tests of every family.

use crate::Step;
use doors::{Spot, Use};

/// Refuses numbers a door does not take, a place read that nobody wrote, and places of one launch that lie on each other while one of them is written.
/// `given`: what holds something before the round begins, to the byte.
pub fn audit(steps: &[Step], given: &[Spot]) -> Result<(), String> {
    audit_of(steps, given, &[])
}

/// The same with arrays that a launch names whole though it comes only to these parts of them, by numbers that it reads.
pub fn audit_of(steps: &[Step], given: &[Spot], wholes: &[(Spot, Vec<Spot>)]) -> Result<(), String> {
    walk(steps, given, wholes).map(|_| ())
}

/// As `audit`, and refuses work on a place that holds something for the next round: what held something when the round began holds something when it is over, because
/// the next one goes out from there. Not for a family whose stages hand on rows in places where a later stage works once they are read (DeepSeek's long prompts).
pub fn audit_kept(steps: &[Step], given: &[Spot]) -> Result<(), String> {
    let known = walk(steps, given, &[])?;
    for spot in given {
        if let Some(gap) = known.gap(*spot) {
            return Err(format!("behind the last step: {spot:?} held something when the round began, and from its byte {gap} on a launch had its work there"));
        }
    }
    Ok(())
}

/// What holds something behind the last step.
fn walk(steps: &[Step], given: &[Spot], wholes: &[(Spot, Vec<Spot>)]) -> Result<Known, String> {
    let mut known = Known(vec![]);
    given.iter().for_each(|spot| known.add(*spot));
    for (number, step) in steps.iter().enumerate() {
        let (name, touches) = match step {
            Step::Run(launch) => {
                launch.check().map_err(|why| format!("step {number}, {}: {why}", launch.name()))?;
                (launch.name(), launch.touches())
            }
            Step::Copy { to, from } if to.bytes == from.bytes => ("copy", vec![(Use::In, "from", *from), (Use::Out, "to", *to)]),
            Step::Copy { to, from } => return Err(format!("step {number}: a copy of {} bytes into {}", from.bytes, to.bytes)),
        };
        let parts = |(how, field, spot): (Use, &'static str, Spot)| match wholes.iter().find(|(whole, _)| *whole == spot) {
            Some((_, parts)) => parts.iter().map(|part| (how, field, *part)).collect(),
            None => vec![(how, field, spot)],
        };
        let touches: Vec<_> = touches.into_iter().flat_map(parts).collect();
        let wrong = |what: String| Err(format!("step {number}, {name}: {what}"));
        for (k, (how, field, spot)) in touches.iter().enumerate() {
            if let Some((_, other, _)) = touches[..k].iter().find(|(other, _, there)| (*how != Use::In || *other != Use::In) && spot.meets(*there)) {
                return wrong(format!("`{field}` and `{other}` lie on each other"));
            }
            if matches!(how, Use::In | Use::InOut) && let Some(gap) = known.gap(*spot) {
                return wrong(format!("`{field}` is read from byte {gap} on, and nobody wrote it"));
            }
        }
        for (how, _, spot) in touches {
            match how {
                Use::In | Use::InOut => (),
                Use::Out => known.add(spot),
                Use::Work => known.forget(spot),
            }
        }
    }
    Ok(known)
}

/// What holds something now: places that neither meet nor touch, in order.
struct Known(Vec<Spot>);

impl Known {
    fn add(&mut self, new: Spot) {
        if new.bytes == 0 {
            return;
        }
        let mut whole = new;
        self.0.retain(|old| {
            let joins = old.on == whole.on && old.at <= whole.end() && whole.at <= old.end();
            if joins {
                let (at, end) = (old.at.min(whole.at), old.end().max(whole.end()));
                whole = Spot { at, bytes: end - at, ..whole };
            }
            !joins
        });
        self.0.push(whole);
        self.0.sort();
    }

    fn forget(&mut self, gone: Spot) {
        let mut left = vec![];
        for old in &self.0 {
            if !old.meets(gone) {
                left.push(*old);
                continue;
            }
            let before = Spot { bytes: gone.at.saturating_sub(old.at), ..*old };
            let behind = Spot { at: gone.end(), bytes: old.end().saturating_sub(gone.end()), ..*old };
            left.extend([before, behind].into_iter().filter(|piece| piece.bytes > 0));
        }
        self.0 = left;
    }

    /// The first byte of `spot`, counted from its start, that holds nothing.
    fn gap(&self, spot: Spot) -> Option<u64> {
        if spot.bytes == 0 {
            return None;
        }
        let around = self.0.iter().find(|known| known.on == spot.on && known.at <= spot.at && spot.at < known.end());
        match around {
            None => Some(0),
            Some(known) if spot.end() <= known.end() => None,
            Some(known) => Some(known.end() - spot.at),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use doors::{On, norm};

    fn spot(at: u64, bytes: u64) -> Spot {
        Spot { on: On::Here, at, bytes }
    }
    /// 2 rows of 128 half numbers are 512 bytes, the weight 256.
    fn rms(input: u64, output: u64) -> norm::Rms {
        norm::Rms { rows: 2, width: 128, eps: 1e-5, gemma: false, input: spot(input, 512), weight: spot(0, 256), output: spot(output, 512) }
    }

    #[test]
    fn a_round_in_order_passes_and_every_fault_is_named() {
        let given = [spot(0, 256), spot(1024, 512)];
        assert_eq!(audit(&[rms(1024, 2048).into(), rms(2048, 4096).into()], &given), Ok(()));
        let refused = |steps: &[Step]| audit(steps, &given).unwrap_err();
        assert_eq!(refused(&[rms(2048, 4096).into()]), "step 0, norm_rms: `input` is read from byte 0 on, and nobody wrote it");
        assert_eq!(refused(&[rms(1280, 4096).into()]), "step 0, norm_rms: `input` is read from byte 256 on, and nobody wrote it");
        assert_eq!(refused(&[rms(1024, 1280).into()]), "step 0, norm_rms: `output` and `input` lie on each other");
        assert_eq!(refused(&[norm::Rms { rows: 0, ..rms(1024, 2048) }.into()]), "step 0, norm_rms: `rows` is 0, 1..=4096 is wanted");
        assert_eq!(refused(&[Step::Copy { to: spot(0, 8), from: spot(1024, 16) }]), "step 0: a copy of 16 bytes into 8");
    }

    #[test]
    fn work_where_something_is_kept_for_the_next_round_is_named() {
        // Two rows of 64 half numbers, their dice, 2,016 numbers of eight bytes to work with, and the two words that come out.
        let pick = |board: u64| doors::draw::Pick { rows: 2, columns: 64, words: 64, parts: 1, scores: spot(0, 256), dice: spot(256, 64), board: spot(board, 16_128), drawn: spot(1024, 8) };
        let given = [spot(0, 256), spot(256, 64), spot(65_536, 512)];
        assert_eq!(audit_kept(&[pick(2048).into()], &given), Ok(()));
        let why = audit_kept(&[pick(65_536 + 256).into()], &given).unwrap_err();
        assert!(why.starts_with("behind the last step: ") && why.contains("from its byte 256 on a launch had its work there"), "{why}");
        assert_eq!(audit_kept(&[pick(65_536 + 512).into()], &given), Ok(()), "behind it is beside it");
    }

    #[test]
    fn work_space_holds_nothing_afterwards() {
        let mut known = Known(vec![]);
        known.add(spot(0, 100));
        known.add(spot(100, 100));
        known.add(spot(300, 50));
        assert_eq!(known.0, [spot(0, 200), spot(300, 50)]);
        assert_eq!((known.gap(spot(50, 150)), known.gap(spot(50, 200)), known.gap(spot(200, 1))), (None, Some(150), Some(0)));
        known.forget(spot(150, 160));
        assert_eq!(known.0, [spot(0, 150), spot(310, 40)]);
        known.forget(spot(20, 10));
        assert_eq!(known.0, [spot(0, 20), spot(30, 120), spot(310, 40)]);
    }
}
