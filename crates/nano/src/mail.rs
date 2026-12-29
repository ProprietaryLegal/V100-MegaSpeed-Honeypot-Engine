// SPDX-License-Identifier: Apache-2.0
//! Lower the logical rows to one exchange per projection. Check the connections
//! here so a change in a block cannot silently drop a read or reorder a write.
use crate::Share;
use doors::{Launch::*, Spot, links};
use model::{Step, Step::Run};

impl Share {
    pub(crate) fn fuse(&self, mut steps: &[Step]) -> Vec<Step> {
        let mut out = Vec::with_capacity(steps.len());
        let rank = self.rank.index() as i32;
        let cards = self.rank.count() as i32;
        let most = self.rows as i32;
        let state = self.mailbox.part(0, 256);
        while !steps.is_empty() {
            match steps {
                [Run(LinksSum(sum)), Run(NormRms(n)), Run(MultiplyHalfRows(up)), rest @ ..] => {
                    assert_eq!((sum.width, n.width, up.width, up.columns), (768, 768, 768, 3072));
                    assert_eq!((sum.hidden, n.output), (n.input, up.input));
                    assert_eq!((sum.rows, n.rows), (up.rows, up.rows));
                    assert!(!n.gemma && n.eps == 1e-5);
                    let mail = |i| Spot {
                        on: self.peer(i).on,
                        ..self.latent_mail
                    };
                    out.push(
                        links::NanoLatent {
                            rank,
                            cards,
                            most,
                            state,
                            columns: 768,
                            rows: sum.rows,
                            mail0: mail(0),
                            mail1: mail(1),
                            mail2: (cards == 4).then(|| mail(2)),
                            mail3: (cards == 4).then(|| mail(3)),
                            input: sum.hidden,
                            mid: n.output,
                            norm: n.weight,
                            matrix: up.matrix,
                            output: up.output,
                        }
                        .into(),
                    );
                    steps = rest;
                }
                [Run(MultiplyHalfRows(p)), Run(LinksSum(sum)), Run(write), rest @ ..] => {
                    assert_eq!((p.output, p.rows, p.columns), (sum.hidden, sum.rows, 3072));
                    assert_eq!(sum.width, 3072);
                    let mail = |i| Spot {
                        on: self.peer(i).on,
                        ..self.wide_mail
                    };
                    let (wide, routed, gains, retention, streams) = match write {
                        StateWriteThree(w) => {
                            assert_eq!((w.rows, w.update), (p.rows, p.output));
                            (w.wide, w.routed, Some(w.write), Some(w.retention), 3)
                        }
                        DraftResidual(w) => {
                            assert_eq!((w.rows, w.update), (p.rows, p.output));
                            (w.x, w.routed, None, None, 1)
                        }
                        _ => panic!("missing Nano residual after rank sum"),
                    };
                    let (read, norm, output, rest) = match rest {
                        [Run(StateReadThree(n)), remaining @ ..] if streams == 3 && n.wide == wide && n.rows == p.rows => {
                            (Some(n.read), Some(n.norm), Some(n.output), remaining)
                        }
                        [Run(NormRms(n)), remaining @ ..] if streams == 1 && n.input == wide && n.rows == p.rows => {
                            assert!(!n.gemma && n.eps == 1e-5);
                            (None, Some(n.weight), Some(n.output), remaining)
                        }
                        _ => (None, None, None, rest),
                    };
                    out.push(
                        links::NanoWide {
                            rank,
                            cards,
                            most,
                            state,
                            columns: 3072,
                            rows: p.rows,
                            mail0: mail(0),
                            mail1: mail(1),
                            mail2: (cards == 4).then(|| mail(2)),
                            mail3: (cards == 4).then(|| mail(3)),
                            input: p.input,
                            matrix: p.matrix,
                            width: p.width,
                            streams,
                            wide,
                            routed,
                            write: gains,
                            retention,
                            read,
                            norm,
                            output,
                        }
                        .into(),
                    );
                    steps = rest;
                }
                [Run(LinksSum(_)), ..] => panic!("unpaired Nano rank sum"),
                [step, rest @ ..] => {
                    out.push(*step);
                    steps = rest;
                }
                [] => unreachable!(),
            }
        }
        out
    }
}
