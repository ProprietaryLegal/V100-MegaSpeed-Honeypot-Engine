// SPDX-License-Identifier: Apache-2.0
//! Check each split of the real Muse pack without touching a card. mesh PACK_ROOT
use doors::{Launch, On};
use layers::dice::Route;
use model::{Family, Part, Step, Wishes};
use muse::{Asks, Look, Muse, Proposal, Shape};
use pack::Pack;
use std::path::PathBuf;

fn main() -> Result<(), String> {
    let root = PathBuf::from(std::env::args_os().nth(1).expect("mesh PACK_ROOT"));
    for count in [1, 2, 4] {
        let packs = (0..count).map(|rank| Pack::open(root.join(format!("tp{count}/rank{rank}.hpk"))))
            .collect::<std::io::Result<Vec<_>>>().map_err(|e| e.to_string())?;
        let heads: Vec<_> = packs.iter().map(Pack::head).collect();
        let family = Muse::read(&heads)?;
        if count > 1 {
            assert!(Muse::read(&heads[1..]).is_err());
            let mut wrong = heads.clone();
            wrong[1] = heads[0];
            assert!(Muse::read(&wrong).is_err());
            let mut changed = heads[1].clone();
            changed.sizes.set("intermediate_size", 19968 / count);
            wrong[1] = &changed;
            assert!(Muse::read(&wrong).is_err());
        }
        let fit = family.fit(33_775_157_248, &Wishes::default())?;
        assert_eq!(fit.parts.len(), count);
        let rank0 = &fit.parts[0];
        for (rank, part) in fit.parts.iter().enumerate() {
            assert_eq!(part.recorded(), rank0.recorded());
            assert_eq!(part.others(), rank0.others());
            let shapes = part.recorded().into_iter().chain(part.others()).chain([
                Shape::Alone { rows: 8, asks: Asks::All, drafts: Proposal::None, route: Route::Full },
                Shape::Pass { chats: vec![Look { line: 0, rows: 4096, length: 4096, gone: 2048 }], asks: vec![], drafts: Proposal::None, route: Route::Greedy },
                Shape::Groups { rows: 9, groups: 2, asks: vec![2, 8], drafts: Proposal::None, route: Route::Bounded },
            ]);
            for shape in shapes {
                let steps = part.steps(&shape);
                part.plan().audit(&steps).map_err(|e| format!("card {rank}, {shape:?}: {e}"))?;
                if count > 1 && part.drawing(&shape).is_some() && shape.route() != Route::Greedy {
                    let draw = part.draw_steps(&shape);
                    assert!(draw.iter().any(|s| matches!(s, Step::Run(Launch::LinksTiles(_) | Launch::LinksScores(_)))),
                            "missing rank selection in recorded {shape:?}");
                }
                let mut joins = 0;
                let mut picks = 0;
                let mut norms = 0;
                for step in &steps {
                    let Step::Run(launch) = step else { continue };
                    match launch {
                        Launch::MultiplySplit(d) if count > 1 => {
                            assert_eq!((d.columns, d.kv_columns), (4096 / count as i32, 128));
                        }
                        Launch::LinksOwn(d) => {
                            assert_eq!((d.rank, d.cards), (rank as i32, count as i32));
                            assert_eq!(d.rows, shape.rows());
                            for (i, b) in [Some(d.box0), Some(d.box1), d.box2, d.box3].into_iter().enumerate() {
                                assert_eq!(b.is_some(), i < count);
                                if let Some(b) = b {
                                    assert_eq!(b.on, if i == rank { On::Here } else { On::Peer(i as u8) });
                                    assert_eq!(b.at + 16, part.plan().answer.end());
                                }
                            }
                            joins += 1;
                        }
                        Launch::LinksSandwich(d) => {
                            assert_eq!((d.rank, d.cards), (rank as i32, count as i32));
                            assert_eq!(d.state.at + 16, part.plan().answer.end());
                            for (i, mail) in [Some(d.mail0), Some(d.mail1), d.mail2, d.mail3].into_iter().enumerate() {
                                assert_eq!(mail.is_some(), i < count);
                                if let Some(mail) = mail {
                                    assert_eq!(mail.on, if i == rank { On::Here } else { On::Peer(i as u8) });
                                }
                            }
                            joins += 1;
                        }
                        Launch::NormSandwich(_) => norms += 1,
                        Launch::MultiplyTallSilu(d) if count > 1 => {
                            assert_eq!(d.rows, shape.rows(), "gate must see the whole pass");
                        }
                        Launch::HeadCapped(d) => {
                            let columns = 202240 / count as i32;
                            assert_eq!((d.columns, d.words), (columns, columns.min(202048 - rank as i32 * columns)));
                        }
                        Launch::LinksBest(_) | Launch::LinksTiles(_) | Launch::LinksScores(_) => picks += 1,
                        _ => (),
                    }
                }
                let exchanges = if shape.asking().is_empty() { 102 } else { 104 };
                assert_eq!((norms, joins), if count == 1 { (exchanges, 0) } else { (0, exchanges) });
                let also_logs = usize::from(matches!(shape, Shape::Scored { logs, .. } if logs > 0) && shape.route() != Route::Full);
                assert_eq!(picks, if count > 1 && !shape.asking().is_empty() { 1 + also_logs } else { 0 });
            }
        }
        println!("TP{count} real heads, shapes, card addresses, exchanges and word limits verified");
    }
    Ok(())
}
