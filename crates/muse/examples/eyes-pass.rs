// SPDX-License-Identifier: Apache-2.0
//! Audit a complete 4096-row text pass with an intervening tower through the Pass API.
use layers::dice::Route;
use model::{Family, Launch, Letter, Part, Step};
use muse::eyes::{Batch, Eyes, Id, Picture, Row};
use muse::{Asks, Muse, Need, Shape};
use pack::Pack;
use std::fs;
use std::path::PathBuf;
use units::Pos;

fn main() {
    let mut args = std::env::args_os().skip(1);
    let pack = Pack::open(PathBuf::from(args.next().unwrap())).unwrap();
    let folder = PathBuf::from(args.next().unwrap());
    let family = Muse::read(&[pack.head()]).unwrap();
    let need = Need { longest: Pos(8192), chats: 1, pass: 4096 };
    let share = family.share(family.pages(32 << 30, 1, need).unwrap(), need).unwrap();
    let memory = share.memory();
    let eyes = Eyes::read(pack.head(), memory.plan.weights).unwrap();
    let id = Id(fs::read(folder.join("ids")).unwrap().try_into().unwrap());
    let raw = fs::read(folder.join("images")).unwrap();
    let floats: Vec<_> = raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let pictures = [Picture::new(id, 64, 64, floats.as_chunks::<1176>().0).unwrap()];
    let room = memory.work.scores.end() - memory.work.q.at;
    let (max_work, extra) = Batch::limits();
    println!("from queries {room}, max work {max_work}, add {extra} letter bytes");
    assert!(room >= max_work);
    let mut bytes = vec![0; memory.plan.letter as usize + extra];
    for count in [4096, 1] {
        let rows: Vec<_> = (4096 - count..4096).map(|cell| Row::Cell { picture: id, cell }).collect();
        let batch = Batch::new(&pictures, &rows).unwrap();
        let shape = if count == 1 {
            share.recorded().into_iter().find(|s| matches!(s, Shape::Alone { rows: 1, asks: Asks::All, route: Route::Greedy, .. })).unwrap()
        } else {
            share.others().into_iter().find(|s| matches!(s, Shape::Pass { .. }) && s.rows() == count as i32).unwrap()
        };
        let mut letter = Letter::new(&mut bytes);
        share.blank(&shape, &mut letter);
        let eye_pass = eyes.prepare(&batch, memory, &mut letter).unwrap();
        let mut steps = share.steps(&shape);
        assert!(matches!(steps[0], Step::Run(Launch::NormFirst(_))));
        let mut given = memory.plan.kept.clone();
        given.push(memory.plan.weights);
        given.extend(memory.plan.fixed.iter().map(|p| p.0));
        given.extend(letter.parts().iter().map(|p| p.0));
        let tower = eyes.steps(eye_pass);
        assert!(
            tower
                .iter()
                .all(|step| matches!(step, Step::Run(d) if d.touches().iter().all(|(_, _, s)| s.end() <= memory.plan.here)))
        );
        let input = tower[0];
        let Step::Run(Launch::VisionPatch(patch)) = input else { unreachable!() };
        assert_eq!(patch.past.at, memory.work.q.at);
        assert!(!patch.input.meets(memory.work.hidden));
        steps.splice(1..1, tower);
        model::audit(&steps, &given).unwrap();
        println!("{} launches including all text layers, {count} rows, {} scratch bytes", steps.len(), batch.workspace());
    }
}
