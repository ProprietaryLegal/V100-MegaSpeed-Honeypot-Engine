// SPDX-License-Identifier: Apache-2.0
//! compare_tower PACK PICTURE [--spoil]. Exercise a real picture and follow
//! every read in the staged tower back to the corresponding resident weight.
use doors::{On, Spot};
use model::{Family, Letter, Part, Step, Wishes};
use muse::eyes::{Batch, Id, Picture, Row};
use muse::{Muse, Tower};
use pack::Pack;
use std::path::Path;

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let spoil = args.len() == 3 && args[2] == "--spoil";
    if args.len() != 2 && !spoil {
        return Err("compare_tower PACK PICTURE [--spoil]".into());
    }
    let read = |file| std::fs::read(Path::new(&args[1]).join(file)).map_err(|e| e.to_string());
    let pixels = read("images")?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect::<Vec<_>>();
    let id = Id(read("ids")?.try_into().map_err(|_| "expected one image")?);
    let image = Picture::new(id, 16, 16, pixels.as_chunks::<1176>().0).map_err(|e| e.to_string())?;
    let rows: Vec<_> = (0..64).map(|cell| Row::Cell { picture: id, cell }).collect();
    let batch = Batch::new(std::slice::from_ref(&image), &rows)?;
    let rank = |r| Pack::open(Path::new(&args[0]).join(format!("rank{r}.hpk"))).map_err(|e| e.to_string());
    let count = rank(0)?.head().rank.count();
    let packs = (0..count).map(rank).collect::<Result<Vec<_>, _>>()?;
    let heads = packs.iter().map(Pack::head).collect::<Vec<_>>();
    let steps = |tower| {
        let mut model = Muse::read(&heads)?;
        model.tower(tower)?;
        let fit = model.fit(33_552_334_848, &Wishes { windows: Some(16), ..Wishes::default() })?;
        let part = &fit.parts[0];
        let memory = part.memory();
        let eyes = memory.eyes.as_ref().ok_or("pictures required")?;
        let mut buf = vec![0; part.plan().letter as usize];
        let mut letter = Letter::new(&mut buf);
        let pass = eyes.prepare(&batch, memory, &mut letter)?;
        let steps = eyes.steps(pass);
        let mut places = vec![part.plan().weights, memory.work.past, memory.work.hidden];
        places.extend(part.replicated_tail());
        places.extend(letter.parts().iter().map(|p| p.0));
        model::audit(&steps, &places)?;
        Ok::<_, String>((steps, part.plan().weights.end()))
    };
    let (base, end) = steps(Tower::Card)?;
    let (staged, first) = steps(Tower::Host)?;
    let mut original = base.iter();
    let mut loaded: Option<(Spot, Spot)> = None;
    let (mut copies, mut compared, mut largest) = (0, 0, 0);
    for step in staged {
        match step {
            Step::Copy { to, mut from } => {
                assert_eq!((to.on, from.on), (On::Here, On::Host));
                if spoil && copies == 1 { from.at += 256; }
                largest = largest.max(to.bytes);
                loaded = Some((to, from));
                copies += 1;
            }
            Step::Run(now) => {
                let Some(Step::Run(before)) = original.next() else { return Err("extra launch".into()) };
                assert_eq!(now.name(), before.name());
                let actual = now.touches();
                let previous = before.touches();
                assert_eq!(actual.len(), previous.len());
                for ((_, key, got), (_, was, want)) in actual.iter().zip(previous) {
                    assert_eq!(*key, was);
                    if want.on == On::Here && want.at >= first && want.end() <= end {
                        let (dst, src) = loaded.ok_or("weight used before copy")?;
                        assert!(got.at >= dst.at && got.end() <= dst.end());
                        assert_eq!((first + src.at + got.at - dst.at, got.bytes), (want.at, want.bytes));
                        compared += 1;
                    }
                }
            }
        }
    }
    assert!(original.next().is_none() && copies >= 53 && compared > 500);
    println!("{count} ranks, {copies} copies, {largest} bytes of scratch, {compared} weight reads matched");
    Ok(())
}
