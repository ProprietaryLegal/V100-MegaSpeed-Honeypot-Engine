// SPDX-License-Identifier: Apache-2.0
//! check-backing PACK checks a real recut pack without loading weights.
//! Change only the saved identity in memory, leaving all files untouched.
use deepseek::DeepSeek;
use model::{Family, Part, Wishes};
use pack::{Head, Pack};
use std::{env, io, path::Path};
use units::Pos;

fn bind(folder: &Path, heads: &[Head], changed: bool) -> Result<(), String> {
    let model = DeepSeek::read(&heads.iter().collect::<Vec<_>>())?;
    let wishes = Wishes { chats: Some(1), longest: Some(Pos(524288)), ..Wishes::default() };
    let mut fit = model.fit(33_775_157_248, &wishes)?;
    assert_eq!(fit.parts.len(), heads.len());
    for (rank, part) in fit.parts.iter_mut().enumerate() {
        let result = part.bind(folder);
        if changed {
            assert_eq!(
                result.unwrap_err(),
                format!("rank {rank} resident pack head changed before binding target experts")
            );
        } else {
            result?;
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [folder] = args.as_slice() else { return Err(io::Error::other("usage: check-backing PACK")) };
    let folder = Path::new(folder);
    let count = Pack::open(folder.join("rank0.hpk"))?.head().rank.count();
    if !matches!(count, 4 | 8) {
        return Err(io::Error::other("need a four or eight card cut"));
    }
    let mut heads = (0..count)
        .map(|rank| Pack::open(folder.join(format!("rank{rank}.hpk"))).map(|file| file.head().clone()))
        .collect::<io::Result<Vec<_>>>()?;
    bind(folder, &heads, false).map_err(io::Error::other)?;
    for head in &mut heads {
        let digit = if head.fingerprint.starts_with('0') { "1" } else { "0" };
        head.fingerprint.replace_range(..1, digit);
    }
    bind(folder, &heads, true).map_err(io::Error::other)?;
    println!("{count} ranks accepted their own backing and rejected a different checkpoint");
    Ok(())
}
