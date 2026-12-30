// SPDX-License-Identifier: Apache-2.0
use inkling::{Action, Chunk, Half, Parcel, Stage, Write};
use std::fmt::Write as _;
use std::process::Command;

fn recording() -> String {
    let mut out = String::new();
    for stage in Stage::ALL {
        for launch in stage.writing() {
            write!(out, "{} ", stage.index()).unwrap();
            match launch {
                Write::Wide(l) => write!(out, "wide {l}"),
                Write::Attend(l) => write!(out, "attend {l}"),
                Write::Settle(l) => write!(out, "settle_next {l}"),
                Write::Run(run) => {
                    write!(out, "run {}", run.first()).unwrap();
                    for half in run.halves() {
                        match half {
                            Half::First(l) => write!(out, " first{l}"),
                            Half::Local(l) => write!(out, " attention{l}"),
                            Half::Experts(l) => write!(out, " experts{l}"),
                            Half::Wide(l) => write!(out, " wide{l}"),
                            Half::Out(l) => write!(out, " out{l}"),
                        }
                        .unwrap();
                    }
                    Ok(())
                }
            }
            .unwrap();
            out.push('\n');
        }
    }
    for rows in [4096, 2048, 1024, 512, 256, 64] {
        for piece in Chunk::try_from(rows).unwrap().pieces() {
            let name = piece.signal.map_or_else(|| "-".into(), |n| n.to_string());
            write!(out, "{rows} {} {} {name} ", piece.stage.index(), piece.action.queue()).unwrap();
            match piece.action {
                Action::Layers(l) => write!(out, "layers {} {}", l.start, l.end),
                Action::Receive(p) | Action::Send(p) => {
                    write!(out, "copy {} {} ", p.number, p.behind).unwrap();
                    match p.data {
                        Parcel::Ahead => write!(out, "ahead"),
                        Parcel::Partial => write!(out, "partial"),
                        Parcel::State { blocks: b, features: f } => write!(out, "{} {} {} {}", b.start, b.end, f.start, f.end),
                    }
                }
                Action::Last => write!(out, "last"),
            }
            .unwrap();
            for wait in piece.waits {
                write!(out, " {}:{}", wait.signal, wait.age.back()).unwrap();
            }
            out.push('\n');
        }
    }
    out
}

#[test]
#[ignore = "requires the V-12 checkout and its Python environment"]
fn compare_with_release() {
    let result = Command::new(std::env::var_os("INKLING_PYTHON").expect("set INKLING_PYTHON"))
        .args(["-B", concat!(env!("CARGO_MANIFEST_DIR"), "/tests/recordings.py")])
        .current_dir(std::env::var_os("INKLING_PUBLIC").expect("set INKLING_PUBLIC"))
        .env("CUDA_VISIBLE_DEVICES", "")
        .output()
        .unwrap();
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let expected = String::from_utf8(result.stdout).unwrap();
    let actual = recording();
    assert_eq!(expected.lines().count(), actual.lines().count());
    for (line, (a, b)) in actual.lines().zip(expected.lines()).enumerate() {
        assert_eq!(a, b, "V-12 graph entry {}", line + 1);
    }
    eprintln!("{} V-12 graph entries matched", expected.lines().count());
}
