// SPDX-License-Identifier: Apache-2.0
//! The two halves of the doors fit each other and their doors.def.

use doors::{On, Spot, Use, norm};
use std::path::Path;
use std::process::Command;

fn root() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
}

#[test]
fn the_made_files_are_what_the_defs_say() {
    let made = Command::new(env!("CARGO_BIN_EXE_doors-make")).arg(root()).arg("--check").output().unwrap();
    assert!(made.status.success(), "{}", String::from_utf8_lossy(&made.stderr));
}

#[test]
fn an_unknown_option_cannot_regenerate_files() {
    let root = std::env::temp_dir().join(format!("doors-option-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let made = root.join("crates/doors/src/made");
    std::fs::create_dir_all(&made).unwrap();
    std::fs::create_dir(root.join("kernels")).unwrap();
    let typo = Command::new(env!("CARGO_BIN_EXE_doors-make")).arg(&root).arg("--chek").output().unwrap();
    let wrote = made.join("mod.rs").exists();
    std::fs::remove_dir_all(&root).unwrap();
    assert!(!typo.status.success() && !wrote, "an unknown flag regenerated files");
}

#[test]
fn checking_never_skips_an_unreadable_definition() {
    let root = std::env::temp_dir().join(format!("doors-check-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let kind = root.join("kernels/norm");
    std::fs::create_dir_all(&kind).unwrap();
    let path = kind.join("doors.def");
    std::os::unix::fs::symlink("doors.def", &path).unwrap();
    let check = Command::new(env!("CARGO_BIN_EXE_doors-make")).arg(&root).arg("--check").output().unwrap();
    std::fs::remove_dir_all(&root).unwrap();
    let why = String::from_utf8(check.stderr).unwrap();
    assert!(!check.status.success() && why.contains(path.to_str().unwrap()), "unreadable definition skipped: {why}");
}

/// The headers hold the layout as assertions; a real compiler of each language works them out.
#[test]
fn compilers_lay_the_fields_as_worked_out() {
    let headers = std::fs::read_dir(root().join("kernels/include")).unwrap().map(|entry| entry.unwrap().path());
    let headers: Vec<_> = headers.filter(|path| path.to_str().is_some_and(|name| name.ends_with("_doors.h"))).collect();
    assert!(!headers.is_empty());
    for header in headers {
        for language in [["-xc", "-std=c11"], ["-xc++", "-std=c++17"]] {
            let done = Command::new("cc").args(language).args(["-fsyntax-only", "-Wall", "-Werror", "-Wno-pragma-once-outside-header"]).arg(&header).output().unwrap();
            assert!(done.status.success(), "{} {language:?}: {}", header.display(), String::from_utf8_lossy(&done.stderr));
        }
    }
}

fn spot(at: u64, bytes: u64) -> Spot {
    Spot { on: On::Here, at, bytes }
}

fn good() -> norm::Rms {
    // 3 rows of 6,656 half numbers are 39,936 bytes
    norm::Rms { rows: 3, width: 6656, eps: 1e-5, gemma: true, input: spot(0, 39_936), weight: spot(39_936, 13_312), output: spot(65_536, 39_936) }
}

#[test]
fn a_door_takes_what_fits_and_nothing_else() {
    assert_eq!(norm::Rms::input_bytes(3, 6656), Some(39_936));
    assert_eq!(good().check(), Ok(()));
    let refused = |door: norm::Rms| door.check().unwrap_err();
    assert_eq!(refused(norm::Rms { rows: 0, ..good() }), "`rows` is 0, 1..=4096 is wanted");
    assert_eq!(refused(norm::Rms { rows: 4, ..good() }), "`input` has 39936 bytes, 53248 are needed");
    assert_eq!(refused(norm::Rms { output: spot(65_544, 39_936), ..good() }), "`output` lies at 0x10008, a multiple of 16 is wanted");
    assert_eq!(refused(norm::Rms { width: -1, ..good() }), "`width` is -1, 128..=32768 is wanted");
}

#[test]
fn a_door_says_what_it_touches() {
    // room for more than the numbers ask for: only what is really used counts
    let wide = norm::Rms { input: spot(0, 1 << 20), output: spot(1 << 20, 1 << 20), ..good() };
    let weight = (Use::In, "weight", spot(39_936, 13_312));
    assert_eq!(wide.touches(), [(Use::In, "input", spot(0, 39_936)), weight, (Use::Out, "output", spot(1 << 20, 39_936))]);
}
