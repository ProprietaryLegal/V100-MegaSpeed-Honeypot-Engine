// SPDX-License-Identifier: Apache-2.0
//! `doors-make <root of the repository> [--check]`: from every kernels/<kind>/doors.def the C header kernels/include/<kind>_doors.h and the Rust half
//! crates/doors/src/made/<kind>.rs, with the list of all kinds in made/mod.rs. `--check` writes nothing and fails if a file is not what it would write.

mod read;
mod write;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn main() -> ExitCode {
    let arguments: Vec<_> = std::env::args_os().skip(1).collect();
    let (root, only_check) = match arguments.as_slice() {
        [root] => (root, false),
        [root, flag] if flag == "--check" => (root, true),
        _ => {
            eprintln!("usage: doors-make <root of the repository> [--check]");
            return ExitCode::FAILURE;
        }
    };
    match made(Path::new(root)) {
        Err(what) => {
            eprintln!("{what}");
            ExitCode::FAILURE
        }
        Ok(files) => {
            let mut other = false;
            for (path, text) in files {
                if std::fs::read_to_string(&path).is_ok_and(|there| there == text) {
                    continue;
                }
                other = true;
                if only_check {
                    eprintln!("{} is not what its doors.def says: run doors-make", path.display());
                } else {
                    std::fs::write(&path, text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                    println!("{}", path.display());
                }
            }
            if only_check && other { ExitCode::FAILURE } else { ExitCode::SUCCESS }
        }
    }
}

fn made(root: &Path) -> Result<Vec<(PathBuf, String)>, String> {
    let folder = root.join("kernels");
    let list = std::fs::read_dir(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    let mut defs = vec![];
    for entry in list {
        let kind = entry.map_err(|e| format!("{}: {e}", folder.display()))?.path();
        if !kind.metadata().map_err(|e| format!("{}: {e}", kind.display()))?.is_dir() {
            continue;
        }
        let path = kind.join("doors.def");
        match path.symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(format!("{}: {e}", path.display())),
            Ok(_) if path.metadata().map_err(|e| format!("{}: {e}", path.display()))?.is_file() => defs.push(path),
            Ok(_) => return Err(format!("{}: expected a regular file", path.display())),
        }
    }
    defs.sort();
    let mut kinds = vec![];
    for path in &defs {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let kind = read::read(&text).map_err(|e| format!("{}, {e}", path.display()))?;
        if path.parent().and_then(Path::file_name).is_none_or(|folder| *folder != *kind.name) {
            return Err(format!("{}: the kind `{}` does not stand in the folder of its name", path.display(), kind.name));
        }
        kinds.push(kind);
    }
    let rust = root.join("crates/doors/src/made");
    let mut files = vec![(rust.join("mod.rs"), write::list(&kinds))];
    for kind in &kinds {
        files.push((folder.join("include").join(format!("{}_doors.h", kind.name)), write::header(kind)));
        files.push((rust.join(format!("{}.rs", kind.name)), write::rust(kind)));
    }
    Ok(files)
}
