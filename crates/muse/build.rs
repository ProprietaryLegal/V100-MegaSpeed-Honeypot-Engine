// SPDX-License-Identifier: Apache-2.0
use std::env;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(packs)");
    println!("cargo::rerun-if-env-changed=HONEYPOT_PACKS");
    match env::var("HONEYPOT_PACKS") {
        Ok(path) => {
            assert!(!path.is_empty(), "HONEYPOT_PACKS is empty");
            println!("cargo::rustc-cfg=packs");
            println!("cargo::rustc-env=PACKS={path}");
        }
        // Ignored tests still compile. Give an explicit --ignored run a useful missing path.
        Err(env::VarError::NotPresent) => println!("cargo::rustc-env=PACKS=HONEYPOT_PACKS-unset"),
        Err(e) => panic!("HONEYPOT_PACKS: {e}"),
    }
}
