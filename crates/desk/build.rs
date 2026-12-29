// SPDX-License-Identifier: Apache-2.0
use std::env;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(picture)");
    println!("cargo::rerun-if-env-changed=HONEYPOT_PICTURE");
    match env::var("HONEYPOT_PICTURE") {
        Ok(path) => {
            assert!(!path.is_empty(), "HONEYPOT_PICTURE is empty");
            println!("cargo::rustc-cfg=picture");
            println!("cargo::rustc-env=PICTURE={path}");
        }
        // Ignored tests still compile. Give an explicit --ignored run a useful missing path.
        Err(env::VarError::NotPresent) => println!("cargo::rustc-env=PICTURE=HONEYPOT_PICTURE-unset"),
        Err(e) => panic!("HONEYPOT_PICTURE: {e}"),
    }
}
