// SPDX-License-Identifier: Apache-2.0
//! A CPU-only witness. Print the bound address before accepting any requests.
mod model;
use std::net::TcpListener;
use web::Door;

fn main() -> std::io::Result<()> {
    if std::env::args().nth(1).as_deref() == Some("--fault") {
        web::shutdown::install()?;
        // The watch can call process::exit from a different thread.
        std::thread::spawn(|| {
            use std::io::Read;
            std::io::stdin().read_exact(&mut [0]).unwrap();
            std::process::exit(71);
        });
    }
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let door = Door::new(vec![model::script("first"), model::script("second")])?;
    println!("http://{}", listener.local_addr()?);
    door.serve(listener)
}
