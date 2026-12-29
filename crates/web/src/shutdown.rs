// SPDX-License-Identifier: Apache-2.0
//! The watch and paper card can end the process from their own threads.
//! Leave the socket with its only writer. `finish` gives it time to send
//! the error, without waiting indefinitely for a blocked client. The watch
//! has to be told of it, and an exit hook calls it.
use std::io;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::time::{Duration, Instant};

static ENDING: AtomicBool = AtomicBool::new(false);
static ACTIVE: AtomicUsize = AtomicUsize::new(0);

pub struct Stream;

impl Stream {
    pub fn open() -> Self {
        ACTIVE.fetch_add(1, SeqCst);
        Self
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        ACTIVE.fetch_sub(1, SeqCst);
    }
}

pub fn ending() -> bool {
    ENDING.load(SeqCst)
}

pub fn begin() {
    ENDING.store(true, SeqCst);
}

extern "C" fn at_exit() {
    finish()
}

pub fn finish() {
    begin();
    let start = Instant::now();
    // Waiting streams check the shutdown flag on each wakeup.
    while ACTIVE.load(SeqCst) != 0 && start.elapsed() < Duration::from_millis(250) {
        std::thread::sleep(Duration::from_millis(1));
    }
}

pub fn install() -> io::Result<()> {
    // process::exit in paper skips Rust destructors. Until it can call
    // a drain function, only a process exit hook runs here.
    unsafe extern "C" {
        fn atexit(callback: extern "C" fn()) -> std::ffi::c_int;
    }
    // SAFETY: the callback only uses statics and a monotonic clock. Its
    // code lives in the server executable until process termination.
    if unsafe { atexit(at_exit) } != 0 {
        return Err(io::Error::other("could not register stream shutdown"));
    }
    Ok(())
}
