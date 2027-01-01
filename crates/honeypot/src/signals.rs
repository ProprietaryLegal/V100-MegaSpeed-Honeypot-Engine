// SPDX-License-Identifier: Apache-2.0
//! Ctrl-C and `kill` end a program at once, whatever its cards are doing. From [at_end] on they end the engine in order instead.

use std::ffi::{c_int, c_void};
use std::io::{self, Read};
use std::os::fd::IntoRawFd;
use std::sync::atomic::{AtomicI32, Ordering::Relaxed};

const SIGINT: c_int = 2;
const SIGTERM: c_int = 15;
/// The handler gets a [Letter] about the signal, and a system call that it interrupts goes on.
const FLAGS: c_int = 0x4 | 0x1000_0000;

/// Where the handler says that a signal came.
static TELL: AtomicI32 = AtomicI32::new(-1);

/// `struct sigaction` of Linux on x86-64.
#[repr(C)]
struct Action {
    handler: extern "C" fn(c_int, *const Letter, *mut c_void),
    mask: [u64; 16],
    flags: c_int,
    restorer: usize,
}

/// The beginning of `siginfo_t`, as it is for a signal that a process sent.
#[repr(C)]
struct Letter {
    number: c_int,
    error: c_int,
    code: c_int,
    pad: c_int,
    sender: c_int,
}

unsafe extern "C" {
    fn sigaction(number: c_int, action: *const Action, old: *mut Action) -> c_int;
    fn write(file: c_int, bytes: *const c_void, count: usize) -> isize;
}

extern "C" fn told(_: c_int, letter: *const Letter, _: *mut c_void) {
    // SAFETY: with FLAGS the system passes a letter. A handler may call `write`, and the pipe stays open for the life of the program. Four bytes go in whole or not at
    // all; if the pipe is full, somebody has been told already.
    unsafe { write(TELL.load(Relaxed), (&raw const (*letter).sender).cast(), 4) };
}

/// Runs `end` in a thread of its own when the first of these signals comes, with the number of the process that sent it: 0 for the terminal. Called once.
pub fn at_end(end: impl FnOnce(u32) + Send + 'static) -> io::Result<()> {
    let (mut hear, tell) = io::pipe()?;
    TELL.store(tell.into_raw_fd(), Relaxed);
    std::thread::Builder::new().name("end".into()).spawn(move || {
        let mut sender = [0; 4];
        hear.read_exact(&mut sender).expect("the pipe stays open");
        end(u32::from_ne_bytes(sender));
    })?;
    for number in [SIGINT, SIGTERM] {
        let action = Action { handler: told, mask: [0; 16], flags: FLAGS, restorer: 0 };
        // SAFETY: the action has the system's layout; the handler does nothing that a handler must not do, and finds its pipe.
        if unsafe { sigaction(number, &action, std::ptr::null_mut()) } != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_signal_is_heard_with_its_sender_and_does_not_end_the_program() {
        let (tell, heard) = std::sync::mpsc::channel();
        super::at_end(move |sender| tell.send((std::thread::current().name().map(str::to_owned), sender)).unwrap()).unwrap();
        let mut kill = {
            let _guard = crate::EXEC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            std::process::Command::new("kill").arg(std::process::id().to_string()).spawn().unwrap()
        };
        assert_eq!(heard.recv().unwrap(), (Some("end".to_owned()), kill.id()));
        assert!(kill.wait().unwrap().success());
    }
}
