// SPDX-License-Identifier: Apache-2.0
//! Whoever hangs up while its answer is open is noticed at once: one thread waits for that on the lines of all of them, and nobody else has to look. The engine hears of it, and
//! with that the news of the answer end.
use std::collections::HashMap;
use std::ffi::c_int;
use std::io;
use std::net::TcpStream;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::Mutex;
use talk::Listening;

/// `struct epoll_event` of Linux; only on x86-64 without a gap.
#[cfg_attr(target_arch = "x86_64", repr(C, packed))]
#[cfg_attr(not(target_arch = "x86_64"), repr(C))]
#[derive(Clone, Copy)]
struct Event {
    what: u32,
    line: u64,
}

#[repr(C)]
struct Look {
    socket: c_int,
    wanted: i16,
    found: i16,
}

unsafe extern "C" {
    fn epoll_create1(flags: c_int) -> c_int;
    fn epoll_ctl(lines: c_int, does: c_int, socket: c_int, event: *mut Event) -> c_int;
    fn epoll_wait(lines: c_int, events: *mut Event, most: c_int, millis: c_int) -> c_int;
    fn poll(looks: *mut Look, count: std::ffi::c_ulong, millis: c_int) -> c_int;
}

const CLOSE_ON_EXEC: c_int = 0x8_0000;
const ADD: c_int = 1;
const REMOVE: c_int = 2;
/// The other end sends nothing more. That it is gone altogether, or that the line is broken, is told without being asked for.
const HUNG_UP: u32 = 0x2000;
const ONCE: u32 = 1 << 30;

fn checked(result: c_int) -> io::Result<c_int> {
    if result < 0 { Err(io::Error::last_os_error()) } else { Ok(result) }
}

struct Lines {
    epoll: OwnedFd,
    open: Mutex<Open>,
}

#[derive(Default)]
struct Open {
    last: u64,
    lines: HashMap<u64, Listening>,
}

impl Lines {
    /// The process has one, from its first answer on.
    fn get() -> io::Result<&'static Self> {
        static LINES: Mutex<Option<&'static Lines>> = Mutex::new(None);
        let mut there = LINES.lock().unwrap();
        if let Some(lines) = *there {
            return Ok(lines);
        }
        // SAFETY: a new descriptor that nobody else has.
        let epoll = unsafe { OwnedFd::from_raw_fd(checked(epoll_create1(CLOSE_ON_EXEC))?) };
        let lines: &'static Lines = Box::leak(Box::new(Lines { epoll, open: Mutex::default() }));
        std::thread::Builder::new().name("lines".into()).spawn(|| lines.wait())?;
        Ok(there.insert(lines))
    }

    fn wait(&self) {
        let mut events = [Event { what: 0, line: 0 }; 64];
        loop {
            // SAFETY: the system writes at most so many events there.
            let count = match checked(unsafe { epoll_wait(self.epoll.as_raw_fd(), events.as_mut_ptr(), events.len() as c_int, -1) }) {
                Ok(count) => count as usize,
                Err(why) if why.kind() == io::ErrorKind::Interrupted => continue,
                Err(why) => panic!("the lines of the callers cannot be watched: {why}"),
            };
            for event in &events[..count] {
                let line = event.line;
                let gone = self.open.lock().unwrap().lines.remove(&line);
                drop(gone); // tells the engine, and not under the lock
            }
        }
    }

    fn tell(&self, does: c_int, socket: RawFd, line: u64) -> io::Result<()> {
        let mut event = Event { what: HUNG_UP | ONCE, line };
        // SAFETY: both descriptors are open, and the system reads one event.
        checked(unsafe { epoll_ctl(self.epoll.as_raw_fd(), does, socket, &mut event) }).map(drop)
    }
}

/// The line on which an answer goes out. Dropped, the engine hears that nobody listens any more.
pub(crate) struct Line {
    lines: &'static Lines,
    number: u64,
    socket: RawFd,
}

impl Line {
    /// The socket must stay open for as long as this lives.
    pub(crate) fn new(socket: &TcpStream, listening: Listening) -> io::Result<Self> {
        let (lines, socket) = (Lines::get()?, socket.as_raw_fd());
        let number = {
            let mut open = lines.open.lock().unwrap();
            open.last += 1;
            let number = open.last;
            open.lines.insert(number, listening);
            number
        };
        let line = Line { lines, number, socket };
        lines.tell(ADD, socket, number)?;
        Ok(line)
    }

    /// The caller has hung up.
    pub(crate) fn is_gone(&self) -> bool {
        !self.lines.open.lock().unwrap().lines.contains_key(&self.number)
    }
}

impl Drop for Line {
    fn drop(&mut self) {
        // It is not there if it could not be watched at all, and then it need not be removed.
        let _ = self.lines.tell(REMOVE, self.socket, self.number);
        let listening = self.lines.open.lock().unwrap().lines.remove(&self.number);
        drop(listening);
    }
}

/// Has this caller hung up already?
pub(crate) fn hung_up(socket: &TcpStream) -> io::Result<bool> {
    let mut look = Look { socket: socket.as_raw_fd(), wanted: HUNG_UP as i16, found: 0 };
    // SAFETY: one entry, which the system reads and writes, and no wait.
    Ok(checked(unsafe { poll(&mut look, 1, 0) })? > 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::{Shutdown, TcpListener};
    use std::sync::mpsc::{RecvTimeoutError, channel};
    use std::time::Duration;

    const WAIT: Duration = Duration::from_secs(5);

    fn pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        (client, listener.accept().unwrap().0)
    }

    #[test]
    fn who_hangs_up_is_told_once_and_nobody_else_is() {
        let (tell, told) = channel();
        let lines: Vec<_> = (0..5).map(|who| {
            let (client, server) = pair();
            let tell = tell.clone();
            let line = Line::new(&server, Listening::new(move || tell.send(who).unwrap())).unwrap();
            (client, server, line)
        }).collect();
        // More of the next question is no sign of leaving, and what came before the end does not hide it.
        lines.iter().for_each(|(client, ..)| (&*client).write_all(b"GET /health").unwrap());
        assert_eq!(told.recv_timeout(Duration::from_millis(100)), Err(RecvTimeoutError::Timeout));
        assert!(lines.iter().all(|(_, server, line)| !line.is_gone() && !hung_up(server).unwrap()));
        lines[3].0.shutdown(Shutdown::Write).unwrap();
        assert_eq!(told.recv_timeout(WAIT), Ok(3));
        assert!(lines[3].2.is_gone() && hung_up(&lines[3].1).unwrap());
        assert_eq!(lines.iter().filter(|(.., line)| line.is_gone()).count(), 1);
        for (who, (client, server, line)) in lines.into_iter().enumerate() {
            drop(line); // an answer that ends
            if who != 3 {
                assert_eq!(told.recv_timeout(WAIT), Ok(who));
            }
            drop((client, server));
        }
        assert_eq!(told.recv_timeout(Duration::from_millis(100)), Err(RecvTimeoutError::Timeout), "told twice");
    }

    #[test]
    fn who_has_left_before_is_noticed_too() {
        let (client, server) = pair();
        drop(client);
        let (tell, told) = channel();
        let line = Line::new(&server, Listening::new(move || tell.send(()).unwrap())).unwrap();
        assert_eq!(told.recv_timeout(WAIT), Ok(()));
        assert!(line.is_gone());
    }
}
