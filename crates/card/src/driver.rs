// SPDX-License-Identifier: Apache-2.0
//! The calls of NVIDIA's driver this engine makes, opened at run time, so building needs no toolkit. Every call checks its answer and names itself
//! in the fault. Signatures: `cuda.h` of CUDA 12.8 (the names the header maps to); entries of driver 580 and later.

use crate::{fault::{Done, Fault, What}, stands};
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::fs::File;
use std::io::{self, Write};
use std::mem::ManuallyDrop;
use std::os::fd::FromRawFd;
use std::ptr;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant, SystemTime};

unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
    fn memfd_create(name: *const c_char, flags: c_uint) -> c_int;
}

/// A shared library, open for the life of the program.
#[derive(Clone, Copy)]
pub struct Library {
    handle: *mut c_void,
}

impl Library {
    pub fn open(path: &str) -> Done<Self> {
        let name = CString::new(path).map_err(|_| Fault::new(What::Library { name: path.into(), reason: "not a file name".into() }))?;
        Self::load(path, &name)
    }

    /// Opens a copy that only this process has. A build that writes over the file changes what lies in the memory of everybody who opened it, and the driver
    /// fetches parts of a library late.
    pub fn own(path: &str) -> Done<Self> {
        let fault = |reason| Fault::new(What::Library { name: path.into(), reason });
        let bytes = std::fs::read(path).map_err(|why| fault(why.to_string()))?;
        // SAFETY: the name ends in a zero byte; the answer is a new file or -1.
        let number = unsafe { memfd_create(c"kernels".as_ptr(), 0) };
        if number < 0 {
            return Err(fault(io::Error::last_os_error().to_string()));
        }
        // SAFETY: this file belongs to nobody else. It stays open, for the loader takes two libraries of one name for the same one.
        let mut copy = ManuallyDrop::new(unsafe { File::from_raw_fd(number) });
        copy.write_all(&bytes).map_err(|why| fault(why.to_string()))?;
        Self::load(path, &CString::new(format!("/proc/self/fd/{number}")).expect("no zero byte"))
    }

    fn load(path: &str, file: &CStr) -> Done<Self> {
        const NOW: c_int = 2;
        // SAFETY: `file` ends in a zero byte; the library is never closed.
        let handle = unsafe { dlopen(file.as_ptr(), NOW) };
        if handle.is_null() { Err(Fault::new(What::Library { name: path.into(), reason: last_error() })) } else { Ok(Self { handle }) }
    }

    /// # Safety
    /// `F` must be a function pointer type with the entry's C signature.
    pub unsafe fn entry<F: Copy>(&self, name: &str) -> Done<F> {
        const { assert!(size_of::<F>() == size_of::<*mut c_void>()) };
        let fault = |reason| Fault::new(What::Library { name: name.into(), reason });
        let symbol = CString::new(name).map_err(|_| fault("not an entry name".into()))?;
        // SAFETY: the handle is open and `symbol` ends in a zero byte.
        let found = unsafe { dlsym(self.handle, symbol.as_ptr()) };
        if found.is_null() {
            return Err(fault(last_error()));
        }
        // SAFETY: same size (checked above); the caller vouches for the signature.
        Ok(unsafe { std::mem::transmute_copy(&found) })
    }
}

fn last_error() -> String {
    // SAFETY: null, or a string that lives until this thread's next dl call.
    let text = unsafe { dlerror() };
    if text.is_null() {
        return "no reason given".into();
    }
    // SAFETY: not null, ends in a zero byte.
    unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned()
}

/// The driver's handles, each its own type, so that no call can be given the wrong one.
macro_rules! handles {
    ($($name:ident),*) => {$(
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(transparent)]
        pub struct $name(pub *mut c_void);
        impl $name {
            pub const NONE: Self = Self(ptr::null_mut());
        }
    )*};
}
handles!(Context, Module, Entry, Stream, Event, Graph, Runnable, Node);

/// `CUmemAllocationProp_v1`: one kind of memory, on one card.
#[repr(C)]
pub struct Kind {
    pub sort: c_int,
    pub handles: c_int,
    pub place: c_int,
    pub id: c_int,
    pub windows: *mut c_void,
    pub extra: [u8; 8],
}
/// `CUmemAccessDesc_v1`.
#[repr(C)]
pub struct Access {
    pub place: c_int,
    pub id: c_int,
    pub allowed: c_int,
}
/// `CUDA_GRAPH_INSTANTIATE_PARAMS`.
#[repr(C)]
pub struct Making {
    pub flags: u64,
    pub upload: Stream,
    pub culprit: Node,
    pub result: c_int,
}

/// CUmemcpyAttributes_v1 in cuda.h 12.8. CUmemLocation is a type and an id.
#[repr(C)]
pub struct CopyAttributes {
    pub order: c_int,
    pub src: [c_int; 2],
    pub dst: [c_int; 2],
    pub flags: c_uint,
}

/// `CUDA_MEMCPY2D_v2`: lines of `width` bytes, `pitch` apart. The sides are `UNIFIED`: an address says by itself whether it is the host's or a card's.
#[repr(C)]
pub struct Lines {
    pub from: Side,
    pub to: Side,
    pub width: usize,
    pub lines: usize,
}
#[repr(C)]
pub struct Side {
    x: usize,
    y: usize,
    sort: c_int,
    host: *mut c_void,
    at: u64,
    array: *mut c_void,
    pitch: usize,
}
impl Side {
    pub fn new(at: u64, pitch: u64) -> Self {
        const UNIFIED: c_int = 4;
        Self { x: 0, y: 0, sort: UNIFIED, host: ptr::null_mut(), at, array: ptr::null_mut(), pitch: pitch as usize }
    }
}

macro_rules! driver {
    ($($name:ident = $symbol:literal ($($arg:ident: $kind:ty),*);)*) => {
        pub struct Driver {
            /// Set from outside: no wait of the host goes on.
            pub stopped: &'static AtomicBool,
            /// HONEYPOT_TRACE_LINE: a call that holds the host so long is told.
            slow: Option<Duration>,
            error_name: unsafe extern "C" fn(c_int, *mut *const c_char) -> c_int,
            $($name: unsafe extern "C" fn($($kind),*) -> c_int,)*
        }
        impl Driver {
            pub fn open(stopped: &'static AtomicBool) -> Done<Self> {
                let library = Library::open("libcuda.so.1")?;
                let slow = std::env::var_os("HONEYPOT_TRACE_LINE").map(|_| Duration::from_millis(3));
                // SAFETY: every signature below is the header's.
                unsafe { Ok(Self { stopped, slow, error_name: library.entry("cuGetErrorName")?, $($name: library.entry($symbol)?,)* }) }
            }
            $(
                /// # Safety
                /// As the header says for this call.
                #[allow(clippy::too_many_arguments)]
                pub unsafe fn $name(&self, $($arg: $kind),*) -> Done {
                    // SAFETY: handed on to the caller.
                    match self.timed($symbol, || unsafe { (self.$name)($($arg),*) }) {
                        0 => Ok(()),
                        code => Err(self.fault($symbol, code)),
                    }
                }
            )*
        }
    };
}
driver! {
    init = "cuInit"(flags: c_uint);
    card_by_bus = "cuDeviceGetByPCIBusId"(device: *mut c_int, bus: *const c_char);
    count = "cuDeviceGetCount"(count: *mut c_int);
    card_by_number = "cuDeviceGet"(device: *mut c_int, number: c_int);
    bus = "cuDeviceGetPCIBusId"(bus: *mut c_char, length: c_int, device: c_int);
    model = "cuDeviceGetName"(name: *mut c_char, length: c_int, device: c_int);
    can = "cuDeviceGetAttribute"(value: *mut c_int, what: c_int, device: c_int);
    retain = "cuDevicePrimaryCtxRetain"(context: *mut Context, device: c_int);
    another = "cuCtxCreate_v2"(context: *mut Context, flags: c_uint, device: c_int);
    room = "cuMemGetInfo_v2"(free: *mut usize, all: *mut usize);
    grain = "cuMemGetAllocationGranularity"(bytes: *mut usize, kind: *const Kind, which: c_int);
    set_current = "cuCtxSetCurrent"(context: Context);
    reserve = "cuMemAddressReserve"(at: *mut u64, bytes: usize, alignment: usize, wanted: u64, flags: u64);
    create = "cuMemCreate"(memory: *mut u64, bytes: usize, kind: *const Kind, flags: u64);
    map = "cuMemMap"(at: u64, bytes: usize, offset: usize, memory: u64, flags: u64);
    allow = "cuMemSetAccess"(at: u64, bytes: usize, who: *const Access, count: usize);
    register = "cuMemHostRegister_v2"(host: *mut c_void, bytes: usize, flags: c_uint);
    unregister = "cuMemHostUnregister"(host: *mut c_void);
    seen_as = "cuMemHostGetDevicePointer_v2"(at: *mut u64, host: *mut c_void, flags: c_uint);
    load = "cuModuleLoadData"(module: *mut Module, compiled: *const c_void);
    entry = "cuModuleGetFunction"(entry: *mut Entry, module: Module, name: *const c_char);
    set_entry = "cuFuncSetAttribute"(entry: Entry, what: c_int, value: c_int);
    set_cache = "cuFuncSetCacheConfig"(entry: Entry, how: c_int);
    set_everyones_cache = "cuCtxSetCacheConfig"(how: c_int);
    variable = "cuModuleGetGlobal_v2"(at: *mut u64, bytes: *mut usize, module: Module, name: *const c_char);
    argument = "cuFuncGetParamInfo"(entry: Entry, k: usize, offset: *mut usize, bytes: *mut usize);
    bring = "cuFuncLoad"(entry: Entry);
    launch = "cuLaunchKernel"(entry: Entry, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, on: Stream, each: *mut *mut c_void, packed: *mut *mut c_void);
    launch_together = "cuLaunchCooperativeKernel"(entry: Entry, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, on: Stream, each: *mut *mut c_void);
    stream = "cuStreamCreateWithPriority"(stream: *mut Stream, flags: c_uint, priority: c_int);
    query = "cuStreamQuery"(stream: Stream);
    copy = "cuMemcpyAsync"(to: u64, from: u64, bytes: usize, on: Stream);
    batch = "cuMemcpyBatchAsync"(to: *mut u64, from: *mut u64, sizes: *mut usize, count: usize, attrs: *mut CopyAttributes, indices: *mut usize, n: usize, failed: *mut usize, on: Stream);
    copy_lines = "cuMemcpy2DAsync_v2"(what: *const Lines, on: Stream);
    write = "cuMemcpyHtoDAsync_v2"(to: u64, from: *const c_void, bytes: usize, on: Stream);
    fill8 = "cuMemsetD8Async"(to: u64, value: u8, count: usize, on: Stream);
    fill16 = "cuMemsetD16Async"(to: u64, value: u16, count: usize, on: Stream);
    fill32 = "cuMemsetD32Async"(to: u64, value: c_uint, count: usize, on: Stream);
    wait32 = "cuStreamWaitValue32_v2"(on: Stream, at: u64, value: u32, flags: c_uint);
    wait64 = "cuStreamWaitValue64_v2"(on: Stream, at: u64, value: u64, flags: c_uint);
    write32 = "cuStreamWriteValue32_v2"(on: Stream, at: u64, value: u32, flags: c_uint);
    write64 = "cuStreamWriteValue64_v2"(on: Stream, at: u64, value: u64, flags: c_uint);
    event = "cuEventCreate"(event: *mut Event, flags: c_uint);
    set_event = "cuEventRecord"(event: Event, on: Stream);
    wait_event = "cuStreamWaitEvent"(on: Stream, event: Event, flags: c_uint);
    query_event = "cuEventQuery"(event: Event);
    between = "cuEventElapsedTime"(ms: *mut f32, from: Event, to: Event);
    begin = "cuStreamBeginCapture_v2"(on: Stream, mode: c_int);
    end = "cuStreamEndCapture"(on: Stream, graph: *mut Graph);
    nodes = "cuGraphGetNodes"(graph: Graph, nodes: *mut Node, count: *mut usize);
    make = "cuGraphInstantiateWithParams"(runnable: *mut Runnable, graph: Graph, making: *mut Making);
    discard = "cuGraphDestroy"(graph: Graph);
    run = "cuGraphLaunch"(runnable: Runnable, on: Stream);
    unmake = "cuGraphExecDestroy"(runnable: Runnable);
}

pub const NOT_READY: i32 = 600;
pub const INVALID_VALUE: i32 = 1;

impl Driver {
    fn timed(&self, call: &'static str, make: impl FnOnce() -> c_int) -> c_int {
        let Some(limit) = self.slow else { return stands::inside(call, make) };
        let before = Instant::now();
        let code = stands::inside(call, make);
        let took = before.elapsed();
        if took >= limit {
            let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default();
            // Kept, not written: a card's thread that waits for a drive keeps the other cards waiting.
            stands::record(format_args!("line-slow-call {call} {} us until {:.6} {}", took.as_micros(), now.as_secs_f64(), std::thread::current().name().unwrap_or("a thread")));
        }
        code
    }

    pub fn fault(&self, call: &'static str, code: c_int) -> Fault {
        let mut text = ptr::null();
        // SAFETY: fills a pointer to a static string.
        unsafe { (self.error_name)(code, &mut text) };
        // SAFETY: null or static.
        let name = if text.is_null() { "an unknown error".into() } else { unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned() };
        Fault::new(What::Driver { call, code, name })
    }
}

/// True for the driver's answer `code`, false for success; every other answer is a fault.
pub fn answers(result: Done, code: i32) -> Done<bool> {
    match result {
        Ok(()) => Ok(false),
        Err(Fault { what: What::Driver { code: c, .. }, .. }) if c == code => Ok(true),
        Err(fault) => Err(fault),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sum of many lines of code that were not in memory before the file was written over: reading them late is what ended a server on 28 December 2026.
    #[test]
    fn a_library_stays_as_it_was_when_its_file_is_written_over() {
        Library::open("libm.so.6").unwrap();
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        let path = maps.lines().find(|line| line.contains("libm.so.6") || line.contains("libm-")).and_then(|line| line.split_whitespace().last()).unwrap();
        let copy = std::env::temp_dir().join(format!("honeypot-library-{}", std::process::id()));
        let bytes = std::fs::read(path).unwrap();
        std::fs::write(&copy, &bytes).unwrap();
        let library = Library::own(copy.to_str().unwrap()).unwrap();
        std::fs::write(&copy, vec![0xcc; bytes.len()]).unwrap();
        // SAFETY: the C signature of both.
        let (cos, tgamma): (extern "C" fn(f64) -> f64, extern "C" fn(f64) -> f64) = unsafe { (library.entry("cos").unwrap(), library.entry("tgamma").unwrap()) };
        assert_eq!((cos(0.0), tgamma(5.0)), (1.0, 24.0));
        std::fs::remove_file(copy).unwrap();
    }
}
