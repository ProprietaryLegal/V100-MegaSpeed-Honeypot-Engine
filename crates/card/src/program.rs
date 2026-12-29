// SPDX-License-Identifier: Apache-2.0
//! Compiled programs, opened from the compiled file: no compiler, no toolkit, no runtime of NVIDIA's in between.

use crate::driver::{Driver, Entry, INVALID_VALUE, Module, answers};
use crate::fault::{At, Done, Fault};
use crate::memory::{Place, Sort};
use crate::{Brand, Card};
use std::ffi::{CString, c_int};
use std::marker::PhantomData;

/// `CUfunction_attribute`.
const MOST_SHARED: c_int = 8;
const SHARED_PART: c_int = 9;

/// A compiled file, on one card.
pub struct Program<'id> {
    driver: &'static Driver,
    module: Module,
    brand: Brand<'id>,
}

/// One entry of a program, on its card and ready to be launched.
pub struct Function<'id> {
    driver: &'static Driver,
    pub(crate) entry: Entry,
    pub(crate) name: String,
    /// Where each argument begins, and so many bytes all of them are.
    pub(crate) offsets: Vec<usize>,
    pub(crate) bytes: usize,
    brand: Brand<'id>,
}

/// How large a launch is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    /// Shared memory beyond what the program itself names, in bytes.
    pub shared: u32,
    /// All blocks run at the same time and may wait for each other.
    pub together: bool,
}

impl<'id> Card<'id> {
    /// An unchecked image cannot be passed to a loader that takes no length.
    /// ```compile_fail
    /// fn truncated(card: &card::Card) { let _ = card.program(&[]); }
    /// ```
    ///
    /// # Safety
    /// Supply a complete, trusted module. Every byte the driver can read from its header
    /// and sections must be inside `compiled`, including the terminator for text.
    pub unsafe fn program(&self, compiled: &[u8]) -> Done<Program<'id>> {
        let mut module = Module::NONE;
        // SAFETY: the caller vouches for the full image and the driver writes one handle.
        unsafe { self.driver.load(&mut module, compiled.as_ptr().cast()) }?;
        Ok(Program { driver: self.driver, module, brand: PhantomData })
    }

    /// How the on-chip memory is divided between cache and shared memory (`CUfunc_cache`) for functions that do not say it themselves: speed, not results.
    pub fn set_cache(&self, how: i32) -> Done {
        // SAFETY: a plain number for this thread's context.
        unsafe { self.driver.set_everyones_cache(how) }
    }
}

impl<'id> Program<'id> {
    /// `most_shared`: the largest `Shape::shared` it will ever be launched with. The code goes to the card now and not at the first launch: for that
    /// the driver lets the card run dry, which beside a queue that waits never ends.
    pub fn function(&self, name: &str, most_shared: u32) -> Done<Function<'id>> {
        const FREE_OF_ASKING: u32 = 48 << 10;
        let text = CString::new(name).map_err(|_| Fault::refused("not the name of an entry"))?;
        let (mut entry, mut offsets, mut bytes) = (Entry::NONE, vec![], 0);
        // SAFETY: a live module, a zero-ended name, and locals to write into.
        unsafe {
            self.driver.entry(&mut entry, self.module, text.as_ptr()).at(|| format!("entry {name}"))?;
            if most_shared > FREE_OF_ASKING {
                self.driver.set_entry(entry, MOST_SHARED, most_shared as c_int).at(|| format!("{most_shared} bytes of shared memory for {name}"))?;
            }
            for k in 0.. {
                let (mut offset, mut size) = (0, 0);
                if answers(self.driver.argument(entry, k, &mut offset, &mut size), INVALID_VALUE)? {
                    break; // there is no argument number k
                }
                offsets.push(offset);
                bytes = bytes.max(offset + size);
            }
            self.driver.bring(entry).at(|| format!("the code of {name}"))?;
        }
        Ok(Function { driver: self.driver, entry, name: name.into(), offsets, bytes, brand: PhantomData })
    }

    /// A variable of the program, where the driver put it: another address in every process.
    pub fn variable(&self, name: &str) -> Done<Place<'id>> {
        let text = CString::new(name).map_err(|_| Fault::refused("not the name of a variable"))?;
        let (mut at, mut bytes) = (0, 0);
        // SAFETY: a live module, a zero-ended name, and locals to write into.
        unsafe { self.driver.variable(&mut at, &mut bytes, self.module, text.as_ptr()) }.at(|| format!("variable {name}"))?;
        Ok(Place::new(at, bytes as u64, Sort::Card))
    }
}

impl Function<'_> {
    pub fn name(&self) -> &str {
        &self.name
    }

    /// As `Card::set_cache`, for this function.
    pub fn set_cache(&self, how: i32) -> Done {
        // SAFETY: a live entry and a plain number.
        unsafe { self.driver.set_cache(self.entry, how) }
    }

    /// So many percent of the on-chip memory are shared memory while it runs, -1 as the driver likes: speed, not results.
    pub fn set_shared_part(&self, percent: i32) -> Done {
        // SAFETY: as above.
        unsafe { self.driver.set_entry(self.entry, SHARED_PART, percent) }
    }
}
