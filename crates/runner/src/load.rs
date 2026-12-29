// SPDX-License-Identifier: Apache-2.0
//! The pack's data on its way to its place on the card: some threads read and check blocks into pinned memory, and the card's own thread has the card fetch them. They go
//! through a queue of their own, so that the card can work meanwhile.

use card::{At, Card, Done, Fault, Orders, Place, Queue};
use pack::{Block, Blocks, Pack};
use std::collections::VecDeque;

const READERS: usize = 8;
/// So many blocks of 4 MiB wait for the bus at most. It takes them in 10 ms, with eight lanes; so often at least the thread has to look.
const IN_LINE: usize = 16;
/// Beside those one that is full and one that is read into for each reader.
const BUFFERS: usize = IN_LINE + 2 * READERS;

pub(crate) struct Loading<'l, 'b, 'id> {
    card: &'l Card<'id>,
    queue: &'l Queue<'id>,
    blocks: &'l mut Blocks<'b>,
    pinned: Place<'id>,
    weights: Place<'id>,
    /// Which of the queue's ticks says that the card has fetched it.
    line: VecDeque<(u32, Block<'b>)>,
}

impl<'b, 'id> Loading<'_, 'b, 'id> {
    /// Has the card fetch what is read by now, and waits for nothing.
    pub fn some(&mut self) -> Done {
        while self.line.front().is_some_and(|(tick, _)| *tick <= self.queue.passed()) {
            self.line.pop_front();
        }
        while self.line.len() < IN_LINE && let Some(block) = self.blocks.ready() {
            self.fetch(block.map_err(fault).at(what)?)?;
        }
        Ok(())
    }

    /// Returns when all is there.
    pub fn rest(&mut self) -> Done {
        while let Some(block) = self.blocks.next() {
            self.fetch(block.map_err(fault).at(what)?)?;
            if self.line.len() == IN_LINE && let Some((tick, _block)) = self.line.pop_front() {
                crate::until(self.card, self.queue, tick, &mut || Ok(())).at(what)?;
            }
        }
        self.queue.finish(crate::START).at(what)?;
        self.line.clear();
        Ok(())
    }

    fn fetch(&mut self, block: Block<'b>) -> Done {
        let bytes = block.bytes();
        let from = self.pinned.part(bytes.as_ptr() as u64 - self.pinned.address(), bytes.len() as u64).expect("a block lies in the pinned memory");
        let to = self.weights.part(block.offset as u64, bytes.len() as u64).ok_or_else(|| Fault::refused("the pack's data is longer than its place")).at(what)?;
        self.queue.copy(to, from).at(what)?;
        self.line.push_back((self.queue.tick().at(what)?, block));
        Ok(())
    }
}

fn what() -> String {
    "loading the weights".into()
}

fn fault(why: std::io::Error) -> Fault {
    why.downcast::<Fault>().unwrap_or_else(|why| Fault::refused(why.to_string()))
}

/// Loads the weights, and `work` has the thread meanwhile. It says when it has a moment ([`Loading::some`]) or can go no further without them ([`Loading::rest`]).
pub(crate) fn beside<'id, T>(card: &Card<'id>, queue: &Queue<'id>, pack: &Pack, weights: Place<'id>, work: impl FnOnce(&mut Loading<'_, '_, 'id>) -> Done<T>) -> Done<T> {
    let staging = card.host_block(BUFFERS * pack::BLOCK)?;
    let pinned = staging.place();
    // SAFETY: only a completed copy returns its buffer. On failure the readers stop before
    // pending blocks drop, and the pinned memory stays mapped for the life of the process.
    let mut buffers: Vec<&mut [u8]> = unsafe { staging.bytes() }.chunks_exact_mut(pack::BLOCK).collect();
    pack.with_blocks(READERS, &mut buffers, |blocks| {
        let mut loading = Loading { card, queue, blocks, pinned, weights, line: VecDeque::new() };
        let done = work(&mut loading).and_then(|out| loading.rest().map(|()| out));
        if done.is_err() {
            loading.blocks.cancel();
        }
        done.map_err(std::io::Error::other)
    }).map_err(fault)
}
