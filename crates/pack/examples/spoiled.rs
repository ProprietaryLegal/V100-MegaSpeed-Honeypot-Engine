// SPDX-License-Identifier: Apache-2.0
//! Run on a pack with a bad second block. The first buffer is still in use when the fault arrives.
use pack::{BLOCK, BadBlock, PAGE, Pack, aligned};
use std::io::Result;

fn main() -> Result<()> {
    let pack = Pack::open(std::env::args_os().nth(1).expect("path to spoiled pack"))?;
    assert!(pack.head().data_bytes >= 3 * BLOCK);
    let mut storage = vec![0; 2 * BLOCK + PAGE - 1];
    let (first, second) = aligned(&mut storage, 2 * BLOCK)?.split_at_mut(BLOCK);
    let mut outstanding = Vec::new();
    let fault = pack.with_blocks(2, &mut [first, second], |blocks| {
        let held = blocks.next().unwrap()?;
        outstanding.extend_from_slice(held.bytes());
        let _next = blocks.next().unwrap()?;
        Ok(())
    }).unwrap_err();
    let bad = fault.downcast::<BadBlock>()?;
    assert_eq!(bad.block, 1);
    assert!(first == outstanding, "the reader overwrote a pending transfer after {bad}");
    println!("{bad}. The first buffer is intact.");
    Ok(())
}
