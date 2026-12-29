// SPDX-License-Identifier: Apache-2.0
//! Verify buffer ownership, cancellation and reuse on a real rank.
use pack::{BLOCK, PAGE, Pack, aligned};
use std::io::{ErrorKind, Result};

fn main() -> Result<()> {
    let path = std::env::args_os().nth(1).expect("buffers RANK_FILE");
    let pack = Pack::open(path)?;
    assert!(pack.head().data_bytes >= 8 * BLOCK);
    let mut storage = [(); 3].map(|_| vec![0u8; BLOCK + PAGE]);
    let mut slots = storage.iter_mut().map(|s| aligned(s, BLOCK)).collect::<Result<Vec<_>>>()?;
    let addresses = slots.iter().map(|s| s.as_ptr()).collect::<Vec<_>>();

    // Hold the first transfer through its next turn. Refuse to reuse its
    // storage even if all other blocks have been released.
    pack.with_blocks(2, &mut slots, |blocks| {
        let first = blocks.next().unwrap()?;
        for _ in 1..addresses.len() {
            drop(blocks.next().unwrap()?);
        }
        let fault = blocks.next().unwrap().err().expect("reused a busy buffer");
        assert!(fault.to_string().contains("release block 0"));
        assert!(blocks.next().is_none());
        assert_eq!(first.bytes().as_ptr(), addresses[0]);
        Ok(())
    })?;

    // Reuse the same caller storage and stop early with pending reads.
    pack.with_blocks(2, &mut slots, |blocks| {
        for index in 0..8 {
            let block = blocks.next().unwrap()?;
            assert_eq!(block.bytes().as_ptr(), addresses[index % addresses.len()]);
            assert_eq!(block.offset, index * BLOCK);
            assert_eq!(block.bytes().len(), BLOCK);
        }
        Ok(())
    })?;
    let misaligned = &mut aligned(&mut storage[0], BLOCK + 1)?[1..];
    let error = pack.with_blocks::<()>(1, &mut [misaligned], |_| panic!("accepted an unaligned buffer")).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidData);
    println!("Caller addresses, order, busy slot, cancellation and misalignment checked");
    Ok(())
}
