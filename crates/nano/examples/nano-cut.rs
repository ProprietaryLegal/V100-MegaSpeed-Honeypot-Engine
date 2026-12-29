// SPDX-License-Identifier: Apache-2.0
//! Only for the two-card acceptance run. The pack is explicitly marked.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let source = std::path::PathBuf::from(args.next().ok_or("give the checkpoint")?);
    let dest = std::path::PathBuf::from(args.next().ok_or("give a new folder")?);
    if args.next().is_some() {
        return Err("nano-cut CHECKPOINT DESTINATION".into());
    }
    for h in pack::nano::trial(&source, &dest, 8)? {
        println!("Nano seven-position test rank {} {} bytes", h.rank.index(), h.data_bytes);
    }
    Ok(())
}
