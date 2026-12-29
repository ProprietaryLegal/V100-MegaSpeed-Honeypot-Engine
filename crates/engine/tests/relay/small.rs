// SPDX-License-Identifier: Apache-2.0
//! Exercise the production dispatch, card layout and HTTP service on a
//! twelve-layer pack. The installed program accepts only two full boards.
use super::*;

#[test]
#[ignore = "two RTX 3090s and the twelve-layer pack, driven by engine/tests/relay.py"]
fn serve() -> Result<(), String> {
    use desk::relay::Mode;
    card::prepare(card::Layout::Usual).map_err(|e| e.to_string())?;
    let args = std::io::stdin().lines().collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?;
    let options = Options::read(args.into_iter())?;
    assert_eq!(options.command, Command::Serve);
    assert_eq!(options.host, "127.0.0.1");
    assert_eq!(options.room, Some(5_700_000_000));
    assert!(matches!((options.relay, options.cards.len()), (Mode::Control, 1) | (Mode::On, 2)));
    let packs = open(&options)?;
    assert_eq!(packs.len(), 1);
    assert_eq!(muse::Muse::read(&[packs[0].head()])?.sizes.layers.len(), 12);
    dispatch(&options, packs)
}
