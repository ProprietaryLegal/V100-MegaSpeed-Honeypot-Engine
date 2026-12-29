// SPDX-License-Identifier: Apache-2.0
//! The cards of this machine as the system knows them, before the driver's library is asked. A program that sees only its own cards starts sooner: at its first call the
//! driver opens every card that the program may see, and each kernel library asks about each of them. MEASURED on a machine with twelve V100s, 2026-12-29, a model on one of
//! them: 1.7 s until the card is open when all are seen, 1.05 when one is.
use std::io;
use std::path::Path;

const CARDS: &str = "/proc/driver/nvidia/gpus";
/// Which cards the driver shows to a program: their own names, with commas between them.
pub(crate) const SEEN: &str = "CUDA_VISIBLE_DEVICES";

struct Known {
    bus: String,
    model: String,
    id: String,
}

/// Where a card sits, in any of the forms that the driver takes: domain:bus:device.function, without the function, or without the domain.
fn place(bus: &str) -> Option<[u32; 4]> {
    let (place, function) = bus.rsplit_once('.').unwrap_or((bus, "0"));
    let parts: Vec<&str> = place.split(':').collect();
    let (domain, bus, device) = match parts[..] {
        [bus, device] => ("0", bus, device),
        [domain, bus, device] => (domain, bus, device),
        _ => return None,
    };
    let number = |hex: &str| u32::from_str_radix(hex, 16).ok();
    Some([number(domain)?, number(bus)?, number(device)?, number(function)?])
}

fn known(folder: &Path) -> io::Result<Vec<Known>> {
    let mut cards = std::fs::read_dir(folder)?.map(|entry| {
        let entry = entry?;
        let bus = entry.file_name().to_string_lossy().into_owned();
        let said = std::fs::read_to_string(entry.path().join("information"))?;
        let of = |what: &str| said.lines().find_map(|line| line.strip_prefix(what)?.trim_start().strip_prefix(':')).unwrap_or_default().trim().to_owned();
        Ok(Known { model: of("Model"), id: of("GPU UUID"), bus })
    }).collect::<io::Result<Vec<_>>>()?;
    cards.sort_by_key(|card| place(&card.bus));
    Ok(cards)
}

/// Where each card of this machine sits, and what it is.
pub fn there() -> io::Result<Vec<(String, String)>> {
    Ok(known(Path::new(CARDS))?.into_iter().map(|card| (card.bus, card.model)).collect())
}

/// What the driver must be told to show these cards alone. None where the system does not know all of them: then the driver shows every card, and says what is wrong with a name.
pub(crate) fn only(buses: &[String]) -> Option<String> {
    choose(&known(Path::new(CARDS)).ok()?, buses)
}

fn choose(known: &[Known], buses: &[String]) -> Option<String> {
    let mut ids: Vec<&str> = vec![];
    for bus in buses {
        let place = place(bus)?;
        let card = known.iter().find(|card| self::place(&card.bus) == Some(place))?;
        // Of a card that nobody has opened since the machine started the system may not know the name yet and writes question marks.
        if !card.id.starts_with("GPU-") || card.id.contains('?') {
            return None;
        }
        if !ids.contains(&card.id.as_str()) {
            ids.push(&card.id);
        }
    }
    (!ids.is_empty()).then(|| ids.join(","))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_program_sees_the_cards_that_were_named_and_no_other() {
        let folder = std::env::temp_dir().join(format!("honeypot-seen-{}", std::process::id()));
        for (bus, id) in [("0000:1a:00.0", "GPU-11111111-2222"), ("0000:0a:00.0", "GPU-33333333-4444"), ("0001:1a:00.0", "GPU-????????-????")] {
            std::fs::create_dir_all(folder.join(bus)).unwrap();
            // As the driver writes it.
            let said = format!("Model: \t\t Tesla V100-SXM2-32GB\nIRQ:   \t\t 1\nGPU UUID: \t {id}\nVideo BIOS: \t ??.??.??.??.??\nBus Type: \t PCIe\n");
            std::fs::write(folder.join(bus).join("information"), said).unwrap();
        }
        let known = known(&folder).unwrap();
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(known.iter().map(|card| (card.bus.as_str(), card.model.as_str())).collect::<Vec<_>>(),
            [("0000:0a:00.0", "Tesla V100-SXM2-32GB"), ("0000:1a:00.0", "Tesla V100-SXM2-32GB"), ("0001:1a:00.0", "Tesla V100-SXM2-32GB")]);
        let only = |buses: &[&str]| choose(&known, &buses.iter().map(|bus| (*bus).to_owned()).collect::<Vec<_>>());
        // As nvidia-smi names it, as the system does, and in the shorter forms of cuDeviceGetByPCIBusId.
        for name in ["00000000:1A:00.0", "0000:1a:00.0", "0000:1A:00", "1a:00.0"] {
            assert_eq!(only(&[name]).as_deref(), Some("GPU-11111111-2222"), "{name}");
        }
        assert_eq!(only(&["1a:00.0", "0a:00.0", "1a:00.0"]).as_deref(), Some("GPU-11111111-2222,GPU-33333333-4444"), "in the order they were named, each once");
        for unknown in [&["0000:1f:00.0"][..], &["1a:00.0", "nowhere"], &["0001:1a:00.0"], &[]] {
            assert_eq!(only(unknown), None, "{unknown:?}");
        }
    }
}
