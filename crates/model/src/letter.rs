// SPDX-License-Identifier: Apache-2.0
//! What the host tells a card in front of a round: bytes, and where on the card they shall lie.

use doors::{On, Spot};

/// Parts begin at multiples of this in the letter, too.
const ALIGNED: usize = 16;

pub struct Letter<'a> {
    room: &'a mut [u8],
    used: usize,
    /// Where on the card, and from which byte of the room on.
    parts: Vec<(Spot, usize)>,
    copies: Vec<(Spot, Spot)>,
}

impl<'a> Letter<'a> {
    /// `room`: memory of the host that the card can read, begun at a whole page.
    pub fn new(room: &'a mut [u8]) -> Self {
        Letter { room, used: 0, parts: vec![], copies: vec![] }
    }

    /// The bytes that will lie at `to` when the round begins; to be filled whole. What is put behind each other on the card and here travels as one copy.
    pub fn put(&mut self, to: Spot) -> &mut [u8] {
        assert!(to.on == On::Here, "a letter to {to:?}");
        let (at, bytes) = (self.used.next_multiple_of(ALIGNED), to.bytes as usize);
        let room = self.room.len();
        assert!(at + bytes <= room, "a letter of more than {room} bytes: the plan's longest is too short");
        match self.parts.last_mut() {
            Some((last, from)) if last.end() == to.at && *from + last.bytes as usize == at => last.bytes += to.bytes,
            _ => self.parts.push((to, at)),
        }
        self.used = at + bytes;
        &mut self.room[at..at + bytes]
    }

    /// What is put next begins 32 bytes from all before it. Units of a card that ask the host for the same 32 bytes are answered one after the other: twenty numbers
    /// 16 bytes apart come 4 us later than 32 apart.
    pub fn apart(&mut self) {
        self.used = self.used.next_multiple_of(32);
    }

    /// The same for whole numbers of four bytes. `to` has room for exactly so many.
    pub fn numbers(&mut self, to: Spot, numbers: impl IntoIterator<Item = i32>) {
        let mut numbers = numbers.into_iter();
        let places = self.put(to).as_chunks_mut::<4>().0;
        for place in places {
            *place = numbers.next().expect("fewer numbers than the place has").to_le_bytes();
        }
        assert!(numbers.next().is_none(), "more numbers than the place has");
    }

    /// Has the card copy something of its own, in front of the round.
    pub fn copy(&mut self, to: Spot, from: Spot) {
        self.copies.push((to, from));
    }

    pub fn parts(&self) -> &[(Spot, usize)] {
        &self.parts
    }
    pub fn copies(&self) -> &[(Spot, Spot)] {
        &self.copies
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn here(at: u64, bytes: u64) -> Spot {
        Spot { on: On::Here, at, bytes }
    }

    #[test]
    fn neighbours_travel_together() {
        let mut room = vec![0xffu8; 256];
        let mut letter = Letter::new(&mut room);
        letter.numbers(here(1024, 16), [1, 2, 3, 4]);
        letter.numbers(here(1040, 8), [5, 6]);
        letter.put(here(1048, 4)).fill(0); // its neighbour on the card, but not here: parts begin at 16
        letter.numbers(here(4096, 4), [-1]);
        assert_eq!(letter.parts(), [(here(1024, 24), 0), (here(1048, 4), 32), (here(4096, 4), 48)]);
        assert_eq!(room[..24], [1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0, 5, 0, 0, 0, 6, 0, 0, 0]);
        assert_eq!(room[32..36], [0; 4]);
        assert_eq!(room[48..52], [0xff; 4]);
    }

    #[test]
    fn numbers_from_all_over_do_not_share_32_bytes() {
        let mut room = vec![0xffu8; 128];
        let mut letter = Letter::new(&mut room);
        letter.numbers(here(0, 12), [7, 8, 9]);
        for (at, number) in [(4096, 1), (4100, 2), (8192, 3)] {
            letter.apart();
            letter.numbers(here(at, 4), [number]);
        }
        assert_eq!(letter.parts(), [(here(0, 12), 0), (here(4096, 4), 32), (here(4100, 4), 64), (here(8192, 4), 96)]);
        assert_eq!([room[0], room[32], room[64], room[96]], [7, 1, 2, 3]);
    }

    #[test]
    #[should_panic(expected = "a letter of more than 16 bytes")]
    fn no_letter_is_longer_than_its_room() {
        Letter::new(&mut [0; 16]).put(here(0, 32));
    }

    #[test]
    #[should_panic(expected = "fewer numbers")]
    fn a_place_is_filled_whole() {
        Letter::new(&mut [0; 16]).numbers(here(0, 16), [1, 2, 3]);
    }
}
