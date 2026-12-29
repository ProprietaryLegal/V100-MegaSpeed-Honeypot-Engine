// SPDX-License-Identifier: Apache-2.0
//! The law of Muse's group scales (docs/formats.md), which its kernels count on: a scale is a positive normal number of E4M3, or 0 over sixteen codes of 0. A
//! checkpoint or a pack that breaks it is refused, never mended.
use crate::write::parallel;
use crate::{Pack, Weight, invalid, muse};
use std::io::Result;

/// So many scales are looked at in one go; their codes are eight times as many bytes.
const SPAN: usize = 1 << 17;

/// Whether the law binds a weight of this family. Qwen4 has scales below the smallest normal number, and kernels that read them as they are.
pub(crate) fn binds(family: &str, weight: &Weight) -> bool {
    family == muse::FAMILY && weight.layout.is_group_scales()
}

/// Holds the scales of a weight, from its scale `first` on, against the law. `codes` fills what it is given with the codes of the groups from one on, eight bytes
/// each; it is asked only where a scale is 0.
pub(crate) fn check(name: &str, first: usize, scales: &[u8], mut codes: impl FnMut(usize, &mut [u8]) -> Result<()>) -> Result<()> {
    let refuse = |i: usize, why: &str| Err(invalid(format!("{name}: group scale {} is {:#04x}, {why}; see docs/formats.md", first + i, scales[i])));
    if let Some(i) = scales.iter().position(|scale| !matches!(scale, 0 | 0x08..=0x7e)) {
        return refuse(i, match scales[i] {
            0x80.. => "negative",
            0x7f => "no number",
            _ => "below the smallest normal number",
        });
    }
    let mut room = Vec::new();
    for (k, some) in scales.chunks(SPAN).enumerate().filter(|(_, some)| some.contains(&0)) {
        room.clear();
        room.resize(8 * some.len(), 0);
        codes(first + k * SPAN, &mut room)?;
        let zero = |group: &[u8; 8]| u64::from_le_bytes(*group) & 0x7777_7777_7777_7777 == 0; // the eighth bit of a code is its sign
        if let Some(i) = some.iter().zip(room.as_chunks::<8>().0).position(|(&scale, group)| scale == 0 && !zero(group)) {
            return refuse(k * SPAN + i, "over codes that are not 0");
        }
    }
    Ok(())
}

impl Pack {
    /// Holds every group scale that the law binds against it.
    pub fn check_scales(&self, readers: usize) -> Result<()> {
        let mut jobs = Vec::new();
        for scales in self.head().tensors.iter().filter(|t| binds(&self.head().family, t)) {
            let codes = self.head().weight(scales.name.strip_suffix("_scale").expect("the head pairs them"))?;
            jobs.extend((0..scales.bytes).step_by(SPAN).map(|at| (scales, codes, at)));
        }
        parallel(readers, jobs.len(), |job, _: &mut ()| {
            let (scales, codes, at) = jobs[job];
            let mut here = vec![0; SPAN.min(scales.bytes - at)];
            self.read_at(scales.offset + at, &mut here)?;
            check(&scales.name, at, &here, |group, to| self.read_at(codes.offset + 8 * group, to))
        })
        .map(drop)
    }
}

#[cfg(test)]
mod tests {
    use super::check;

    /// The number that a byte is in E4M3: a sign, four bits of exponent less 7, three of mantissa; no hidden one below exponent 1, and 0x7f is no number.
    fn e4m3(byte: u8) -> f64 {
        let (exponent, mantissa) = (i32::from(byte >> 3 & 15), f64::from(byte & 7) / 8.0);
        let size = if byte & 0x7f == 0x7f { f64::NAN } else if exponent == 0 { mantissa * 2f64.powi(-6) } else { (1.0 + mantissa) * 2f64.powi(exponent - 7) };
        if byte & 0x80 != 0 { -size } else { size }
    }

    #[test]
    fn which_bytes_are_scales() {
        assert_eq!((e4m3(0x7e), e4m3(0x38), e4m3(0x08), e4m3(0x01)), (448.0, 1.0, 0.015625, 0.001953125));
        for byte in 0..=u8::MAX {
            let lawful = byte == 0 || (e4m3(byte) >= 0.015625 && byte != 0x80);
            let said = check("a", 7, &[0x40, byte], |_, codes| {
                codes.fill(0);
                Ok(())
            });
            assert_eq!(said.is_ok(), lawful, "{byte:#x} is {}", e4m3(byte));
            assert!(lawful || said.unwrap_err().to_string().starts_with(&format!("a: group scale 8 is {byte:#04x}, ")));
        }
    }

    #[test]
    fn a_scale_of_zero_stands_over_codes_of_zero() {
        let look = |scales: &[u8], codes: &[[u8; 8]]| {
            check("a", 100, scales, |first, to| {
                assert_eq!((first, to.len()), (100, 8 * scales.len()));
                to.copy_from_slice(codes.as_flattened());
                Ok(())
            })
        };
        let (none, minus, one) = ([0; 8], [0x88; 8], [0, 0, 0, 0, 0, 0x10, 0, 0]);
        look(&[0, 0, 0x30], &[none, minus, one]).unwrap(); // 0 and -0 are both 0
        let why = look(&[0x30, 0, 0], &[one, none, one]).unwrap_err().to_string();
        assert_eq!(why, "a: group scale 102 is 0x00, over codes that are not 0; see docs/formats.md");
        check("a", 0, &[0x30], |_, _| panic!("nobody needs the codes")).unwrap();
    }
}
