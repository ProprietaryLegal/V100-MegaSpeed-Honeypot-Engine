// SPDX-License-Identifier: Apache-2.0
//! Qwen4 stills. A cell is four 16 by 16 patches, in reading order.
//! Keep the RGB bytes once. The projection repeats each plane for two frames.
use crate::resize::{Filter, Precision, resize};
use crate::{Picture, Wrong};

pub struct Input {
    pub rows: usize,
    pub columns: usize,
    pub patches: Vec<[u8; 768]>,
}

fn grid(height: usize, width: usize) -> Result<[usize; 2], Wrong> {
    if height.min(width) == 0 || height.max(width) > 200 * height.min(width) {
        return Err(Wrong("Qwen4 picture aspect ratio exceeds 200"));
    }
    let size = [height as f64, width as f64];
    let mut cells = size.map(|x| (x / 32.).round_ties_even() as usize);
    let area = (width * height) as f64;
    // The maker's minimum and the public V100 server's maximum, in merged cells.
    match cells[0] * cells[1] {
        0..64 => {
            let scale = (65536. / area).sqrt();
            cells = size.map(|x| (x * scale / 32.).ceil() as usize);
        }
        4097.. => {
            let scale = (area / 4194304.).sqrt();
            cells = size.map(|x| ((x / scale / 32.).floor() as usize).max(1));
        }
        _ => (),
    }
    Ok(cells)
}

pub fn prepare(pic: &Picture) -> Result<Input, Wrong> {
    let [rows, columns] = grid(pic.height(), pic.width())?;
    let pic = resize(pic, columns * 32, rows * 32, Filter::Bicubic, Precision::Torch)?;
    let mut patches = Vec::with_capacity(rows * columns * 4);
    for y in 0..rows {
        for x in 0..columns {
            for dy in [0, 16] {
                for dx in [0, 16] {
                    let mut patch = [0; 768];
                    for line in 0..16 {
                        let start = 3 * ((32 * y + dy + line) * pic.width() + 32 * x + dx);
                        for (i, pixel) in pic.rgb()[start..start + 48].as_chunks::<3>().0.iter().enumerate() {
                            for c in 0..3 {
                                patch[c * 256 + line * 16 + i] = pixel[c];
                            }
                        }
                    }
                    patches.push(patch);
                }
            }
        }
    }
    Ok(Input { rows, columns, patches })
}

#[cfg(test)]
mod tests {
    use super::grid;

    #[test]
    fn edges() {
        assert_eq!(grid(1, 1).unwrap(), [8, 8]);
        assert_eq!(grid(272, 304).unwrap(), [8, 10]);
        assert_eq!(grid(4096, 4096).unwrap(), [64, 64]);
        assert_eq!(grid(4096, 1024).unwrap(), [128, 32]);
        assert!(grid(1, 201).is_err());
    }
}
