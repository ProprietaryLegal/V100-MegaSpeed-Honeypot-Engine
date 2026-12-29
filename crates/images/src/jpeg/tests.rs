// SPDX-License-Identifier: Apache-2.0
use super::*;

// Two grey blocks with their own predictors (T.81 B.2, B.4, F.1).
// DC category 1, AC end of block. Quantize DC by 8, so ±1 becomes 128±1.
fn pair() -> Vec<u8> {
    let mut jpeg = vec![255, 216, 255, 219, 0, 67, 0];
    jpeg.extend([8; 64]);
    jpeg.extend([255, 192, 0, 11, 8, 0, 8, 0, 16, 1, 1, 17, 0]);
    jpeg.extend([255, 196, 0, 38]);
    for (id, value) in [(0, 1), (16, 0)] {
        jpeg.extend([id, 1]);
        jpeg.extend([0; 15]);
        jpeg.push(value);
    }
    jpeg.extend([255, 221, 0, 4, 0, 1]);
    jpeg.extend([255, 218, 0, 8, 1, 1, 0, 0, 63, 0]);
    jpeg.extend([0b01011111, 255, 208, 0b00011111, 255, 217]);
    jpeg
}

#[test]
fn restart_resets_dc() {
    let data = pair();
    let picture = decode(&data, Limits::default()).unwrap();
    let row: Vec<_> = [129; 24].into_iter().chain([127; 24]).collect();
    assert_eq!(picture.rgb, row.repeat(8));
}

#[test]
fn damaged_restart_or_short_stream() {
    let mut data = pair();
    for cut in 0..data.len() {
        assert!(
            decode(&data[..cut], Limits::default()).is_err(),
            "cut at {cut}"
        );
    }
    let rst = data.len() - 4;
    data[rst] = 209;
    assert!(decode(&data, Limits::default()).is_err());
}

// T.81 Table B.3 limits baseline scans to Huffman destinations 0 and 1.
#[test]
fn baseline_rejects_extended_destinations() {
    let mut data = pair();
    let table = data.windows(2).position(|p| p == [255, 196]).unwrap();
    let scan = data.windows(2).position(|p| p == [255, 218]).unwrap();
    data[table + 4] = 2;
    data[table + 22] = 18;
    data[scan + 6] = 0x22;
    assert!(decode(&data, Limits::default()).is_err());
    let frame = data.windows(2).position(|p| p == [255, 192]).unwrap();
    data[frame + 1] = 193;
    assert!(decode(&data, Limits::default()).is_ok());
}

// T.81 G.1. The first AC band sends +2 at horizontal frequency one,
// then an EOB. The next band sends an EOB and a +1 correction.
fn progressive() -> Vec<u8> {
    let mut data = vec![255, 216, 255, 219, 0, 67, 0];
    data.extend([8; 64]);
    data.extend([255, 194, 0, 11, 8, 0, 8, 0, 8, 1, 1, 17, 0]);
    data.extend([255, 196, 0, 39, 0, 1]);
    data.extend([0; 15]);
    data.extend([0, 16, 1, 1]);
    data.extend([0; 14]);
    data.extend([1, 0]);
    data.extend([255, 218, 0, 8, 1, 1, 0, 0, 0, 0, 0b01111111]);
    data.extend([255, 218, 0, 8, 1, 1, 0, 1, 63, 1, 0b01101111]);
    data.extend([255, 218, 0, 8, 1, 1, 0, 1, 63, 0x10, 0b10111111]);
    data.extend([255, 217]);
    data
}

#[test]
fn progressive_correction_after_end_of_band() {
    let mut data = progressive();
    let p = decode(&data, Limits::default()).unwrap();
    // 128 + round(3 sqrt(2) cos((2x+1) pi/16)), A.6.2.
    let row = [132, 132, 130, 129, 127, 126, 124, 124].map(|v| [v; 3]);
    assert_eq!(p.rgb, row.as_flattened().repeat(8));
    let shift = data.len() - 4;
    data[shift] = 0x21;
    assert!(decode(&data, Limits::default()).is_err());
}
