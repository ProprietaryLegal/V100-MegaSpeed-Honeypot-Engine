// SPDX-License-Identifier: Apache-2.0
use super::*;

// Pillow 13.0 encoded two rows of half-opaque red, opaque blue and transparent black.
const STRIPES: &[u8] = &[
    47, 2, 64, 0, 16, 23, 16, 243, 47, 32, 40, 242, 127, 52, 1, 65, 209, 117, 203, 5, 252, 66, 13,
    34, 250, 31,
];

#[test]
fn packed_palette() {
    let image = decode(STRIPES, Limits::default()).unwrap();
    assert_eq!((image.width, image.height), (3, 2));
    assert_eq!(
        image.rgb,
        [255, 127, 127, 0, 0, 255, 255, 255, 255].repeat(2)
    );
    for end in 0..STRIPES.len() {
        assert!(decode(&STRIPES[..end], Limits::default()).is_err());
    }
}

#[test]
fn alpha_filters() {
    // The last two gradient predictions clip at opposite ends of the byte range.
    let plane = [10, 210, 123, 250, 2, 251];
    for (kind, residuals) in [
        (0, plane),
        (4, [10, 200, 169, 240, 8, 249]),
        (8, [10, 200, 169, 240, 48, 128]),
        (12, [10, 200, 169, 240, 3, 251]),
    ] {
        let mut stream = vec![kind];
        stream.extend(residuals);
        assert_eq!(alpha(&stream, 3, 2).unwrap(), plane);
        assert!(alpha(&stream[..6], 3, 2).is_err());
    }
}

#[test]
fn compressed_alpha() {
    // Pillow 13.0, lossy WebP with the same 13-step opacity ramp on four rows.
    let data = [
        1, 103, 32, 16, 72, 218, 223, 123, 134, 136, 72, 45, 20, 66, 178, 66, 9, 188, 31, 75, 44,
        177, 196, 18, 75, 132, 33, 68, 244, 63, 82, 61, 123, 120, 2,
    ];
    let ramp: Vec<u8> = (0..13).collect();
    assert_eq!(alpha(&data, 13, 4).unwrap(), ramp.repeat(4));
    for end in 0..data.len() {
        assert!(alpha(&data[..end], 13, 4).is_err());
    }
}

#[test]
fn bad_control_fields() {
    let mut broken = STRIPES.to_vec();
    broken[4] |= 0x20;
    assert!(matches!(
        decode(&broken, Limits::default()),
        Err(Wrong("unknown VP8L version"))
    ));
    broken[4] = STRIPES[4];
    broken[5] = 0b101101; // Two consecutive subtract-green transforms.
    assert!(matches!(
        decode(&broken, Limits::default()),
        Err(Wrong("duplicate VP8L transform"))
    ));
    assert!(alpha(&[2, 0], 1, 1).is_err());
    assert!(alpha(&[0x20, 0], 1, 1).is_err());
}

#[test]
fn incomplete_sparse_map() {
    // One entropy block with constant green=red=255 selects group 65535.
    // No bytes follow for the 65,536 required groups.
    let data = [47, 0, 0, 0, 0, 132, 254, 247, 63, 250, 31];
    assert!(matches!(
        decode(&data, Limits::default()),
        Err(Wrong("short VP8L group list"))
    ));
}
