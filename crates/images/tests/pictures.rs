// SPDX-License-Identifier: Apache-2.0
use images::{Filter, Limits, Picture, Wrong, decode, muse, scale};

// Pillow 13.0.0. Two pixels, first one quarter opaque in PNG.
// Second frame of the GIF is red and has a local palette.
const PNG: &[u8] = &[
    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 2, 0, 0, 0, 1, 8, 6, 0,
    0, 0, 244, 34, 127, 138, 0, 0, 0, 17, 73, 68, 65, 84, 120, 156, 99, 112, 47, 56, 238, 192, 153,
    204, 240, 31, 0, 13, 135, 3, 42, 231, 84, 248, 62, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96,
    130,
];
const GIF: &[u8] = &[
    71, 73, 70, 56, 55, 97, 2, 0, 1, 0, 129, 0, 0, 9, 99, 0, 71, 112, 199, 0, 0, 0, 0, 0, 0, 44, 0,
    0, 0, 0, 2, 0, 1, 0, 0, 8, 5, 0, 3, 0, 8, 8, 0, 33, 249, 4, 1, 0, 0, 1, 0, 44, 0, 0, 0, 0, 2,
    0, 1, 0, 129, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 5, 0, 1, 0, 8, 8, 0, 59,
];

#[test]
fn white_and_first_frame() {
    assert_eq!(
        decode(PNG, Limits::default()).unwrap().rgb(),
        [209, 219, 241, 9, 99, 0]
    );
    assert_eq!(
        decode(GIF, Limits::default()).unwrap().rgb(),
        [71, 112, 199, 9, 99, 0]
    );
}

#[test]
fn check_limits_before_body() {
    for (file, header) in [(PNG, 33), (GIF, 13)] {
        assert_eq!(
            decode(
                &file[..header],
                Limits {
                    max_pixels: 1,
                    ..Limits::default()
                }
            ),
            Err(Wrong("image exceeds pixel budget"))
        );
        for i in 0..file.len() {
            assert!(decode(&file[..i], Limits::default()).is_err())
        }
    }
    let mut bad = PNG.to_vec();
    bad[46] ^= 1;
    assert_eq!(
        decode(&bad, Limits::default()),
        Err(Wrong("PNG checksum mismatch"))
    );
}

// Pillow resized the ramp from 3x5 to 4x2, reducing height first.
#[test]
fn resize_and_round() {
    let data = (0..15)
        .flat_map(|i| [17 * i, 255 - 17 * i, 255 * (i % 2)])
        .collect();
    let image = Picture::new(3, 5, data).unwrap();
    for (method, expected) in [
        (
            Filter::Lanczos,
            [
                40, 215, 113, 49, 206, 133, 67, 188, 133, 76, 179, 113, 162, 93, 113, 171, 84, 133,
                189, 66, 133, 198, 57, 113,
            ],
        ),
        (
            Filter::Bilinear,
            [
                51, 204, 116, 62, 193, 130, 74, 181, 130, 85, 170, 116, 153, 102, 116, 164, 91,
                130, 176, 79, 130, 187, 68, 116,
            ],
        ),
        (
            Filter::Bicubic,
            [
                43, 212, 111, 53, 202, 133, 69, 186, 133, 79, 176, 111, 159, 96, 111, 169, 86, 133,
                185, 70, 133, 195, 60, 111,
            ],
        ),
    ] {
        assert_eq!(scale(&image, 4, 2, method).unwrap().rgb(), expected)
    }
}

#[test]
fn tower_moves_partial_window_after_full_window() {
    assert_eq!(muse::cells(512, 384), Ok((19, 14)));
    assert_eq!(muse::cells(4000, 4000), Ok((64, 64)));
    assert!(muse::cells(1, 1 << 20).is_err());
    let image = Picture::new(476, 28, [0, 255, 0].repeat(476 * 28)).unwrap();
    let input = muse::prepare(&image).unwrap();
    assert_eq!(input.windows, [0, 64, 68]);
    assert_eq!(input.inverse[32], 64);
    assert_eq!(input.positions[32], [1, 2]);
    assert_eq!(input.positions[64], [33, 1]);
    let patch = &input.patches[64];
    assert_eq!(patch[0], -1.);
    assert_eq!(patch[196], 1.);
    assert_eq!(patch[588 + 196], 1.);
    assert_eq!(input.words[0], 200080);
    assert_eq!(input.words[1..18], [200092; 17]);
    assert_eq!(input.words[18], 200081);
}
