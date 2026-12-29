# Pictures before admission

Pass the bytes in `text::Part::Picture` to `images::decode(bytes, limits)`. A
`Picture` has width, height and tightly packed RGB8, top row first. Errors
carry a reason in `Wrong`. Do this work once on the host before scheduling.
The crate uses only safe Rust and the standard library.

* `Limits::default()` admits 64 MiB of file data, 32 million pixels and
  32,768 pixels per side. Set smaller limits at admission. Hard ceilings are
  2²⁶ pixels and 2²⁰ per side. Budget working memory separately. A
  progressive JPEG can hold four bytes per coefficient per component.
* PNG supports all standard sample depths, Adam7, palettes and transparency.
  Gamma is ignored. As in Pillow RGB conversion, 16-bit grey clips at 255
  and 16-bit colour uses the high byte. JPEG handles 8-bit Huffman DCT,
  sequential and progressive, grey, 4:4:4, 4:2:2, 4:2:0, restart markers,
  Adobe CMYK and YCCK. Integer inverse DCT and centred chroma interpolation
  are the rounding-sensitive steps. WebP accepts still VP8, VP8L and ALPH.
  GIF displays the first frame. EXIF orientation is applied and alpha
  composited over white.
* `images::scale(&picture, width, height, filter)` matches Pillow 13 RGB
  bilinear, bicubic and Lanczos, including which axis rounds first.

## Muse Glimmer

`images::muse::cells(width, height)` returns columns and rows. Each cell is
28 × 28 pixels. The closest aspect among the floor and ceiling pairs wins,
with CPython 3.13 tie order. Reject grids that cannot fit 4,096 cells.

`images::muse::prepare(&picture)` uses the CPU torchvision Lanczos precision
for each axis. It returns two identical 14 × 14 RGB frames per patch,
channel first, normalized as `(byte - 127.5) / 127.5`. Patches run across each
32 × 32 patch window first. Positions are one-based [column, row]. Window
offsets include both ends. `inverse[raster]` gives the tower index for the
later merge. Prompt words are 200080, one 200092 per cell, then 200081.

## Verification

MEASURED on one processor core, 2026-12-28, release,
15 runs after one warm-up. In-memory decode medians were 130.17 ms for a
4000 × 3000 JPEG and 20.94 ms for a 1920 × 1080 PNG.

`./build.sh OUT test -p images` needs
no card. The independent comparisons in `crates/images/tests/check.py` use
Pillow and Transformers 5.27.1. Supply [lake.jpg](https://images.unsplash.com/photo-1470770841072-f978cf4d019e),
[land.jpg](https://images.unsplash.com/photo-1500530855697-b586d89ba3ee) and
[PngSuite](https://github.com/lunapaint/pngsuite/tree/8cd768d) under `pngsuite/`.
The `make` group also reads the Nsight Systems screenshot named in the script. See the [picture tests](../crates/images/tests/README.md).
