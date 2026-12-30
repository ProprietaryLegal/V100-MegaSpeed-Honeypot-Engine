# Check the Muse vision tower

Set `MODEL` to [Meta’s NVFP4 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) or to the [BF16 original](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), whichever encoder the pack holds, and `PHOTOS` to the directory containing scikit-learn’s sample `china.jpg`. The reference uses Python, NumPy, Pillow, PyTorch, safetensors and Transformers 5.27.1. Run from the repository root.

## Prepare the 16 × 16 grid on the CPU

```sh
v=kernels/vision/tests
./build.sh OUT build --release -p images --example probe
python3 "$v/reference.py" make "$MODEL" OUT/ref 256 --photos "$PHOTOS"
python3 "$v/compare.py" prepare OUT/ref/256
python3 "$v/reference.py" images "$MODEL" OUT/ref 256 --photos "$PHOTOS" --probe OUT/release/examples/probe
```

The last command compares all Rust patch samples with the checkpoint processor’s output. This prepares the [desk fixture](../../../crates/images/tests/README.md). For larger square grids use `1024` or `4096` throughout. The optional mixed case uses a second photograph, `flower.jpg`, plus page one of Jia et al., [Dissecting the NVIDIA Volta GPU Architecture](https://arxiv.org/abs/1804.06826). Supply that PDF at the path in `reference.py` and install `pdftoppm` for that case.

## Audit the pack and run one card

```sh
./build.sh OUT build --release -p pack
OUT/release/pack build "$MODEL" OUT/with 1 4 --pictures
./build.sh OUT build --release -p muse --example eyes
export VISION_FROM_IMAGES=1
OUT/release/examples/eyes OUT/with/rank0.hpk OUT/ref cpu 256
```

The CPU command audits the launch list. For the numerical check, [build the CUDA libraries](../../../docs/testing.md) in `OUT/kernels` and expose one idle device with `CUDA_VISIBLE_DEVICES`.

```sh
CUDA_DEVICE_MAX_CONNECTIONS=32 VISION_FROM_IMAGES=1 OUT/release/examples/eyes OUT/with/rank0.hpk OUT/ref OUT/kernels 256
python3 kernels/vision/tests/compare.py check OUT/ref/256
```

The comparison checks the picture vectors against Meta’s FP32 results and the inserted hidden rows against layer-zero normalization. The half-precision run is an independent control.

## Results

**MEASURED** on an RTX 3090, 300 W limit, 2026-12-28. One clean run per square, the mixed batch twice. Both copies of each of the three pictures in the mixed batch and its replay matched bit for bit. The largest pass allocated 4,032,823,296 bytes on the card including the real text table. Each of the ten deliberate corruptions failed comparison.

| Cell grid | Picture cosine | Weakest row | Largest error | Half control cosine | Half largest error |
|---|---:|---:|---:|---:|---:|
| 1×1 | .999955 | .999955 | .10749 | .999937 | .12311 |
| Photograph 4×6 | .999989 | .999830 | .33977 | .999749 | 1.57414 |
| Page 8×6 | .999927 | .998807 | .56893 | .999898 | .87940 |
| Strip 1×35 | .999998 | .999984 | .06275 | .999639 | 1.26074 |
| 16×16 | .999987 | .999517 | .25696 | .998934 | 5.69211 |
| 32×32 | .999972 | .996316 | .98399 | .996943 | 13.2224 |
| 64×64 | .999942 | .988219 | 3.24529 | .998074 | 13.7028 |

**The BF16 original's encoder, MEASURED** on a V100-SXM2-32GB, 200 W, memory at 1,053 MHz, 2026-12-30, one run. The launches of a picture took 114 ms for 16×16 cells and 475 ms for 32×32. Its half control strays further than the release's too. Each of the ten deliberate corruptions failed.

| Cell grid | Picture cosine | Weakest row | Largest error | Half control cosine | Half largest error |
|---|---:|---:|---:|---:|---:|
| 1×1 | .999932 | .999932 | .17550 | .999944 | .16825 |
| 16×16 | .999898 | .982956 | 1.19455 | .997321 | 6.90695 |
| 32×32 | .999871 | .974337 | 3.43419 | .996774 | 15.7241 |
