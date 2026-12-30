# Muse Glimmer 1.5 still pictures

**One prompt row per 28×28 cell.** Meta’s checkpoint and Transformers 5.27.1 define the result. Count each referenced picture once, in full, even for a slice. C = 1…4,096 cells, P = 4C patches, D = 1536.

1. **Patches.** Take `images::muse::prepare` rows, columns and [P,2,3,14,14] planar RGB. Visit 32×32 patch windows in raster order, then patches in raster order without padding. Verify identical frames and exact (2b−255)/255 for byte b. Send [P,588] bytes once. Repeat the signed numerators as FP16, multiply by [D,1176]ᵀ and divide the FP32 sum by 255.
2. **Positions.** For H×W patches Meta interpolates on **[1,W,H]**. For original raster index i use row i div H and column i mod H. Sample [32,32,D] at (index+½)×32/size−½ per axis. Sum four bilinear taps, zero outside. Add to patches and apply ln_pre. All LayerNorms use population variance, ε=1e−5, learned scale and bias.
3. **Blocks 1…50.** LayerNorm → biased Q,K,V [P,3,16,96]. Rotate Q and K pairs (j,j+48) by (column+1)×10000^(−j/24) for j=0…23, then use (row+1) and j−24 for j=24…47. Use original patch coordinates. Compute noncausal softmax(QKᵀ/√96)V within each picture in blocks 4,8,…,48 **and 50**, otherwise within each window. Biased D→D, add residual. LayerNorm → biased D→8960 → GELU → biased 8960→D, add residual.
4. **Cells.** ln_post, then gather each raster cell’s four patches in reading order inside each channel. Bias-free [C,6144] → 4096 → GELU → 4096 → GELU → 6656. Weightless RMS norm with ε=1e−5 via `norm.rms` with ones.
5. **Prompt.** Insert `Eyes::steps(pass)` immediately after `norm.first`. Replace only 200092 rows in `past`, then redo layer zero’s Gemma RMS norm into `hidden`. Leave 200080, 200081 and draft input alone. Include (200092, picture digest, raster cell ordinal) in desk lookup, save and restore. Share only identical prefixes. See the [caller and checks](../kernels/vision/tests/README.md).

**Pack.** `--pictures` appends the encoder to every rank. From the NVFP4 release that is 859 entries, 2,854,507,520 bytes before padding. Default packs stay byte-identical. Of 1,159 source tensors, 250 MXFP8 matrices (Q,K,V,O,down) use E4M3FN × 2^(weight_scale_inv−127), one E8M0 byte per 32 inputs. Expand to row-major FP16. Keep 50 up matrices in [QPN2](formats.md), low E2M1 nibble first in source, E4M3FN per 16 and one FP32 global scale. BF16 remainder becomes FP16. From the original's 809 BF16 tensors it is 809 entries, all row-major FP16, 3,843,691,520 bytes before padding, and up runs through `vision.dense` without a bias, which GELU adds.

**Rounding.** FP32 sums, interpolation, normalization math, softmax, residual stream and projections into it. Round QKV, normalized block inputs, rotated Q/K, local exponential weights, attention outputs, up and adapter outputs, final projection, RMS results and GELUs to FP16 nearest even. Add up bias after `multiply.tall_plain` rounds. GELU is x(1+erf(x/√2))/2.

**ESTIMATE, one V100 SXM2, squares.** Multiply FLOPs = 2P[kD + 50(4D² + 2D×8960)] + 2C×4096×16896 + 4DP[37 min(P,1024) + 13P]. k = 1176. Times assume 40 TFLOP/s sustained. [Peak](v100/architecture.md) is 125. Excludes preprocessing, weights and text.

| Cells | Scratch MiB | Estimated ms | Peak floor ms |
|---:|---:|---:|---:|
| 256 | 26.92 | 103.7 | 33.2 |
| 1,024 | 107.66 | 439.7 | 140.7 |
| 4,096 | 294.60 | 2161.0 | 691.5 |

**MEASURED check**, RTX 3090, 300 W limit, 2026-12-28, one run per square. The PTX tests finished in 362 / 1,331 / 5,772 ms. [Errors against Meta](../kernels/vision/tests/README.md#results) include the weakest cell.
