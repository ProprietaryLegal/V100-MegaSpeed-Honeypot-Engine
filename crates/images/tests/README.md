# Muse picture requests

Run `./build.sh OUT test -p images` to exercise the decoders and preprocessing on the CPU. For a real photo, follow the [tower checks](../../../kernels/vision/tests/README.md) to prepare `OUT/ref/256` from Meta’s checkpoint. Run the desk test with that directory.

```sh
HONEYPOT_PICTURE="$PWD/OUT/ref/256" ./build.sh OUT test -p desk --lib staged_picture
```

The desk uses a digest of the grid and patch samples to identify a picture. The test moves the first patch to the end of a real photo. A cached prompt can resume only through its last matching cell.

The optional `stream.py` integration test needs a running picture model and the mixed photo, page and strip inputs. It checks both HTTP protocols, follow-up questions and reuse after a restart. The page comes from Jia et al., *Dissecting the NVIDIA Volta GPU Architecture* (arXiv 1804.06826), page 1. The source PDF is separate from the repository.
