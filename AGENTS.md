# For whoever works on this engine, person or model

The V100 Megaspeed Honeypot engine: PLI Labs' own serving engine for NVIDIA V100 cards, in Rust, with CUDA kernels. One engine runs all models. Read [docs/DESIGN.md](docs/DESIGN.md) before you change anything: it says how the parts fit and which seams are fixed.

## Commands

```sh
./build.sh OUT                                        # the program, OUT/release/honeypot
./build.sh OUT test                                   # all tests that need neither a card nor a model
./build.sh OUT clippy --workspace --all-targets -- -D warnings
./build.sh OUT run -q -p doors --bin doors-make -- "$PWD" --check    # C and Rust agree on every kernel's door
kernels/build.sh OUT/release/kernels                  # the kernels, for the V100 (sm_70)
```

[docs/testing.md](docs/testing.md) has the tests with a card or a packed model. After a change of a `kernels/<kind>/doors.def` run `doors-make` without `--check` and commit what it writes.

## Rules

- **Fail at once.** No retries, no second way, no longer time limit. A fault names card, place and reason.
- **What cannot be must not be writable.** A type for every number, sum types for states. What comes from outside is read once, at the edge, into a type that carries every promise.
- **The core is pure, input and output are thin.** The desk, a card's memory plan and the launch list of a round are functions that a test calls without a card.
- **No outside crates, no Python while it serves.** The driver and the kernel libraries are opened at run time.
- **A row's result never depends on its neighbours.** A kernel that breaks this is wrong, however fast.
- **Tests:** the expected value comes from outside the code: arithmetic, a specification, the published reference. A test fails first on something spoiled on purpose. "Could not look" is not "nothing found".
- **A faster kernel** gives the same bytes as the one it replaces, or an error that is no larger, and is faster in every lap on a V100, measured in neighbouring turns. An RTX 3090 shows whether a kernel is right, never how fast it is.
- **A kernel takes no memory from the card while it serves** and never stops the card: it reports through the card's fault word.
- **On a card:** look first who uses it, never end what you did not start, leave power and clocks to the owner of the machine.
- **Short and plain.** Names from daily English, whole sentences in comments, no history in comments. A comment says why, or what was MEASURED (hardware, date), never what the next line does. No switch that nobody uses. A file begins with `// SPDX-License-Identifier: Apache-2.0`.
- **Whose lines:** whatever comes from another project says in its head that it was adapted and changed, and stands in [README.md](README.md#credits), Credits, or in [CREDITS.md](CREDITS.md) in the same commit, with its copyright and licence. Text comes only from a state under a free licence, as the credits name it.

## Where to begin

| You want to | Read |
|---|---|
| add a model | `docs/DESIGN.md` "One engine runs all models", then `crates/muse` as the example |
| add or change a kernel | `docs/v100/kernels.md`, the kind's `doors.def`, its tests |
| understand a round | `docs/DESIGN.md` "A round", `crates/muse/src/round.rs` |
| change who is served when | `crates/desk`, pure and tested without a card |
| change what clients see | `docs/http.md`, `crates/web` |
