// SPDX-License-Identifier: Apache-2.0
// multiply/strips.cuh on the processor: up to sixteen rows times weights of twelve or eight bits, with every table just as large as docs/formats.md says. on_processor.py says what for.
//
// A group of 32 values here, there and everywhere is exact in FP32, but the groups are of such different size that their sums are rounded. So every bit that comes out also tells in which order
// they were added up: (g0 + g1) + (g2 + g3) in a phase, then phase upon phase.
#include "multiply/strips.cuh"

const char* cudaGetErrorString(cudaError_t) { return "an error that nobody expects on the processor"; }

namespace {
using namespace honeypot;
using card::Table;

struct Case {
  std::string name;
  int width, parts, strips;  // strips: of gate and up together
  bool w8, gated;
  int blocks;  // fewer than there are tasks: then a block takes another one after its first
};

uint16_t bits(float x) { return std::bit_cast<uint16_t>(static_cast<_Float16>(x)); }

// As docs/formats.md has them, and by nothing that the kernels use. `code` is for twelve bits what a product takes for a weight, and for eight bits the weight as a number of -127 to 127.
struct Weights {
  const Case c;
  std::vector<int16_t> number;  // eight significant bits and a sign
  std::vector<int8_t> power;    // of two: of a scale for 128 values of a column (eight bits), of the weight itself (twelve)
  Table<uint32_t> table;

  explicit Weights(const Case& c)
      : c(c), number(size_t(c.strips) * 8 * c.width), power(number.size()), table(size_t(c.strips) * 8 * c.width / 4 * (c.w8 ? 1 : 0) + size_t(c.strips) * (c.w8 ? c.width / 32 : 3 * c.width)) {
    card::all_of(c.strips, [&](int strip) {
      std::mt19937 dice(strip);
      for (int n = 8 * strip; n < 8 * strip + 8; ++n)
        for (int k = 0; k < c.width; ++k) {
          const size_t i = size_t(n) * c.width + k;
          number[i] = int(dice() % 255) - 127;
          power[i] = !c.w8 ? -int(dice() % 4) : k % 128 ? power[i - 1] : -int(dice() % 4);
        }
      c.w8 ? lay_eight(strip) : lay_twelve(strip);
    });
  }
  float at(int n, int k) const { return std::ldexp(float(number[size_t(n) * c.width + k]), power[size_t(n) * c.width + k] - 7); }

 private:
  int span() const { return c.width / c.parts; }

  void lay_twelve(int strip) {
    const int S = span();
    const auto rol = [](uint32_t x, int by) { return std::rotl(x, by); };
    for (int n = 8 * strip; n < 8 * strip + 8; ++n)
      for (int k = 0; k < c.width; k += 8) {
        const auto two = [&](int i) { return uint32_t(bits(at(n, k + i))) | uint32_t(bits(at(n, k + i + 1))) << 16; };
        const uint32_t A = two(0), B = two(2), C = two(4), D = two(6);
        const uint32_t word[3] = {(A & 0xa7e0a7e0) | rol(B & 0x1f581f58, 8), (C & 0xa7e0a7e0) | rol(D & 0x1f581f58, 8),
                                  (A & 0x18181818) | (B & 0xa0a0a0a0) | rol(C & 0x18181818, 30) | rol(D & 0xa0a0a0a0, 1)};
        const int part = k / S, inside = k % S, phase = part / 4, unit = inside / 32, lane = n % 4 + 4 * (part % 4) + 16 * (n % 8 / 4);
        for (int j = 0; j < 3; ++j) {
          const int w = 3 * (inside % 32 / 8) + j;
          table[4 * (32 * (3 * (size_t(S / 32) * (c.parts / 4 * strip + phase) + unit) + w / 4) + lane) + w % 4] = word[j];
        }
      }
  }
  void lay_eight(int strip) {
    const int S = span();
    auto* const code = reinterpret_cast<uint8_t*>(&table[size_t(strip) * (2 * c.width + c.width / 32)]);
    auto* const scale = reinterpret_cast<uint16_t*>(code + 8 * c.width);
    for (int n = 0; n < 8; ++n)
      for (int k = 0; k < c.width; ++k) {
        const size_t i = size_t(8 * strip + n) * c.width + k;
        const int part = k / S, inside = k % S, unit = part / 4 * (S / 32) + inside / 32, lane = n % 4 + 4 * (part % 4) + 16 * (n / 4);
        code[16 * (64 * unit + 32 * (inside % 32 / 16) + lane) + inside % 16] = number[i] + 128;
        scale[k / 128 * 8 + n] = bits(std::ldexp(1.f, power[i]));
      }
  }
};

struct Share {
  int all, number, many;
  int rows() const { return all; }
  int block() const { return number; }
  int blocks() const { return many; }
};

template <int Tall>
void program(strips::Product p, Share share, uint16_t* out, int columns) {
  auto& stage = card::shared<strips::Stage<Tall>>();
  share.number = blockIdx.x;
  strips::run<Tall>(p, stage, share, [] {}, [&](int row, int column, float2 v) {
    out[size_t(row) * columns + column] = bits(v.x), out[size_t(row) * columns + column + 1] = bits(v.y);
  });
}

bool played(const Weights& w, int rows, bool near) {
  const Case& c = w.c;
  card::doing = c.name + ", " + std::to_string(rows) + " rows" + (near ? ", two units ahead" : "");
  std::printf("plays   %s\n", card::doing.c_str());
  Table<uint16_t> input(size_t(rows) * c.width);
  std::vector<float> value(input.count);
  std::mt19937 dice(rows);
  const int S = c.width / c.parts;
  for (int row = 0; row < rows; ++row)
    for (int part = 0; part < c.parts; ++part) {
      const int size = int(dice() % 19) - 12;  // of a group: far smaller or larger than the next one
      for (int k = part * S; k < (part + 1) * S; ++k) value[size_t(row) * c.width + k] = std::ldexp(float(int(dice() % 7) - 3), size);
    }
  for (size_t i = 0; i < input.count; ++i) input[i] = bits(value[i]);

  const int columns = c.strips * 8 / (c.gated ? 2 : 1);
  Table<uint16_t> out(size_t(rows) * columns);
  for (uint16_t& x : out) x = 0x7e5a;  // not a number: a place that nobody writes shows
  strips::Product p{reinterpret_cast<const uint4*>(w.table.at), reinterpret_cast<const half*>(input.at), c.width, c.strips, uint16_t(S), uint16_t(strips::parting(S)),
                    c.gated ? strips::Output::Gated : strips::Output::Linear, c.w8, near, 0x1p-9f, 0x1p-8f};
  const int blocks = min(c.blocks, strips::tasks(p));
  const Share share{rows, 0, blocks};
  if (rows <= 8) card::launch(reinterpret_cast<const void*>(&program<1>), blocks, 256, 0, [&] { program<1>(p, share, out.at, columns); });
  else card::launch(reinterpret_cast<const void*>(&program<2>), blocks, 256, 0, [&] { program<2>(p, share, out.at, columns); });

  std::atomic<size_t> other = 0, matters = 0;
  card::all_of(columns, [&](int column) {
    const auto sum = [&](int n, int row) {
      float phases[4] = {}, group[4];
      for (int part = 0; part < c.parts; ++part) {
        double exact = 0;
        for (int k = part * S; k < (part + 1) * S; ++k) exact += double(w.at(n, k)) * value[size_t(row) * c.width + k];
        group[part % 4] = float(exact);
        if (group[part % 4] != exact) card::wrong("a group is not exact in FP32: this test has to choose other numbers");
        if (part % 4 == 3) phases[part / 4] = (group[0] + group[1]) + (group[2] + group[3]);
      }
      float all = phases[0], back = 0;
      for (int i = 1; i < c.parts / 4; ++i) all = all + phases[i];
      for (int i = c.parts / 4; i-- > 0;) back = back + phases[i];
      matters += all != back;
      return all;
    };
    for (int row = 0; row < rows; ++row) {
      float want = sum(column, row);
      if (c.gated) {
        const float gate = want * p.gate;
        want = gate / (1.f + expf(-gate)) * (sum(column + columns, row) * p.up);
      }
      other += out[size_t(row) * columns + column] != bits(want);
    }
  });
  if (!matters) card::wrong("no sum hangs on the order of its phases: this test has to choose other numbers");
  std::printf("%s   %s%s\n", other ? "WRONG" : "holds", card::doing.c_str(), other ? (": " + std::to_string(other) + " numbers are not the product").c_str() : "");
  return !other;
}
}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 1 << 12);
  const std::string only = argc > 1 ? argv[1] : "";
  // The widths of Muse on one, two and four cards, and two odd ones: one with an odd number of units, one with three phases of them. A few strips of each will do: a block that has no task, a last
  // block with fewer strips than warps, a block that takes a second and a third task.
  const std::vector<Case> cases = {
      {"attention, twelve bits", 6656, 16, 27, false, false, 2},
      {"O of two cards, twelve bits", 2048, 16, 24, false, false, 160},
      {"O of four cards, twelve bits", 1024, 16, 17, false, false, 1},
      {"gate and up, twelve bits", 6656, 16, 22, false, true, 2},
      {"down of two cards, twelve bits", 9984, 12, 9, false, false, 160},
      {"down of four cards, twelve bits", 4992, 12, 20, false, false, 2},
      {"three phases of odd length, twelve bits", 1152, 12, 33, false, false, 2},
      {"gate and up, eight bits", 6656, 16, 22, true, true, 2},
      {"gate and up in one block, eight bits", 6656, 16, 26, true, true, 1},
      {"down of two cards, eight bits", 9984, 12, 17, true, false, 2},
      {"down of four cards, eight bits", 4992, 12, 25, true, false, 1},
      {"three phases of odd length, eight bits", 1152, 12, 33, true, false, 2},
  };
  int held = 0, failed = 0;
  for (const Case& c : cases) {
    std::unique_ptr<Weights> w;
    for (int rows : {1, 3, 8, 9, 16})
      for (bool near : {false, true}) {
        if ((c.name + ", " + std::to_string(rows) + " rows" + (near ? ", two units ahead" : "")).find(only) == std::string::npos) continue;
        if (!w) w = std::make_unique<Weights>(c);
        ++(played(*w, rows, near) ? held : failed);
      }
  }
  for (const void* program : card::launched) std::printf("played  %s\n", card::name_of(program).c_str());
  std::printf("%s, %d cases, %d failed\n", failed ? "NOT all held" : held ? "all held" : "nothing was played", held + failed, failed);
  return failed || !held;
}
