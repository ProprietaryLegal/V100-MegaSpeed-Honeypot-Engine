// SPDX-License-Identifier: Apache-2.0
// The doors multiply_plain, multiply_split and multiply_silu on the processor: on_processor.py says what for. The numbers are chosen so that every sum is exact in FP32, so what comes out has to be the
// plain product, rounded once to a half.
#include "multiply/crew.cu"

const char* cudaGetErrorString(cudaError_t) { return "an error that nobody expects on the processor"; }

namespace {

using card::Table;

enum class Door { Plain, Split, Silu };

struct Case {
  std::string name;
  Door door;
  int columns, kv, width, parts;  // columns: of Q, or of the gate, or all
  int told;                       // up to so many rows the scales may not be read if there are bases (doors.def)
  std::vector<int> rows;

  int all() const { return door == Door::Plain ? columns : door == Door::Split ? 2 * (columns + kv) : 2 * columns; }
};

constexpr int Lanes = 32, Group = 16;
// docs/formats.md, "Panels": the lane that has a column of a panel, and the place of a value in its word.
constexpr int lane_of(int column) { return (column & 3) + (column >> 3) * 4 + (column >> 2 & 1) * 16; }
constexpr int place_of(int value) { return 4 * (value % 2 * 4 + value / 2); }
constexpr int Halves[8] = {0, 1, 2, 3, 4, 6, 8, 12};  // a code's size, in halves
constexpr uint32_t Words[8] = {0x9e3779b1u, 0x85ebca77u, 0xc2b2ae3du, 0x27d4eb2fu, 0x165667b1u, 0xd6e8feb9u, 0xa0761d65u, 0xe7037ed1u};
// A scale from 0x30 on, in sixteenths: 0x38 is 1.
constexpr int sixteenths(int scale) { return (8 + (scale & 7)) << ((scale >> 3) - 6); }

struct Matrix4 {
  const int columns, width;
  Table<uint2> codes;
  Table<uint8_t> scales, bases;

  // Codes by chance, a base by chance for every column, and the scales that both tell (docs/formats.md, "Bases").
  Matrix4(int columns, int width) : columns(columns), width(width), codes(size_t(columns) * width / Group), scales(codes.count), bases(columns) {
    card::all_of(columns / Lanes, [&](int panel) {
      std::mt19937 dice(panel);
      const int groups = width / Group;
      for (int lane = 0; lane < Lanes; ++lane) {
        const int base = 0x30 + dice() % 17;
        bases[size_t(panel) * Lanes + lane] = base;
        const auto at = [&](int g) { return (size_t(panel) * groups + g) * Lanes + lane; };
        for (int four = 0; four < groups; four += 4) {
          uint32_t mix = 0;
          for (int g = 0; g < 4; ++g) {
            const uint2 pair = make_uint2(dice(), dice());
            codes[at(four + g)] = pair;
            mix += pair.x * Words[2 * g] + pair.y * Words[2 * g + 1];
          }
          for (int g = 0; g < 4; ++g) scales[at(four + g)] = base + (mix >> (28 - 4 * g) & 15);
        }
      }
    });
  }

  // A column in thirty-seconds.
  UNWATCHED void column(int which, int16_t* to) const {
    const int groups = width / Group;
    const size_t first = size_t(which / Lanes) * groups * Lanes + lane_of(which % Lanes);
    for (int g = 0; g < groups; ++g) {
      const uint2 pair = codes.at[first + g * Lanes];
      const int by = sixteenths(scales.at[first + g * Lanes]);
      for (int v = 0; v < Group; ++v) {
        const uint32_t code = (v < 8 ? pair.x : pair.y) >> place_of(v % 8) & 15;
        to[g * Group + v] = (code & 8 ? -1 : 1) * Halves[code & 7] * by;
      }
    }
  }
};

UNWATCHED int32_t product(const int16_t* a, const int16_t* b, int n) {
  int32_t sum = 0;
  for (int i = 0; i < n; ++i) sum += int32_t(a[i]) * b[i];
  return sum;
}
uint16_t bits(float x) { return std::bit_cast<uint16_t>(static_cast<_Float16>(x)); }
constexpr float Scale[4] = {0x1p-9f, 0x1p-10f, 0x1p-8f, 0x1p-11f};  // of Q, gate, K, V

// What stands in `row` of the four outputs, one behind the other.
struct Out {
  std::vector<std::unique_ptr<Table<uint16_t>>> tables;
  std::vector<int> columns;
  void add(int rows, int wide) {
    tables.push_back(std::make_unique<Table<uint16_t>>(size_t(rows) * wide)), columns.push_back(wide);
    for (uint16_t& x : *tables.back()) x = 0x7e5a;  // not a number: a place that nobody writes shows
  }
  void* at(int i) const { return tables[i]->at; }
};

bool played(const Case& c, Matrix4& m, int rows, bool based) {
  card::doing = c.name + ", " + std::to_string(rows) + " rows, " + (based ? "bases" : "scales");
  std::printf("plays   %s\n", card::doing.c_str());
  Table<uint16_t> input(size_t(rows) * c.width);
  std::vector<int16_t> whole(input.count);  // the same as whole numbers
  std::mt19937 dice(rows);
  for (size_t i = 0; i < input.count; ++i) whole[i] = int(dice() % 5) - 2, input[i] = bits(whole[i]);
  const int all = c.all(), eights = card::up(rows, 8);
  std::unique_ptr<Table<float>> sums;
  std::unique_ptr<Table<uint32_t>> met;
  if (c.parts > 1) {
    sums = std::make_unique<Table<float>>(card::up(all, 64) * c.parts * eights), met = std::make_unique<Table<uint32_t>>(size_t(eights) / 8 * (card::up(all, 64) / 64));
    std::fill(met->begin(), met->end(), 0);
  }
  Out out;
  const bool shut = based && rows <= c.told;
  if (shut) m.scales.shut();
  int32_t said;
  const auto shared = [&](auto& d) {
    d.rows = rows, d.width = c.width, d.columns = c.columns, d.parts = c.parts, d.codes = m.codes.at, d.scales = m.scales.at, d.bases = based ? m.bases.at : nullptr, d.input = input.at;
    d.sums = sums ? sums->at : nullptr, d.met = met ? met->at : nullptr;
  };
  if (c.door == Door::Plain) {
    out.add(rows, c.columns);
    multiply_plain_t d{};
    shared(d), d.scale = Scale[0], d.output = out.at(0);
    said = multiply_plain(&d, nullptr);
  } else if (c.door == Door::Split) {
    for (int wide : {c.columns, c.columns, c.kv, c.kv}) out.add(rows, wide);
    multiply_split_t d{};
    shared(d), d.kv_columns = c.kv, d.q = out.at(0), d.gate = out.at(1), d.k = out.at(2), d.v = out.at(3);
    std::copy(Scale, Scale + 4, d.scale);
    said = multiply_split(&d, nullptr);
  } else {
    out.add(rows, c.columns);
    multiply_silu_t d{};
    shared(d), d.output = out.at(0);
    std::copy(Scale, Scale + 2, d.scale);
    said = multiply_silu(&d, nullptr);
  }
  if (shut) m.scales.open();
  if (said) card::wrong("the door refuses: %s", why);
  if (met && std::any_of(met->begin(), met->end(), [](uint32_t x) { return x; })) card::wrong("met is not left zero");

  std::atomic<size_t> other = 0;
  const auto sum = [&](const int16_t* column, int row) { return float(product(column, &whole[size_t(row) * c.width], c.width)) / 32; };
  const auto differs = [&](uint16_t got, float want) { other += got != bits(want); };
  if (c.door == Door::Silu)
    card::all_of(c.columns / Lanes, [&](int panel) {
      std::vector<int16_t> gate(c.width), upper(c.width);
      for (int column = panel * Lanes; column < (panel + 1) * Lanes; ++column) {
        m.column(column, gate.data()), m.column(column + c.columns, upper.data());
        for (int row = 0; row < rows; ++row) {
          const float x = sum(gate.data(), row) * Scale[0];
          differs((*out.tables[0])[size_t(row) * c.columns + column], x / (1.f + expf(-x)) * (sum(upper.data(), row) * Scale[1]));
        }
      }
    });
  else
    for (int part = 0, from = 0; part < int(out.tables.size()); from += out.columns[part++])
      card::all_of(out.columns[part] / Lanes, [&](int panel) {
        std::vector<int16_t> values(c.width);
        for (int column = panel * Lanes; column < (panel + 1) * Lanes; ++column) {
          m.column(from + column, values.data());
          for (int row = 0; row < rows; ++row) differs((*out.tables[part])[size_t(row) * out.columns[part] + column], sum(values.data(), row) * Scale[part]);
        }
      });
  std::printf("%s   %s%s\n", other ? "WRONG" : "holds", card::doing.c_str(), other ? (": " + std::to_string(other) + " numbers are not the product").c_str() : shut ? ", the scales shut away" : "");
  return !other;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 1 << 12);
  const std::string only = argc > 1 ? argv[1] : "";
  // Muse and its drafter as one, two and four cards have them, in as many parts as crates/layers/src/pieces.rs cuts them. Beside the numbers of rows that bases.py asks for stand the last of every eight
  // and the first of the next: there a program, a strip or a table ends. The largest matrices go through the same programs as the others, and are played at fewer numbers. The
  // engine cuts no O in 8 parts, but links/sandwich.cu sends it by the same two forms, and nothing else of Muse takes them.
  const std::vector<int> all = {1, 8, 9, 16, 17, 23, 24, 25, 32, 33, 40, 41, 48, 56, 57, 64, 65, 128}, some = {1, 8, 9, 16, 17, 24, 25, 32}, most = {1, 8, 9, 16, 17, 24, 25, 32, 48, 56}, one = {24};
  const std::vector<Case> cases = {
      {"odd", Door::Plain, 43 * 32, 0, 1152, 5, 24, all},
      {"Q, gate, K, V, 1 card", Door::Split, 4096, 256, 6656, 4, 24, all},
      {"O, 1 card", Door::Plain, 6656, 0, 4096, 5, 24, all},
      {"gate and up, 1 card", Door::Silu, 19968, 0, 6656, 1, 24, most},
      {"down, 1 card", Door::Plain, 6656, 0, 19968, 6, 24, some},
      {"head, 1 card", Door::Plain, 202240, 0, 6656, 1, 24, one},
      {"drafter's Q, 1 card", Door::Plain, 4096, 0, 6656, 8, 16, all},
      {"drafter's K, 1 card", Door::Plain, 1024, 0, 6656, 15, 24, all},
      {"drafter's gate, 1 card", Door::Plain, 19968, 0, 6656, 2, 24, some},
      {"Q, gate, K, V, 2 cards", Door::Split, 2048, 128, 6656, 8, 16, all},
      {"O, 2 cards", Door::Plain, 6656, 0, 2048, 4, 24, all},
      {"gate and up, 2 cards", Door::Silu, 9984, 0, 6656, 4, 16, most},
      {"O in 8 parts, 2 cards", Door::Plain, 6656, 0, 2048, 8, 16, {24, 32}},
      {"down, 2 cards", Door::Plain, 6656, 0, 9984, 6, 24, some},
      {"head, 2 cards", Door::Plain, 101120, 0, 6656, 2, 24, one},
      {"Q, gate, K, V, 4 cards", Door::Split, 1024, 128, 6656, 8, 16, all},
      {"O, 4 cards", Door::Plain, 6656, 0, 1024, 2, 24, all},
      {"gate and up, 4 cards", Door::Silu, 4992, 0, 6656, 8, 16, all},
      {"down, 4 cards", Door::Plain, 6656, 0, 4992, 6, 24, all},
      {"head, 4 cards", Door::Plain, 50560, 0, 6656, 2, 24, one},
  };
  int held = 0, failed = 0;
  for (const Case& c : cases) {
    std::unique_ptr<Matrix4> m;
    for (int rows : c.rows)
      for (bool based : {false, true}) {
        if ((c.name + ", " + std::to_string(rows) + " rows, " + (based ? "bases" : "scales")).find(only) == std::string::npos) continue;
        if (!m) m = std::make_unique<Matrix4>(c.all(), c.width);
        ++(played(c, *m, rows, based) ? held : failed);
      }
  }
  for (const void* program : card::launched) std::printf("played  %s\n", card::name_of(program).c_str());
  std::printf("%s, %d cases, %d failed\n", failed ? "NOT all held" : held ? "all held" : "nothing was played", held + failed, failed);
  return failed || !held;
}
