// Golden-output equivalence of the C++ decoder with rcf.models.centerpoint_head.decode (tolerance 1e-4),
// plus small behaviour tests.
#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "rcf_fusion_trt/decode.hpp"

using rcf_fusion_trt::countUnmatched;
using rcf_fusion_trt::decode;
using rcf_fusion_trt::DecodeParams;
using rcf_fusion_trt::Detection;

namespace {

struct Case {
  std::string name;
  DecodeParams p;
  std::vector<float> hm, reg;
  std::vector<std::vector<float>> expect;  // 11 values each
};

std::vector<float> readTagged(std::istream& in, const std::string& tag, size_t n) {
  std::string line, t;
  std::getline(in, line);
  std::istringstream ss(line);
  ss >> t;
  if (t != tag) throw std::runtime_error("expected '" + tag + "', got '" + t + "'");
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) {
    if (!(ss >> v[i])) throw std::runtime_error("short '" + tag + "' line");
  }
  return v;
}

std::vector<Case> loadGolden(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::string line;
  std::getline(in, line);
  if (line.rfind("rcf_golden decode 1", 0) != 0) throw std::runtime_error("bad header: " + line);
  std::vector<Case> cases;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::istringstream ss(line);
    std::string tag;
    Case c;
    ss >> tag >> c.name >> c.p.num_classes >> c.p.nx >> c.p.ny >> c.p.x_min >> c.p.y_min >> c.p.cell >> c.p.top_k >>
        c.p.score_threshold;
    if (tag != "case" || !ss) throw std::runtime_error("bad case line: " + line);
    const size_t plane = static_cast<size_t>(c.p.nx) * static_cast<size_t>(c.p.ny);
    c.hm = readTagged(in, "hm", static_cast<size_t>(c.p.num_classes) * plane);
    c.reg = readTagged(in, "reg", 10 * plane);
    std::getline(in, line);
    std::istringstream es(line);
    size_t k = 0;
    es >> tag >> k;
    if (tag != "expect") throw std::runtime_error("expected 'expect'");
    for (size_t i = 0; i < k; ++i) {
      std::getline(in, line);
      std::istringstream ds(line);
      std::vector<float> d(11);
      for (auto& v : d) {
        if (!(ds >> v)) throw std::runtime_error("short detection line");
      }
      c.expect.push_back(d);
    }
    cases.push_back(std::move(c));
  }
  return cases;
}

Detection fromVector(const std::vector<float>& v) {
  return {v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], static_cast<int>(v[10])};
}

std::vector<float> asVector(const Detection& d) {
  return {d.x, d.y, d.z, d.w, d.l, d.h, d.yaw, d.vx, d.vy, d.score, static_cast<float>(d.label)};
}

}  // namespace

TEST(Decode, MatchesPythonGoldenSynthetic) {
  const auto cases = loadGolden(std::string(GOLDEN_DIR) + "/decode_synthetic.txt");
  ASSERT_GE(cases.size(), 5u);
  for (const auto& c : cases) {
    auto got = decode(c.hm.data(), c.reg.data(), c.p);
    std::vector<Detection> ref;
    for (const auto& v : c.expect) ref.push_back(fromVector(v));
    ASSERT_EQ(got.size(), ref.size()) << c.name;
    rcf_fusion_trt::sortCanonical(got);
    rcf_fusion_trt::sortCanonical(ref);
    for (size_t i = 0; i < got.size(); ++i) {
      const auto g = asVector(got[i]), r = asVector(ref[i]);
      for (size_t j = 0; j < 11; ++j) {
        EXPECT_NEAR(g[j], r[j], 1e-4) << c.name << " det " << i << " field " << j;
      }
    }
  }
}

TEST(Decode, SinglePeakPositionAndSize) {
  DecodeParams p;
  p.num_classes = 1;
  p.nx = p.ny = 8;
  p.x_min = 0.0f;
  p.y_min = -1.6f;
  std::vector<float> hm(64, -10.0f), reg(640, 0.0f);
  hm[3 * 8 + 5] = 2.0f;                         // ix 3, iy 5
  reg[0 * 64 + 29] = 0.5f;                      // dx -> x = (3 + 0.5) * 0.4 = 1.4
  reg[1 * 64 + 29] = 0.25f;                     // dy -> y = (5 + 0.25) * 0.4 - 1.6 = 0.5
  reg[3 * 64 + 29] = std::log(2.0f);            // w = 2
  reg[7 * 64 + 29] = 1.0f;                      // cos = 1 -> yaw 0
  const auto d = decode(hm.data(), reg.data(), p);
  ASSERT_EQ(d.size(), 1u);
  EXPECT_NEAR(d[0].x, 1.4f, 1e-5);
  EXPECT_NEAR(d[0].y, 0.5f, 1e-5);
  EXPECT_NEAR(d[0].w, 2.0f, 1e-5);
  EXPECT_NEAR(d[0].yaw, 0.0f, 1e-6);
  EXPECT_NEAR(d[0].score, 1.0f / (1.0f + std::exp(-2.0f)), 1e-6);
}

TEST(Decode, NonPeakSuppressedAndSizeClamped) {
  DecodeParams p;
  p.num_classes = 1;
  p.nx = p.ny = 4;
  std::vector<float> hm(16, -10.0f), reg(160, 0.0f);
  hm[5] = 3.0f;
  hm[6] = 2.0f;                                 // neighbour of a higher value: not a peak
  reg[3 * 16 + 5] = 10.0f;                      // log w above the 4.0 clamp
  const auto d = decode(hm.data(), reg.data(), p);
  ASSERT_EQ(d.size(), 1u);
  EXPECT_NEAR(d[0].w, std::exp(4.0f), 1e-3);
}

TEST(Decode, CountUnmatched) {
  Detection a{1, 1, 0, 1, 1, 1, 0, 0, 0, 0.9f, 0};
  Detection b = a;
  b.x += 0.03f;                                  // within 5 cm
  Detection c = a;
  c.label = 1;                                   // other class
  EXPECT_EQ(countUnmatched({a}, {b}, 0.3f, 0.05f), 0);
  EXPECT_EQ(countUnmatched({a}, {c}, 0.3f, 0.05f), 2);
  Detection low = a;
  low.score = 0.1f;                              // below score_min: ignored
  EXPECT_EQ(countUnmatched({a, low}, {b}, 0.3f, 0.05f), 0);
}
