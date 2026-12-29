// Bit-exact equivalence of resizeBilinearAA with Pillow Image.resize(..., BILINEAR), plus layout tests.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "rcf_fusion_trt/image_preproc.hpp"

using rcf_fusion_trt::ImageU8;

namespace {

std::vector<uint8_t> fromHex(const std::string& h) {
  std::vector<uint8_t> v(h.size() / 2);
  for (size_t i = 0; i < v.size(); ++i) v[i] = static_cast<uint8_t>(std::stoi(h.substr(2 * i, 2), nullptr, 16));
  return v;
}

std::string field(const std::string& line, const std::string& tag) {
  if (line.rfind(tag + " ", 0) != 0) throw std::runtime_error("expected '" + tag + "'");
  return line.substr(tag.size() + 1);
}

}  // namespace

TEST(ImagePreproc, ResizeMatchesPillowBitExact) {
  std::ifstream in(std::string(GOLDEN_DIR) + "/resize_synthetic.txt");
  ASSERT_TRUE(in.good());
  std::string line;
  std::getline(in, line);
  ASSERT_EQ(line.rfind("rcf_golden resize 1", 0), 0u);
  int cases = 0;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::istringstream ss(line);
    std::string tag, name;
    int w = 0, h = 0, ow = 0, oh = 0;
    ss >> tag >> name >> w >> h >> ow >> oh;
    ASSERT_EQ(tag, "case");
    std::string l_in, l_out;
    std::getline(in, l_in);
    std::getline(in, l_out);
    ImageU8 img{w, h, fromHex(field(l_in, "in"))};
    const auto expect = fromHex(field(l_out, "out"));
    const ImageU8 got = rcf_fusion_trt::resizeBilinearAA(img, ow, oh);
    ASSERT_EQ(got.width, ow);
    ASSERT_EQ(got.height, oh);
    ASSERT_EQ(got.rgb.size(), expect.size()) << name;
    int diff = 0, max_diff = 0;
    for (size_t i = 0; i < expect.size(); ++i) {
      const int d = std::abs(static_cast<int>(got.rgb[i]) - static_cast<int>(expect[i]));
      diff += d > 0 ? 1 : 0;
      max_diff = std::max(max_diff, d);
    }
    EXPECT_EQ(diff, 0) << name << ": " << diff << " bytes differ, max " << max_diff;
    ++cases;
  }
  EXPECT_GE(cases, 6);
}

TEST(ImagePreproc, ChwLayoutAndIntrinsics) {
  ImageU8 img{2, 1, {1, 2, 3, 4, 5, 6}};
  float chw[6];
  rcf_fusion_trt::toCHWFloat(img, chw);
  const float expect[6] = {1, 4, 2, 5, 3, 6};
  for (int i = 0; i < 6; ++i) EXPECT_EQ(chw[i], expect[i]);
  const double K[9] = {1266.4, 0, 816.3, 0, 1266.4, 491.5, 0, 0, 1};
  float Ko[9];
  rcf_fusion_trt::scaleIntrinsics(K, 1600, 900, 800, 448, Ko);
  EXPECT_NEAR(Ko[0], 633.2f, 1e-3);
  EXPECT_NEAR(Ko[2], 408.15f, 1e-3);
  EXPECT_NEAR(Ko[4], 1266.4f * 448.0f / 900.0f, 1e-3);
  EXPECT_NEAR(Ko[5], 491.5f * 448.0f / 900.0f, 1e-3);
  EXPECT_EQ(Ko[8], 1.0f);
}
