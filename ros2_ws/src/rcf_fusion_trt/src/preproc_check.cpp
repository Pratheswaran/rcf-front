// Real-image check of the C++ camera preprocessing (Week 9).
//
// Usage: preproc_check <golden_dir> [iterations]
// golden_dir holds frame_*/ folders from tools/export/dump_preproc_golden.py: image.jpg (the original
// nuScenes camera JPEG), decoded.bin (Pillow-decoded RGB, H x W x 3 uint8), resized.bin (Pillow
// BILINEAR resize to 800x448), meta.txt ("W H" of the original). Checks:
//   decode: libjpeg-turbo (this node) vs Pillow -> number of differing bytes and max difference
//   resize: resizeBilinearAA on Pillow's decoded image vs Pillow's resize (isolates the resize)
//   chain:  this node's decode + resize vs Pillow's decode + resize (what the engine will see)
// and times decode, resize and CHW conversion on the CPU.
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "rcf_fusion_trt/image_preproc.hpp"
#include "rcf_fusion_trt/jpeg_decode.hpp"

namespace fs = std::filesystem;
using rcf_fusion_trt::ImageU8;

namespace {

std::vector<uint8_t> readFile(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + p.string());
  return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

struct Diff {
  size_t n = 0;
  int max = 0;
};

Diff compare(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  if (a.size() != b.size()) throw std::runtime_error("size mismatch");
  Diff d;
  for (size_t i = 0; i < a.size(); ++i) {
    const int x = std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
    d.n += x > 0 ? 1 : 0;
    d.max = std::max(d.max, x);
  }
  return d;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: preproc_check <golden_dir> [iterations]\n";
    return 2;
  }
  const int iters = argc > 2 ? std::stoi(argv[2]) : 20;
  constexpr int kW = 800, kH = 448;
  try {
    std::vector<fs::path> frames;
    for (const auto& e : fs::directory_iterator(argv[1])) {
      if (e.is_directory() && e.path().filename().string().rfind("frame_", 0) == 0) frames.push_back(e.path());
    }
    std::sort(frames.begin(), frames.end());
    if (frames.empty()) throw std::runtime_error("no frame_* folders");

    rcf_fusion_trt::JpegDecoder dec;
    size_t dec_bytes = 0, dec_diff = 0, rs_diff = 0, ch_diff = 0;
    int dec_max = 0, rs_max = 0, ch_max = 0;
    std::vector<double> t_dec, t_rs, t_chw;
    std::vector<float> chw(static_cast<size_t>(kW) * kH * 3);
    for (const auto& dir : frames) {
      const auto jpg = readFile(dir / "image.jpg");
      const auto pil_dec = readFile(dir / "decoded.bin");
      const auto pil_rs = readFile(dir / "resized.bin");
      std::ifstream meta(dir / "meta.txt");
      int w = 0, h = 0;
      meta >> w >> h;

      const ImageU8 mine = dec.decode(jpg.data(), jpg.size());
      if (mine.width != w || mine.height != h) throw std::runtime_error("decoded size differs");
      const Diff d1 = compare(mine.rgb, pil_dec);
      const ImageU8 rs_pil_in = rcf_fusion_trt::resizeBilinearAA(ImageU8{w, h, pil_dec}, kW, kH);
      const Diff d2 = compare(rs_pil_in.rgb, pil_rs);
      const ImageU8 rs_mine = rcf_fusion_trt::resizeBilinearAA(mine, kW, kH);
      const Diff d3 = compare(rs_mine.rgb, pil_rs);
      dec_bytes += mine.rgb.size();
      dec_diff += d1.n;
      dec_max = std::max(dec_max, d1.max);
      rs_diff += d2.n;
      rs_max = std::max(rs_max, d2.max);
      ch_diff += d3.n;
      ch_max = std::max(ch_max, d3.max);
      std::cout << dir.filename().string() << ": decode " << d1.n << " bytes differ (max " << d1.max << "), resize "
                << d2.n << " (max " << d2.max << "), chain " << d3.n << " (max " << d3.max << ")\n";

      for (int it = 0; it < iters; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        const ImageU8 a = dec.decode(jpg.data(), jpg.size());
        auto t1 = std::chrono::steady_clock::now();
        const ImageU8 b = rcf_fusion_trt::resizeBilinearAA(a, kW, kH);
        auto t2 = std::chrono::steady_clock::now();
        rcf_fusion_trt::toCHWFloat(b, chw.data());
        auto t3 = std::chrono::steady_clock::now();
        t_dec.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        t_rs.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
        t_chw.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
      }
    }
    std::cout << "on " << frames.size() << " real frames (" << dec_bytes / frames.size() << " bytes each):\n"
              << "  decode libjpeg-turbo vs Pillow: " << dec_diff << " bytes differ, max " << dec_max << "\n"
              << "  resize C++ vs Pillow (same input): " << rs_diff << " bytes differ, max " << rs_max << "\n"
              << "  chain (decode + resize) vs Pillow: " << ch_diff << " bytes differ, max " << ch_max << "\n"
              << "  CPU time median: decode " << median(t_dec) << " ms, resize " << median(t_rs) << " ms, CHW "
              << median(t_chw) << " ms\n"
              << (ch_diff == 0 ? "PREPROC BIT-EXACT" : (ch_max <= 1 ? "PREPROC WITHIN 1 LEVEL" : "PREPROC DIFFERS"))
              << std::endl;
    return ch_max <= 1 ? 0 : 1;
  } catch (const std::exception& ex) {
    std::cerr << "error: " << ex.what() << "\n";
    return 1;
  }
}
