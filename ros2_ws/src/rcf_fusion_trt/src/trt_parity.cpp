// C++ TensorRT runtime parity check (Week 9).
//
// Usage: trt_parity <engine.plan> <golden_dir> [iterations]
// golden_dir holds frame_*/ folders written by tools/export/dump_trt_golden.py: one raw little-endian
// float32 .bin per tensor and a manifest.txt ("name role d0 d1 ..."; role = input | output). The outputs
// were produced by the Python TensorRT runtime from the same engine, so the C++ runtime must reproduce
// them. The engine is NOT bit-reproducible: the ScatterElements plugin sums with GPU atomics in a
// run-dependent order, and a following FP16 layer can round such a sum to the neighbouring FP16 value
// (measured Dec 29: the frames that differ change from run to run). One flipped value early in the
// network spreads through the BEV backbone: in a differing frame ~6% of heatmap and ~14% of regression
// values change, all by small absolute amounts. So the criterion is an absolute tolerance with a
// physical meaning, not bit-equality and not FP16 ULPs (ULPs explode for values near zero):
//   heatmap (logits): 0.1  -> the score sigmoid(x) moves by at most 0.025 (max slope 0.25)
//   regression:       0.05 -> 5 cm in the box offsets = 1/8 of a 0.4 m BEV cell
// The definitive check is identical decoded detections (C++ decode, next step).
// Also times the full call (H2D copies + inference + D2H copies) after a warm-up.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "rcf_fusion_trt/trt_engine.hpp"

namespace fs = std::filesystem;
using rcf_fusion_trt::TrtEngine;

namespace {

struct Entry {
  std::string name, role;
  std::vector<float> data;
};

std::vector<float> readBin(const fs::path& p, size_t n) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + p.string());
  std::vector<float> v(n);
  f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
  if (static_cast<size_t>(f.gcount()) != n * sizeof(float)) throw std::runtime_error("short file " + p.string());
  return v;
}

std::vector<Entry> readFrame(const fs::path& dir) {
  std::ifstream m(dir / "manifest.txt");
  if (!m) throw std::runtime_error("no manifest in " + dir.string());
  std::vector<Entry> out;
  std::string line;
  while (std::getline(m, line)) {
    std::istringstream ss(line);
    Entry e;
    ss >> e.name >> e.role;
    size_t n = 1;
    long long d;
    while (ss >> d) n *= static_cast<size_t>(d);
    e.data = readBin(dir / (e.name + ".bin"), n);
    out.push_back(std::move(e));
  }
  return out;
}

double tolerance(const std::string& name) { return name == "heatmap" ? 0.1 : 0.05; }

double percentile(std::vector<double> v, double q) {
  std::sort(v.begin(), v.end());
  const size_t i = std::min(v.size() - 1, static_cast<size_t>(q / 100.0 * static_cast<double>(v.size())));
  return v[i];
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: trt_parity <engine.plan> <golden_dir> [iterations]\n";
    return 2;
  }
  const int iters = argc > 3 ? std::stoi(argv[3]) : 200;
  try {
    TrtEngine eng(argv[1]);
    std::cout << "engine " << argv[1] << ": " << eng.tensors().size() << " I/O tensors, activations "
              << static_cast<double>(eng.deviceMemoryBytes()) / 1e6 << " MB\n";
    for (const auto& t : eng.tensors()) {
      std::cout << "  " << (t.is_input ? "in  " : "out ") << t.name << " [";
      for (size_t k = 0; k < t.shape.size(); ++k) std::cout << (k ? "," : "") << t.shape[k];
      std::cout << "]\n";
    }

    std::vector<fs::path> frames;
    for (const auto& e : fs::directory_iterator(argv[2])) {
      if (e.is_directory() && e.path().filename().string().rfind("frame_", 0) == 0) frames.push_back(e.path());
    }
    std::sort(frames.begin(), frames.end());
    if (frames.empty()) throw std::runtime_error("no frame_* folders in " + std::string(argv[2]));

    double worst = 0.0, worst_ratio = 0.0;
    size_t n_diff = 0, n_total = 0;
    std::vector<std::vector<Entry>> all;
    for (const auto& dir : frames) {
      auto entries = readFrame(dir);
      for (const auto& e : entries) {
        if (e.role == "input") eng.setInput(e.name, e.data.data(), e.data.size());
      }
      eng.enqueue();
      std::cout << dir.filename().string() << ":";
      for (const auto& e : entries) {
        if (e.role != "output") continue;
        std::vector<float> got(e.data.size());
        eng.getOutput(e.name, got.data(), got.size());
        double md = 0.0;
        size_t nd = 0;
        for (size_t i = 0; i < got.size(); ++i) {
          const double d = std::fabs(double(got[i]) - double(e.data[i]));
          md = std::max(md, d);
          nd += d > 0.0;
        }
        worst = std::max(worst, md);
        worst_ratio = std::max(worst_ratio, md / tolerance(e.name));
        n_diff += nd;
        n_total += got.size();
        std::cout << "  " << e.name << " max|diff| " << md << " (tol " << tolerance(e.name) << ", "
                  << nd << " values)";
      }
      std::cout << "\n";
      all.push_back(std::move(entries));
    }

    // latency of the full call: copies in, inference, copies out
    std::vector<double> ms;
    std::vector<float> hm(eng.tensor("heatmap").numel), reg(eng.tensor("regression").numel);
    for (int it = 0; it < iters + 20; ++it) {
      const auto& entries = all[static_cast<size_t>(it) % all.size()];
      const auto t0 = std::chrono::steady_clock::now();
      for (const auto& e : entries) {
        if (e.role == "input") eng.setInput(e.name, e.data.data(), e.data.size());
      }
      eng.enqueue();
      eng.getOutput("heatmap", hm.data(), hm.size());
      eng.getOutput("regression", reg.data(), reg.size());
      const double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      if (it >= 20) ms.push_back(dt);
    }
    std::cout << "C++ vs Python TensorRT runtime on " << frames.size() << " frames: worst max|diff| " << worst
              << " (" << 100.0 * worst_ratio << "% of tolerance); " << n_diff << " of " << n_total
              << " values differ\n";
    std::cout << "latency incl. H2D/D2H copies over " << iters << " runs: median " << percentile(ms, 50)
              << " ms, p99 " << percentile(ms, 99) << " ms\n";
    const bool ok = worst_ratio <= 1.0;
    std::cout << (ok ? "PARITY OK" : "PARITY FAIL")
              << " (criterion: heatmap within 0.1 logit, regression within 0.05)" << std::endl;
    return ok ? 0 : 1;
  } catch (const std::exception& ex) {
    std::cerr << "error: " << ex.what() << "\n";
    return 1;
  }
}
