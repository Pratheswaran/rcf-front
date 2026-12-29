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
// The definitive check is the decoded detections. If a frame has decoded.bin (Python decoder output of
// the golden engine outputs), two more checks run:
//   decoder: C++ decode of the golden outputs == Python detections (every field within 1e-4, compared in
//            canonical order: equal scores are common with FP16 outputs and torch.topk orders ties arbitrarily)
//   end-to-end: C++ engine + C++ decode vs Python detections, score >= 0.3, same class within 5 cm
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

#include "rcf_fusion_trt/decode.hpp"
#include "rcf_fusion_trt/trt_engine.hpp"

namespace fs = std::filesystem;
using rcf_fusion_trt::Detection;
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

// Python detections of a golden frame (decoded.bin / decoded.txt); empty if absent.
bool readDecoded(const fs::path& dir, std::vector<Detection>& out) {
  std::ifstream c(dir / "decoded.txt");
  if (!c) return false;
  size_t k = 0;
  c >> k;
  const auto v = readBin(dir / "decoded.bin", k * 11);
  out.clear();
  for (size_t i = 0; i < k; ++i) {
    const float* r = v.data() + i * 11;
    out.push_back({r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], static_cast<int>(r[10])});
  }
  return true;
}

const Entry& find(const std::vector<Entry>& entries, const std::string& name) {
  for (const auto& e : entries) {
    if (e.name == name) return e;
  }
  throw std::runtime_error("golden frame has no " + name);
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
    double dec_worst = 0.0;
    int dec_frames = 0, dec_count_mismatch = 0, e2e_unmatched = 0, e2e_dets = 0;
    const rcf_fusion_trt::DecodeParams dp;  // 4 classes, 128 x 128, 0.4 m, top 100, score >= 0.05
    std::vector<std::vector<Entry>> all;
    for (const auto& dir : frames) {
      auto entries = readFrame(dir);
      for (const auto& e : entries) {
        if (e.role == "input") eng.setInput(e.name, e.data.data(), e.data.size());
      }
      eng.enqueue();
      std::cout << dir.filename().string() << ":";
      std::vector<float> got_hm, got_reg;
      for (const auto& e : entries) {
        if (e.role != "output") continue;
        std::vector<float> got(e.data.size());
        eng.getOutput(e.name, got.data(), got.size());
        if (e.name == "heatmap") got_hm = got;
        if (e.name == "regression") got_reg = got;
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
      std::vector<Detection> ref;
      if (readDecoded(dir, ref)) {
        ++dec_frames;
        auto dec = rcf_fusion_trt::decode(find(entries, "heatmap").data.data(),
                                          find(entries, "regression").data.data(), dp);
        rcf_fusion_trt::sortCanonical(dec);   // FP16 logits -> equal scores; torch.topk orders ties arbitrarily
        rcf_fusion_trt::sortCanonical(ref);
        if (dec.size() != ref.size()) {
          ++dec_count_mismatch;
        } else {
          for (size_t i = 0; i < dec.size(); ++i) {
            const float a[11] = {dec[i].x, dec[i].y, dec[i].z, dec[i].w, dec[i].l, dec[i].h, dec[i].yaw,
                                 dec[i].vx, dec[i].vy, dec[i].score, static_cast<float>(dec[i].label)};
            const float b[11] = {ref[i].x, ref[i].y, ref[i].z, ref[i].w, ref[i].l, ref[i].h, ref[i].yaw,
                                 ref[i].vx, ref[i].vy, ref[i].score, static_cast<float>(ref[i].label)};
            for (int j = 0; j < 11; ++j) dec_worst = std::max(dec_worst, std::fabs(double(a[j]) - double(b[j])));
          }
        }
        const auto e2e = rcf_fusion_trt::decode(got_hm.data(), got_reg.data(), dp);
        const int um = rcf_fusion_trt::countUnmatched(e2e, ref, 0.3f, 0.05f);
        int n03 = 0;
        for (const auto& d : ref) n03 += d.score >= 0.3f ? 1 : 0;
        e2e_unmatched += um;
        e2e_dets += n03;
        std::cout << "    decoder: " << dec.size() << " vs " << ref.size() << " detections; end-to-end (score >= 0.3): "
                  << n03 << " detections, " << um << " unmatched\n";
      }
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
    bool ok = worst_ratio <= 1.0;
    std::cout << (ok ? "PARITY OK" : "PARITY FAIL")
              << " (criterion: heatmap within 0.1 logit, regression within 0.05)" << std::endl;
    if (dec_frames > 0) {
      const bool dec_ok = dec_count_mismatch == 0 && dec_worst <= 1e-4;
      const bool e2e_ok = e2e_unmatched == 0;
      std::cout << "decoder vs Python on " << dec_frames << " frames: " << dec_count_mismatch
                << " count mismatches, worst field diff " << dec_worst << " -> " << (dec_ok ? "DECODER OK" : "DECODER FAIL")
                << "\nend-to-end C++ engine + decoder vs Python: " << e2e_dets << " detections (score >= 0.3), "
                << e2e_unmatched << " unmatched -> " << (e2e_ok ? "DETECTIONS OK" : "DETECTIONS DIFFER") << std::endl;
      ok = ok && dec_ok && e2e_ok;
    }
    return ok ? 0 : 1;
  } catch (const std::exception& ex) {
    std::cerr << "error: " << ex.what() << "\n";
    return 1;
  }
}
