// Offline timing of the safety monitor's per-frame work on real JPEGs (Step 75a, monitor speed fix):
//   A  full decode (1600x900) + Pillow-exact antialiased resize to 800x448   (what the node does today)
//   B  libjpeg scaled decode at 1/2 (800x450) + the same resize to 800x448    (candidate)
//   checks  blockSums-based camera health + FrameChange + TemporalBlockage on the A image
// One thread, no ROS, no other load. Optionally writes an FNV-1a hash of every A and B image so the Python
// reference (Pillow with and without Image.draft) can be compared bit for bit.
//   monitor_bench <dir with .jpg> [max_files] [hash_csv]
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "rcf_fusion_trt/image_preproc.hpp"
#include "rcf_fusion_trt/jpeg_decode.hpp"
#include "rcf_safety_monitor/monitor.hpp"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {
double ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

std::uint64_t fnv1a(const std::vector<std::uint8_t>& v) {
  std::uint64_t h = 1469598103934665603ULL;
  for (std::uint8_t c : v) h = (h ^ c) * 1099511628211ULL;
  return h;
}

void report(const char* name, std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const auto q = [&v](double f) { return v[static_cast<size_t>(f * static_cast<double>(v.size() - 1))]; };
  std::printf("  %-28s median %6.2f ms   p99 %6.2f ms\n", name, q(0.5), q(0.99));
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    (void)std::fprintf(stderr, "usage: monitor_bench <dir> [max_files] [hash_csv]\n");
    return 2;
  }
  std::vector<fs::path> files;
  for (const auto& e : fs::directory_iterator(argv[1]))
    if (e.path().extension() == ".jpg") files.push_back(e.path());
  std::sort(files.begin(), files.end());
  const size_t n = argc > 2 ? std::min(files.size(), static_cast<size_t>(std::stoul(argv[2]))) : files.size();
  files.resize(n);
  std::ofstream hashes;
  if (argc > 3) hashes.open(argv[3]);
  rcf_fusion_trt::JpegDecoder dec;
  rcf::monitor::FrameChange fc;
  rcf::monitor::TemporalBlockage tb;
  const rcf::monitor::Thresholds thr;
  std::vector<double> dA, rA, dB, rB, chk, totA, totB;
  for (size_t i = 0; i < files.size(); ++i) {
    std::ifstream f(files[i], std::ios::binary);
    const std::vector<std::uint8_t> jpg((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const auto t0 = Clock::now();
    const auto fullA = dec.decode(jpg.data(), jpg.size());
    const auto t1 = Clock::now();
    const auto imgA = rcf_fusion_trt::resizeBilinearAA(fullA, 800, 448);
    const auto t2 = Clock::now();
    const double change = fc.update(imgA.rgb.data(), 800, 448);
    const bool blocked = tb.update(0.1 * static_cast<double>(i), imgA.rgb.data(), 800, 448, 10.0);
    const auto a = rcf::monitor::assess(imgA.rgb.data(), 800, 448, 50, thr, change < thr.cam_frozen_change, false, blocked);
    const auto t3 = Clock::now();
    const auto halfB = dec.decode(jpg.data(), jpg.size(), 2);
    const auto t4 = Clock::now();
    const auto imgB = rcf_fusion_trt::resizeBilinearAA(halfB, 800, 448);
    const auto t5 = Clock::now();
    (void)a;
    dA.push_back(ms(t0, t1)); rA.push_back(ms(t1, t2)); chk.push_back(ms(t2, t3));
    dB.push_back(ms(t3, t4)); rB.push_back(ms(t4, t5));
    totA.push_back(ms(t0, t3)); totB.push_back(ms(t3, t5) + ms(t2, t3));
    if (hashes) hashes << files[i].filename().string() << "," << fullA.width << "x" << fullA.height << ","
                       << fnv1a(imgA.rgb) << "," << halfB.width << "x" << halfB.height << "," << fnv1a(imgB.rgb) << "\n";
  }
  std::printf("monitor_bench: %zu JPEGs from %s (one thread, no other load)\n", files.size(), argv[1]);
  report("A full decode", dA);
  report("A antialiased resize", rA);
  report("B scaled decode 1/2", dB);
  report("B resize 800x450->800x448", rB);
  report("checks (health+change+blockage)", chk);
  report("A total", totA);
  report("B total (incl. checks)", totB);
  return 0;
}
