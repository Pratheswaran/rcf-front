#include "rcf_fusion_trt/decode.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace rcf_fusion_trt {

std::vector<Detection> decode(const float* heatmap_logits, const float* regression, const DecodeParams& p) {
  const int plane = p.nx * p.ny;
  const size_t total = static_cast<size_t>(p.num_classes) * static_cast<size_t>(plane);
  std::vector<float> heat(total);
  for (size_t i = 0; i < total; ++i) heat[i] = 1.0f / (1.0f + std::exp(-heatmap_logits[i]));

  struct Cand {
    float score;
    int index;
  };
  std::vector<Cand> cands;
  for (int c = 0; c < p.num_classes; ++c) {
    const float* h = heat.data() + static_cast<size_t>(c) * static_cast<size_t>(plane);
    for (int ix = 0; ix < p.nx; ++ix) {
      for (int iy = 0; iy < p.ny; ++iy) {
        const float v = h[ix * p.ny + iy];
        float m = -std::numeric_limits<float>::infinity();  // 3x3 max pool, padding = -inf
        for (int dx = -1; dx <= 1; ++dx) {
          for (int dy = -1; dy <= 1; ++dy) {
            const int jx = ix + dx, jy = iy + dy;
            if (jx >= 0 && jx < p.nx && jy >= 0 && jy < p.ny) m = std::max(m, h[jx * p.ny + jy]);
          }
        }
        if (v == m) cands.push_back({v, c * plane + ix * p.ny + iy});
      }
    }
  }
  const auto by_score = [](const Cand& a, const Cand& b) {
    return a.score != b.score ? a.score > b.score : a.index < b.index;
  };
  const size_t k = std::min(cands.size(), static_cast<size_t>(std::max(p.top_k, 0)));
  std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k), cands.end(), by_score);

  std::vector<Detection> out;
  for (size_t i = 0; i < k; ++i) {
    const Cand& cd = cands[i];
    if (cd.score < p.score_threshold) break;
    const int label = cd.index / plane;
    const int cell = cd.index % plane;
    const int ix = cell / p.ny, iy = cell % p.ny;
    float r[10];
    for (int j = 0; j < 10; ++j) r[j] = regression[static_cast<size_t>(j) * static_cast<size_t>(plane) + static_cast<size_t>(cell)];
    Detection d;
    d.x = (static_cast<float>(ix) + r[0]) * p.cell + p.x_min;
    d.y = (static_cast<float>(iy) + r[1]) * p.cell + p.y_min;
    d.z = r[2];
    d.w = std::exp(std::min(r[3], 4.0f));
    d.l = std::exp(std::min(r[4], 4.0f));
    d.h = std::exp(std::min(r[5], 4.0f));
    d.yaw = std::atan2(r[6], r[7]);
    d.vx = r[8];
    d.vy = r[9];
    d.score = cd.score;
    d.label = label;
    out.push_back(d);
  }
  return out;
}

void sortCanonical(std::vector<Detection>& d) {
  std::sort(d.begin(), d.end(), [](const Detection& a, const Detection& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.label != b.label) return a.label < b.label;
    if (a.x != b.x) return a.x < b.x;
    return a.y < b.y;
  });
}

int countUnmatched(const std::vector<Detection>& a, const std::vector<Detection>& b, float score_min, float tol_m) {
  std::vector<const Detection*> ra, rb;
  for (const auto& d : a) if (d.score >= score_min) ra.push_back(&d);
  for (const auto& d : b) if (d.score >= score_min) rb.push_back(&d);
  std::vector<bool> used(rb.size(), false);
  int unmatched = 0;
  for (const Detection* da : ra) {
    int best = -1;
    float best_d = tol_m;
    for (size_t j = 0; j < rb.size(); ++j) {
      if (used[j] || rb[j]->label != da->label) continue;
      const float dist = std::hypot(rb[j]->x - da->x, rb[j]->y - da->y);
      if (dist <= best_d) {
        best_d = dist;
        best = static_cast<int>(j);
      }
    }
    if (best < 0) {
      ++unmatched;
    } else {
      used[static_cast<size_t>(best)] = true;
    }
  }
  for (bool u : used) unmatched += u ? 0 : 1;
  return unmatched;
}

}  // namespace rcf_fusion_trt
