// CenterPoint decoding of the fusion engine outputs (C++ port of rcf.models.centerpoint_head.decode).
// No TensorRT/CUDA dependency: builds and is unit-tested everywhere, including CI.
//
// heatmap: (C, NX, NY) logits; regression: (10, NX, NY) = dx dy z logw logl logh sin cos vx vy.
// Layout [channel][ix][iy] (ix = forward, iy = left), contiguous, batch 1.
#pragma once

#include <vector>

namespace rcf_fusion_trt {

struct Detection {
  float x, y, z, w, l, h, yaw, vx, vy, score;
  int label;
};

struct DecodeParams {
  int num_classes = 4;
  int nx = 128;
  int ny = 128;
  float x_min = 0.0f;
  float y_min = -25.6f;
  float cell = 0.4f;
  int top_k = 100;
  float score_threshold = 0.05f;
};

// Peaks of sigmoid(heatmap) (3x3 local maxima), the top_k highest, then those >= score_threshold.
// Sorted by score (descending), ties by flat index (label, ix, iy) ascending.
std::vector<Detection> decode(const float* heatmap_logits, const float* regression, const DecodeParams& p);

// Canonical order for comparisons: score descending, then label, x, y ascending. Needed because equal
// scores are common with FP16 engines and the reference (torch.topk) orders ties arbitrarily.
void sortCanonical(std::vector<Detection>& d);

// Greedy one-to-one matching of detections with score >= score_min: same label, centre distance
// <= tol_m. Returns the number of detections in a or b (score >= score_min) left unmatched (0 = same set).
int countUnmatched(const std::vector<Detection>& a, const std::vector<Detection>& b, float score_min, float tol_m);

}  // namespace rcf_fusion_trt
