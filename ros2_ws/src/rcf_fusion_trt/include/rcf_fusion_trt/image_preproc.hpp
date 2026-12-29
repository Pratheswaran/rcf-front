// Camera preprocessing for the fusion engine (no TensorRT/CUDA/JPEG dependency; tested in CI).
//
// Contract (measured Dec 29, tools/eval/preproc_skew.py, full val): ONE antialiased bilinear resize of the
// original image to 800x448 costs nothing vs the training pipeline (+0.11 mAP pt), while a plain bilinear
// resize without antialiasing costs -0.48 pt and pedestrian -1.3 pt. resizeBilinearAA is therefore a
// bit-exact port of Pillow's Image.resize(..., BILINEAR) for 8-bit RGB (Resample.c: separable triangle
// filter widened by the scale factor, 22-bit fixed-point coefficients, horizontal pass first, 8-bit
// intermediate), verified against Pillow with golden files.
#pragma once

#include <cstdint>
#include <vector>

namespace rcf_fusion_trt {

struct ImageU8 {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> rgb;  // interleaved R G B, row-major, width * height * 3
};

ImageU8 resizeBilinearAA(const ImageU8& in, int out_width, int out_height);

// (3, H, W) float32 in 0..255 (the engine input; normalisation is inside the network).
void toCHWFloat(const ImageU8& img, float* out);

// Intrinsics (row-major 3x3) for an image resized from (in_w, in_h) to (out_w, out_h): rows 0 and 1 scaled.
void scaleIntrinsics(const double K_in[9], int in_w, int in_h, int out_w, int out_h, float K_out[9]);

}  // namespace rcf_fusion_trt
