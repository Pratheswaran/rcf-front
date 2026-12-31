#include "rcf_fusion_trt/image_preproc.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace rcf_fusion_trt {
namespace {

constexpr int kPrecisionBits = 32 - 8 - 2;  // Pillow: PRECISION_BITS for 8 bits per channel

double bilinearFilter(double x) {
  if (x < 0.0) x = -x;
  return x < 1.0 ? 1.0 - x : 0.0;
}

struct Coeffs {
  int ksize = 0;
  std::vector<int> bounds;    // per output pixel: xmin, count
  std::vector<int32_t> k;     // per output pixel: ksize fixed-point weights
};

// Pillow precompute_coeffs + normalize_coeffs_8bpc (box = whole image).
Coeffs precompute(int in_size, int out_size) {
  const double support_unit = 1.0;  // bilinear
  const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
  const double filterscale = scale < 1.0 ? 1.0 : scale;
  const double support = support_unit * filterscale;
  Coeffs c;
  c.ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
  c.bounds.resize(static_cast<size_t>(out_size) * 2);
  c.k.assign(static_cast<size_t>(out_size) * static_cast<size_t>(c.ksize), 0);
  std::vector<double> kd(static_cast<size_t>(c.ksize));
  const double ss = 1.0 / filterscale;
  for (int xx = 0; xx < out_size; ++xx) {
    const double center = (xx + 0.5) * scale;
    // NOLINTNEXTLINE(bugprone-incorrect-roundings): Pillow's exact formula (bit-identical golden test)
    int xmin = static_cast<int>(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    // NOLINTNEXTLINE(bugprone-incorrect-roundings): Pillow's exact formula (bit-identical golden test)
    int xmax = static_cast<int>(center + support + 0.5);
    if (xmax > in_size) xmax = in_size;
    xmax -= xmin;
    double ww = 0.0;
    for (int x = 0; x < xmax; ++x) {
      const double w = bilinearFilter((x + xmin - center + 0.5) * ss);
      kd[static_cast<size_t>(x)] = w;
      ww += w;
    }
    for (int x = 0; x < c.ksize; ++x) {
      double w = x < xmax ? kd[static_cast<size_t>(x)] : 0.0;
      if (x < xmax && ww != 0.0) w /= ww;
      const double scaled = w * static_cast<double>(1 << kPrecisionBits);
      c.k[static_cast<size_t>(xx) * static_cast<size_t>(c.ksize) + static_cast<size_t>(x)] =
          static_cast<int32_t>(w < 0.0 ? -0.5 + scaled : 0.5 + scaled);
    }
    c.bounds[static_cast<size_t>(xx) * 2] = xmin;
    c.bounds[static_cast<size_t>(xx) * 2 + 1] = xmax;
  }
  return c;
}

inline uint8_t clip8(int32_t in) {
  if (in >= (1 << kPrecisionBits << 8)) return 255;
  if (in <= 0) return 0;
  return static_cast<uint8_t>(in >> kPrecisionBits);
}

// rows: number of rows of `in` to process (in has width in_w), output width out_w.
// The three channels are accumulated in one pass over the taps (one coefficient load per tap).
void horizontal(const uint8_t* in, int in_w, int rows, uint8_t* out, int out_w, const Coeffs& c) {
  for (int yy = 0; yy < rows; ++yy) {
    const uint8_t* src = in + static_cast<size_t>(yy) * static_cast<size_t>(in_w) * 3;
    uint8_t* dst = out + static_cast<size_t>(yy) * static_cast<size_t>(out_w) * 3;
    for (int xx = 0; xx < out_w; ++xx) {
      const int xmin = c.bounds[static_cast<size_t>(xx) * 2], n = c.bounds[static_cast<size_t>(xx) * 2 + 1];
      const int32_t* k = c.k.data() + static_cast<size_t>(xx) * static_cast<size_t>(c.ksize);
      const uint8_t* p = src + static_cast<size_t>(xmin) * 3;
      int32_t s0 = 1 << (kPrecisionBits - 1), s1 = s0, s2 = s0;
      for (int x = 0; x < n; ++x, p += 3) {
        const int32_t w = k[x];
        s0 += static_cast<int32_t>(p[0]) * w;
        s1 += static_cast<int32_t>(p[1]) * w;
        s2 += static_cast<int32_t>(p[2]) * w;
      }
      dst[static_cast<size_t>(xx) * 3] = clip8(s0);
      dst[static_cast<size_t>(xx) * 3 + 1] = clip8(s1);
      dst[static_cast<size_t>(xx) * 3 + 2] = clip8(s2);
    }
  }
}

// in: rows of width w; vertical coefficients with bounds relative to row `row_offset` of the original.
// Accumulates whole rows tap by tap (sequential memory access) instead of walking down columns.
// Integer addition is associative, so the result is identical to Pillow's per-pixel loop.
void vertical(const uint8_t* in, int w, uint8_t* out, int out_h, const Coeffs& c, int row_offset) {
  const size_t row = static_cast<size_t>(w) * 3;
  std::vector<int32_t> acc(row);
  for (int yy = 0; yy < out_h; ++yy) {
    const int ymin = c.bounds[static_cast<size_t>(yy) * 2] - row_offset, n = c.bounds[static_cast<size_t>(yy) * 2 + 1];
    const int32_t* k = c.k.data() + static_cast<size_t>(yy) * static_cast<size_t>(c.ksize);
    std::fill(acc.begin(), acc.end(), 1 << (kPrecisionBits - 1));
    for (int y = 0; y < n; ++y) {
      const uint8_t* src = in + static_cast<size_t>(y + ymin) * row;
      const int32_t wgt = k[y];
      for (size_t i = 0; i < row; ++i) acc[i] += static_cast<int32_t>(src[i]) * wgt;
    }
    uint8_t* dst = out + static_cast<size_t>(yy) * row;
    for (size_t i = 0; i < row; ++i) dst[i] = clip8(acc[i]);
  }
}

}  // namespace

ImageU8 resizeBilinearAA(const ImageU8& in, int out_width, int out_height) {
  if (in.width <= 0 || in.height <= 0 || out_width <= 0 || out_height <= 0 ||
      in.rgb.size() != static_cast<size_t>(in.width) * static_cast<size_t>(in.height) * 3) {
    throw std::invalid_argument("resizeBilinearAA: bad image or size");
  }
  const bool need_h = out_width != in.width;
  const bool need_v = out_height != in.height;
  ImageU8 cur = in;
  // Pillow: vertical bounds decide which input rows the horizontal pass computes
  Coeffs cv;
  int y_first = 0, y_last = in.height;
  if (need_v) {
    cv = precompute(in.height, out_height);
    y_first = cv.bounds[0];
    y_last = cv.bounds[static_cast<size_t>(out_height) * 2 - 2] + cv.bounds[static_cast<size_t>(out_height) * 2 - 1];
  }
  if (need_h) {
    const Coeffs ch = precompute(in.width, out_width);
    ImageU8 tmp;
    tmp.width = out_width;
    tmp.height = y_last - y_first;
    tmp.rgb.resize(static_cast<size_t>(tmp.width) * static_cast<size_t>(tmp.height) * 3);
    horizontal(in.rgb.data() + static_cast<size_t>(y_first) * static_cast<size_t>(in.width) * 3, in.width, tmp.height,
               tmp.rgb.data(), out_width, ch);
    cur = std::move(tmp);
  } else if (need_v) {
    ImageU8 tmp;  // keep only the rows the vertical pass reads, like Pillow
    tmp.width = in.width;
    tmp.height = y_last - y_first;
    tmp.rgb.assign(in.rgb.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(y_first) * static_cast<size_t>(in.width) * 3),
                   in.rgb.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(y_last) * static_cast<size_t>(in.width) * 3));
    cur = std::move(tmp);
  }
  if (need_v) {
    ImageU8 out;
    out.width = cur.width;
    out.height = out_height;
    out.rgb.resize(static_cast<size_t>(out.width) * static_cast<size_t>(out_height) * 3);
    vertical(cur.rgb.data(), cur.width, out.rgb.data(), out_height, cv, y_first);
    return out;
  }
  return cur;
}

void toCHWFloat(const ImageU8& img, float* out) {
  const size_t plane = static_cast<size_t>(img.width) * static_cast<size_t>(img.height);
  for (size_t i = 0; i < plane; ++i) {
    for (size_t ch = 0; ch < 3; ++ch) out[ch * plane + i] = static_cast<float>(img.rgb[i * 3 + ch]);
  }
}

void scaleIntrinsics(const double K_in[9], int in_w, int in_h, int out_w, int out_h, float K_out[9]) {
  const double sx = static_cast<double>(out_w) / in_w, sy = static_cast<double>(out_h) / in_h;
  for (int i = 0; i < 9; ++i) {
    const double s = i < 3 ? sx : (i < 6 ? sy : 1.0);
    K_out[i] = static_cast<float>(K_in[i] * s);
  }
}

}  // namespace rcf_fusion_trt
