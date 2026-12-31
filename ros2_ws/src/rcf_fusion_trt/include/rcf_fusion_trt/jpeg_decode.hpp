// JPEG -> RGB decoding with libjpeg-turbo (TurboJPEG API), configured like Pillow's decoder:
// accurate integer inverse DCT (JDCT_ISLOW) and fancy (smooth) chroma upsampling, which are the libjpeg
// defaults. Pillow bundles libjpeg-turbo too; tools/export/dump_preproc_golden.py + preproc_check measure
// whether the decoded pixels are identical on real nuScenes images.
#pragma once

#include <cstddef>
#include <cstdint>

#include "rcf_fusion_trt/image_preproc.hpp"

namespace rcf_fusion_trt {

class JpegDecoder {
 public:
  JpegDecoder();
  ~JpegDecoder();
  JpegDecoder(const JpegDecoder&) = delete;
  JpegDecoder& operator=(const JpegDecoder&) = delete;

  // Throws std::runtime_error on corrupt data. scale_denom > 1 decodes at 1/scale_denom size with libjpeg's
  // scaled inverse DCT (as Pillow's Image.draft), much cheaper than a full decode followed by a resize.
  ImageU8 decode(const uint8_t* data, size_t size, int scale_denom = 1);

 private:
  void* handle_ = nullptr;
};

}  // namespace rcf_fusion_trt
