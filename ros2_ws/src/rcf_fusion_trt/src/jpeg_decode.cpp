#include "rcf_fusion_trt/jpeg_decode.hpp"

#include <turbojpeg.h>

#include <stdexcept>
#include <string>

namespace rcf_fusion_trt {

JpegDecoder::JpegDecoder() : handle_(tjInitDecompress()) {
  if (!handle_) throw std::runtime_error("tjInitDecompress failed");
}

JpegDecoder::~JpegDecoder() {
  if (handle_) tjDestroy(static_cast<tjhandle>(handle_));
}

ImageU8 JpegDecoder::decode(const uint8_t* data, size_t size, int scale_denom) {
  int w = 0, h = 0, subsamp = 0, colorspace = 0;
  auto* buf = const_cast<unsigned char*>(data);  // TurboJPEG 2.x API takes a non-const pointer, does not write
  const auto len = static_cast<unsigned long>(size);
  if (tjDecompressHeader3(static_cast<tjhandle>(handle_), buf, len, &w, &h, &subsamp, &colorspace) != 0) {
    throw std::runtime_error(std::string("JPEG header: ") + tjGetErrorStr2(static_cast<tjhandle>(handle_)));
  }
  if (scale_denom > 1) {
    const tjscalingfactor sf{1, scale_denom};
    w = TJSCALED(w, sf);
    h = TJSCALED(h, sf);
  }
  ImageU8 img;
  img.width = w;
  img.height = h;
  img.rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
  // flags 0: accurate DCT (no TJFLAG_FASTDCT) and fancy upsampling (no TJFLAG_FASTUPSAMPLE), as Pillow
  if (tjDecompress2(static_cast<tjhandle>(handle_), buf, len, img.rgb.data(), w, 0, h, TJPF_RGB, 0) != 0) {
    throw std::runtime_error(std::string("JPEG decode: ") + tjGetErrorStr2(static_cast<tjhandle>(handle_)));
  }
  return img;
}

}  // namespace rcf_fusion_trt
