// TensorRT runtime for the RCF-Front fusion engine (no ROS dependency).
//
// Loads a serialized engine (.plan), registers the TensorRT plugins first (the engine uses the
// ScatterElements-with-reduction plugin from libnvinfer_plugin, ADR-0012), allocates one device buffer
// per I/O tensor (static shapes, batch 1) and runs on its own CUDA stream.
// All I/O tensors must be FP32 (the FP16 engine is built with AutoCast --keep_io_types).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rcf_fusion_trt {

struct TensorInfo {
  std::string name;
  bool is_input = false;
  std::vector<int64_t> shape;
  size_t numel = 0;
  void* device = nullptr;  // owned by TrtEngine
};

class TrtEngine {
 public:
  explicit TrtEngine(const std::string& plan_path);
  ~TrtEngine();
  TrtEngine(const TrtEngine&) = delete;
  TrtEngine& operator=(const TrtEngine&) = delete;

  const std::vector<TensorInfo>& tensors() const { return tensors_; }
  const TensorInfo& tensor(const std::string& name) const;

  // Host -> device copy (asynchronous on the engine stream). n must equal the tensor's element count.
  void setInput(const std::string& name, const float* host, size_t n);
  // Enqueue inference on the engine stream (asynchronous).
  void enqueue();
  // Device -> host copy, then waits for the stream: after this call the host data is valid.
  void getOutput(const std::string& name, float* host, size_t n);
  void synchronize();

  // Activation memory TensorRT needs on the device, in bytes (weights not included).
  int64_t deviceMemoryBytes() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::vector<TensorInfo> tensors_;
};

}  // namespace rcf_fusion_trt
