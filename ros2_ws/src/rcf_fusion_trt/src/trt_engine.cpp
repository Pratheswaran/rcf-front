#include "rcf_fusion_trt/trt_engine.hpp"

#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime_api.h>

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

namespace rcf_fusion_trt {
namespace {

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
  }
}

class Logger : public nvinfer1::ILogger {
 public:
  void log(Severity severity, nvinfer1::AsciiChar const* msg) noexcept override {
    if (severity <= Severity::kWARNING) {
      std::cerr << "[TensorRT] " << msg << std::endl;
    }
  }
};

Logger& logger() {
  static Logger l;  // one process-wide logger (TensorRT keeps the first one it sees)
  return l;
}

}  // namespace

struct TrtEngine::Impl {
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  cudaStream_t stream = nullptr;
};

TrtEngine::TrtEngine(const std::string& plan_path) : impl_(std::make_unique<Impl>()) {
  if (!initLibNvInferPlugins(&logger(), "")) {
    throw std::runtime_error("could not register the TensorRT plugins (libnvinfer_plugin)");
  }
  std::ifstream f(plan_path, std::ios::binary);
  if (!f) {
    throw std::runtime_error("cannot open engine file " + plan_path);
  }
  std::vector<char> blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

  impl_->runtime.reset(nvinfer1::createInferRuntime(logger()));
  if (!impl_->runtime) throw std::runtime_error("createInferRuntime failed");
  impl_->engine.reset(impl_->runtime->deserializeCudaEngine(blob.data(), blob.size()));
  if (!impl_->engine) throw std::runtime_error("could not deserialize engine " + plan_path);
  impl_->context.reset(impl_->engine->createExecutionContext());
  if (!impl_->context) throw std::runtime_error("createExecutionContext failed");
  check(cudaStreamCreate(&impl_->stream), "cudaStreamCreate");

  const int32_t n = impl_->engine->getNbIOTensors();
  for (int32_t i = 0; i < n; ++i) {
    TensorInfo t;
    t.name = impl_->engine->getIOTensorName(i);
    t.is_input = impl_->engine->getTensorIOMode(t.name.c_str()) == nvinfer1::TensorIOMode::kINPUT;
    if (impl_->engine->getTensorDataType(t.name.c_str()) != nvinfer1::DataType::kFLOAT) {
      throw std::runtime_error("tensor " + t.name + " is not FP32 (build with --keep_io_types)");
    }
    const nvinfer1::Dims d = impl_->engine->getTensorShape(t.name.c_str());
    t.numel = 1;
    for (int32_t k = 0; k < d.nbDims; ++k) {
      if (d.d[k] < 0) throw std::runtime_error("dynamic shape not supported: " + t.name);
      t.shape.push_back(static_cast<int64_t>(d.d[k]));
      t.numel *= static_cast<size_t>(d.d[k]);
    }
    check(cudaMalloc(&t.device, t.numel * sizeof(float)), "cudaMalloc");
    if (!impl_->context->setTensorAddress(t.name.c_str(), t.device)) {
      throw std::runtime_error("setTensorAddress failed for " + t.name);
    }
    tensors_.push_back(t);
  }
}

TrtEngine::~TrtEngine() {
  for (auto& t : tensors_) cudaFree(t.device);
  if (impl_ && impl_->stream) cudaStreamDestroy(impl_->stream);
  // context, engine, runtime are released in reverse order of creation by Impl's members
  if (impl_) {
    impl_->context.reset();
    impl_->engine.reset();
    impl_->runtime.reset();
  }
}

const TensorInfo& TrtEngine::tensor(const std::string& name) const {
  for (const auto& t : tensors_) {
    if (t.name == name) return t;
  }
  throw std::runtime_error("unknown tensor " + name);
}

void TrtEngine::setInput(const std::string& name, const float* host, size_t n) {
  const TensorInfo& t = tensor(name);
  if (!t.is_input || n != t.numel) throw std::runtime_error("setInput: bad tensor or size for " + name);
  check(cudaMemcpyAsync(t.device, host, n * sizeof(float), cudaMemcpyHostToDevice, impl_->stream), "H2D");
}

void TrtEngine::enqueue() {
  if (!impl_->context->enqueueV3(impl_->stream)) throw std::runtime_error("enqueueV3 failed");
}

void TrtEngine::getOutput(const std::string& name, float* host, size_t n) {
  const TensorInfo& t = tensor(name);
  if (t.is_input || n != t.numel) throw std::runtime_error("getOutput: bad tensor or size for " + name);
  check(cudaMemcpyAsync(host, t.device, n * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream), "D2H");
  synchronize();
}

void TrtEngine::synchronize() { check(cudaStreamSynchronize(impl_->stream), "cudaStreamSynchronize"); }

int64_t TrtEngine::deviceMemoryBytes() const {
  return static_cast<int64_t>(impl_->engine->getDeviceMemorySizeV2());
}

}  // namespace rcf_fusion_trt
