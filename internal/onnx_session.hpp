#pragma once

#include <onnxruntime_cxx_api.h>
#include <string>
#include <vector>
#include <memory>
#include <stdexcept>
#include <mutex>

namespace onnxocr {

// Global singleton Ort::Env to avoid repeated expensive initialization
inline Ort::Env& get_global_env() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "onnxocr");
    return env;
}

class OnnxSession {
public:
    OnnxSession() = default;
    ~OnnxSession() = default;
    
    void init(const std::string& model_path, bool use_gpu, int gpu_id) {
        Ort::SessionOptions session_options;
        // Use 0 to let ORT use all available cores
        session_options.SetIntraOpNumThreads(0);
        session_options.SetInterOpNumThreads(0);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        
#ifdef USE_CUDA
        if (use_gpu) {
            OrtCUDAProviderOptions cuda_options;
            cuda_options.device_id = gpu_id;
            session_options.AppendExecutionProvider_CUDA(cuda_options);
        }
#else
        (void)use_gpu;
        (void)gpu_id;
#endif
        
        try {
            session_ = std::make_unique<Ort::Session>(
                get_global_env(), model_path.c_str(), session_options);
        } catch (const Ort::Exception& e) {
            throw std::runtime_error("Failed to load ONNX model: " + std::string(e.what()));
        }
        
        // Cache memory info (thread-safe, immutable after creation)
        memory_info_ = std::make_unique<Ort::MemoryInfo>(
            Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault));
        
        // Retrieve input/output names
        Ort::AllocatorWithDefaultOptions allocator;
        
        size_t num_inputs = session_->GetInputCount();
        for (size_t i = 0; i < num_inputs; ++i) {
            auto name_ptr = session_->GetInputNameAllocated(i, allocator);
            input_names_.push_back(std::string(name_ptr.get()));
        }
        for (const auto& name : input_names_) {
            input_names_ptr_.push_back(name.c_str());
        }
        
        size_t num_outputs = session_->GetOutputCount();
        for (size_t i = 0; i < num_outputs; ++i) {
            auto name_ptr = session_->GetOutputNameAllocated(i, allocator);
            output_names_.push_back(std::string(name_ptr.get()));
        }
        for (const auto& name : output_names_) {
            output_names_ptr_.push_back(name.c_str());
        }
    }
    
    std::vector<Ort::Value> run(const std::vector<float>& input_data, 
                                 const std::vector<int64_t>& input_shape) {
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            *memory_info_,
            const_cast<float*>(input_data.data()),
            input_data.size(),
            input_shape.data(),
            input_shape.size()
        );
        
        return session_->Run(
            Ort::RunOptions{nullptr},
            input_names_ptr_.data(),
            &input_tensor, 1,
            output_names_ptr_.data(),
            output_names_ptr_.size()
        );
    }

private:
    std::unique_ptr<Ort::Session> session_;
    std::unique_ptr<Ort::MemoryInfo> memory_info_;
    std::vector<std::string> input_names_;
    std::vector<std::string> output_names_;
    std::vector<const char*> input_names_ptr_;
    std::vector<const char*> output_names_ptr_;
};

} // namespace onnxocr
