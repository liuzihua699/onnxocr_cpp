#pragma once

#include <opencv2/opencv.hpp>
#include <memory>
#include "config.hpp"
#include "types.hpp"
#include "recognizer.hpp"

namespace onnxocr {

class TextSystem {
public:
    TextSystem(const Config& config) 
        : config_(std::make_shared<const Config>(config)) {
        recognizer_ = std::make_unique<TextRecognizer>(config_);
    }
    
    OCRResult operator()(const cv::Mat& img) {
        if (img.empty()) {
            return {};
        }
        
        std::vector<cv::Mat> img_list = {img};
        return (*recognizer_)(img_list);
    }
    
    std::vector<RecResult> recognize(const std::vector<cv::Mat>& img_list) {
        return (*recognizer_)(img_list);
    }

private:
    std::shared_ptr<const Config> config_;
    std::unique_ptr<TextRecognizer> recognizer_;
};

} // namespace onnxocr
