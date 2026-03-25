#pragma once

#include <opencv2/opencv.hpp>
#include <memory>
#include "config.hpp"
#include "types.hpp"
#include "utils.hpp"
#include "detector.hpp"
#include "recognizer.hpp"
#include "classifier.hpp"

namespace onnxocr {

class TextSystem {
public:
    TextSystem(const Config& config) 
        : config_(std::make_shared<const Config>(config)) {
        detector_ = std::make_unique<TextDetector>(config_);
        recognizer_ = std::make_unique<TextRecognizer>(config_);
        
        if (config_->use_angle_cls) {
            classifier_ = std::make_unique<TextClassifier>(config_);
        }
    }
    
    // Full OCR: detect + classify(optional) + recognize
    OCRResult operator()(const cv::Mat& img, bool use_cls = true) {
        if (img.empty()) {
            return {};
        }
        
        auto boxes = (*detector_)(img);
        
        if (boxes.empty()) {
            return {};
        }
        
        boxes = utils::sorted_boxes(boxes);
        
        // Crop text regions
        std::vector<cv::Mat> img_crop_list;
        img_crop_list.reserve(boxes.size());
        for (const auto& box : boxes) {
            cv::Mat crop = utils::get_rotate_crop_image(img, box);
            if (!crop.empty()) {
                img_crop_list.push_back(std::move(crop));
            }
        }
        
        if (img_crop_list.empty()) {
            return {};
        }
        
        // Classify (optional)
        if (config_->use_angle_cls && use_cls && classifier_) {
            auto [rotated_imgs, cls_results] = (*classifier_)(img_crop_list);
            img_crop_list = std::move(rotated_imgs);
        }
        
        // Recognize
        auto rec_results = (*recognizer_)(img_crop_list);
        
        // Assemble results
        OCRResult results;
        results.reserve(boxes.size());
        
        size_t min_size = std::min(boxes.size(), rec_results.size());
        for (size_t i = 0; i < min_size; ++i) {
            if (rec_results[i].score >= config_->drop_score) {
                results.push_back({boxes[i], std::move(rec_results[i].text), rec_results[i].score});
            }
        }
        
        return results;
    }
    
    std::vector<Box> detect(const cv::Mat& img) {
        if (img.empty()) {
            return {};
        }
        return (*detector_)(img);
    }
    
    std::vector<RecResult> recognize(const std::vector<cv::Mat>& img_list) {
        return (*recognizer_)(img_list);
    }
    
    std::pair<std::vector<cv::Mat>, std::vector<ClsResult>> classify(std::vector<cv::Mat> img_list) {
        if (classifier_) {
            return (*classifier_)(std::move(img_list));
        }
        return {img_list, {}};
    }

private:
    std::shared_ptr<const Config> config_;
    std::unique_ptr<TextDetector> detector_;
    std::unique_ptr<TextRecognizer> recognizer_;
    std::unique_ptr<TextClassifier> classifier_;
};

} // namespace onnxocr
