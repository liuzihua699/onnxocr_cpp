#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>

namespace onnxocr {
namespace preprocess {

// Normalize and copy a single image to CHW buffer
// Single-pass: x/127.5 - 1.0
inline void normalize_and_copy_to_chw(const cv::Mat& img, int imgH, int resized_w, int target_w,
                                       float* dst, int plane_size) {
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(resized_w, imgH));
    
    cv::Mat float_img;
    resized.convertTo(float_img, CV_32FC3, 1.0 / 127.5, -1.0);
    
    std::vector<cv::Mat> channels(3);
    cv::split(float_img, channels);
    
    for (int c = 0; c < 3; ++c) {
        for (int i = 0; i < imgH; ++i) {
            const float* row = channels[c].ptr<float>(i);
            std::memcpy(dst + c * plane_size + i * target_w, row, resized_w * sizeof(float));
        }
    }
}

inline int compute_resized_w(int img_rows, int img_cols, int imgH, int max_w) {
    float ratio = static_cast<float>(img_cols) / img_rows;
    int resized_w = static_cast<int>(std::ceil(imgH * ratio));
    resized_w = std::min(resized_w, max_w);
    return std::max(resized_w, 1);
}

inline std::pair<std::vector<float>, std::vector<int64_t>>
rec_preprocess_batch(const std::vector<cv::Mat>& imgs, int imgC, int imgH, int target_w) {
    int batch_size = static_cast<int>(imgs.size());
    int plane_size = imgH * target_w;
    int single_size = imgC * plane_size;
    
    std::vector<float> batch_data(batch_size * single_size, 0.0f);
    
    for (int b = 0; b < batch_size; ++b) {
        const cv::Mat& img = imgs[b];
        int resized_w = compute_resized_w(img.rows, img.cols, imgH, target_w);
        
        normalize_and_copy_to_chw(img, imgH, resized_w, target_w,
                                   batch_data.data() + b * single_size, plane_size);
    }
    
    return {std::move(batch_data), {batch_size, imgC, imgH, target_w}};
}

} // namespace preprocess
} // namespace onnxocr
