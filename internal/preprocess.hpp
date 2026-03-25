#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>

namespace onnxocr {
namespace preprocess {

// Detection preprocess result
struct DetPreprocessResult {
    std::vector<float> data;
    std::vector<int64_t> shape;
    float ratio_h;
    float ratio_w;
    int src_h;
    int src_w;
};

// Copy split channels to CHW contiguous buffer using memcpy per row
inline void channels_to_chw(const std::vector<cv::Mat>& channels,
                            float* dst, int height, int width,
                            const int* channel_order, int num_channels) {
    for (int c = 0; c < num_channels; ++c) {
        int src_c = channel_order[c];
        const int plane_offset = c * height * width;
        for (int i = 0; i < height; ++i) {
            const float* row = channels[src_c].ptr<float>(i);
            std::memcpy(dst + plane_offset + i * width, row, width * sizeof(float));
        }
    }
}

// Detection preprocess
inline DetPreprocessResult det_preprocess(const cv::Mat& img, 
                                          int limit_side_len,
                                          const std::string& limit_type) {
    DetPreprocessResult result;
    result.src_h = img.rows;
    result.src_w = img.cols;
    
    int h = img.rows, w = img.cols;
    float ratio = 1.0f;
    
    if (limit_type == "max") {
        if (std::max(h, w) > limit_side_len) {
            ratio = static_cast<float>(limit_side_len) / std::max(h, w);
        }
    } else if (limit_type == "min") {
        if (std::min(h, w) < limit_side_len) {
            ratio = static_cast<float>(limit_side_len) / std::min(h, w);
        }
    } else {
        ratio = static_cast<float>(limit_side_len) / std::max(h, w);
    }
    
    int resize_h = static_cast<int>(h * ratio);
    int resize_w = static_cast<int>(w * ratio);
    
    // Align to multiples of 32
    resize_h = std::max(static_cast<int>(std::round(resize_h / 32.0) * 32), 32);
    resize_w = std::max(static_cast<int>(std::round(resize_w / 32.0) * 32), 32);
    
    result.ratio_h = static_cast<float>(resize_h) / h;
    result.ratio_w = static_cast<float>(resize_w) / w;
    
    // Resize
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(resize_w, resize_h));
    
    // Convert to float32 and scale by 1/255 in one pass
    cv::Mat float_img;
    resized.convertTo(float_img, CV_32FC3, 1.0 / 255.0);
    
    // Split channels and normalize with (x - mean) / std in-place
    // BGR order: mean=[0.406, 0.456, 0.485], std=[0.225, 0.224, 0.229]
    std::vector<cv::Mat> channels(3);
    cv::split(float_img, channels);
    
    // In-place normalize: subtract then multiply (faster than divide)
    constexpr float mean[] = {0.406f, 0.456f, 0.485f};
    constexpr float inv_std[] = {1.0f / 0.225f, 1.0f / 0.224f, 1.0f / 0.229f};
    
    for (int i = 0; i < 3; ++i) {
        channels[i] -= mean[i];
        channels[i] *= inv_std[i];
    }
    
    // HWC -> CHW (BGR->RGB: channel order 2,1,0)
    result.shape = {1, 3, static_cast<int64_t>(resize_h), static_cast<int64_t>(resize_w)};
    result.data.resize(3 * resize_h * resize_w);
    
    const int bgr2rgb[] = {2, 1, 0};
    channels_to_chw(channels, result.data.data(), resize_h, resize_w, bgr2rgb, 3);
    
    return result;
}

// Normalize and copy a single image to CHW buffer (for rec/cls)
// Combines: convertTo + /255 - 0.5 / 0.5 => convertTo(alpha=1/127.5, beta=-1.0)
inline void normalize_and_copy_to_chw(const cv::Mat& img, int imgH, int resized_w, int target_w,
                                       float* dst, int plane_size) {
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(resized_w, imgH));
    
    // Single-pass normalization: x/127.5 - 1.0
    cv::Mat float_img;
    resized.convertTo(float_img, CV_32FC3, 1.0 / 127.5, -1.0);
    
    // Split and copy with memcpy per row
    std::vector<cv::Mat> channels(3);
    cv::split(float_img, channels);
    
    for (int c = 0; c < 3; ++c) {
        for (int i = 0; i < imgH; ++i) {
            const float* row = channels[c].ptr<float>(i);
            std::memcpy(dst + c * plane_size + i * target_w, row, resized_w * sizeof(float));
        }
    }
}

// Compute resized width for rec/cls
inline int compute_resized_w(int img_rows, int img_cols, int imgH, int max_w) {
    float ratio = static_cast<float>(img_cols) / img_rows;
    int resized_w = static_cast<int>(std::ceil(imgH * ratio));
    resized_w = std::min(resized_w, max_w);
    return std::max(resized_w, 1);
}

// Batch recognition preprocess
inline std::pair<std::vector<float>, std::vector<int64_t>>
rec_preprocess_batch(const std::vector<cv::Mat>& imgs, int imgC, int imgH, int target_w) {
    int batch_size = static_cast<int>(imgs.size());
    int plane_size = imgH * target_w;
    int single_size = imgC * plane_size;
    
    // Allocate zero-initialized buffer
    std::vector<float> batch_data(batch_size * single_size, 0.0f);
    
    for (int b = 0; b < batch_size; ++b) {
        const cv::Mat& img = imgs[b];
        int resized_w = compute_resized_w(img.rows, img.cols, imgH, target_w);
        
        normalize_and_copy_to_chw(img, imgH, resized_w, target_w,
                                   batch_data.data() + b * single_size, plane_size);
    }
    
    return {std::move(batch_data), {batch_size, imgC, imgH, target_w}};
}

// Batch classification preprocess
inline std::pair<std::vector<float>, std::vector<int64_t>>
cls_preprocess_batch(const std::vector<cv::Mat>& imgs, int imgC, int imgH, int imgW) {
    int batch_size = static_cast<int>(imgs.size());
    int plane_size = imgH * imgW;
    int single_size = imgC * plane_size;
    
    std::vector<float> batch_data(batch_size * single_size, 0.0f);
    
    for (int b = 0; b < batch_size; ++b) {
        const cv::Mat& img = imgs[b];
        int resized_w = compute_resized_w(img.rows, img.cols, imgH, imgW);
        
        normalize_and_copy_to_chw(img, imgH, resized_w, imgW,
                                   batch_data.data() + b * single_size, plane_size);
    }
    
    return {std::move(batch_data), {batch_size, imgC, imgH, imgW}};
}

} // namespace preprocess
} // namespace onnxocr
