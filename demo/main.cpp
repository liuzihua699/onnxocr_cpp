/**
 * Demo for libonnxocr.so (recognition-only)
 */

#include <iostream>
#include <cstring>
#include <chrono>
#include <opencv2/core/mat.hpp>
#include <opencv2/imgcodecs.hpp>
#include "onnxocr/onnxocr_api.h"

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cout << "Usage: " << argv[0] << " <image_path> [options]\n"
                  << "Options:\n"
                  << "  --rec_model <path>   Recognition model\n"
                  << "  --dict <path>        Dictionary file\n"
                  << "  --use_gpu            Use GPU\n";
        return 1;
    }
    
    OcrConfig config;
    std::memset(&config, 0, sizeof(config));
    config.rec_model_path = "models/rec.onnx";
    config.rec_char_dict_path = "models/ppocr_keys.txt";
    config.use_gpu = 0;
    config.gpu_id = 0;
    config.drop_score = 0.5f;
    
    const char* image_path = argv[1];
    
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--rec_model") == 0 && i + 1 < argc) {
            config.rec_model_path = argv[++i];
        } else if (std::strcmp(argv[i], "--dict") == 0 && i + 1 < argc) {
            config.rec_char_dict_path = argv[++i];
        } else if (std::strcmp(argv[i], "--use_gpu") == 0) {
            config.use_gpu = 1;
        }
    }
    
    std::cout << "Initializing OCR (rec-only)...\n";
    std::cout << "  GPU: " << (config.use_gpu ? "ON" : "OFF") << "\n";
    
    OcrHandle handle = ocr_create(&config);
    if (!handle) {
        std::cerr << "Failed to create OCR: " << ocr_get_last_error() << "\n";
        return 1;
    }
    
    std::cout << "Processing: " << image_path << "\n";
    
    OcrResult result;
    cv::Mat img = cv::imread(image_path);

    auto start = std::chrono::high_resolution_clock::now();
    int ret = ocr_recognize_buffer(handle, img.data, img.cols, img.rows, img.channels(), &result);
    auto end = std::chrono::high_resolution_clock::now();
    std::cout << "ocr_recognize_buffer cost="
              << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count()
              << "ms" << std::endl;
    
    if (ret != 0) {
        std::cerr << "OCR failed: " << ocr_get_last_error() << "\n";
        ocr_destroy(handle);
        return 1;
    }
    
    std::cout << "\n===== Results (" << result.count << " lines) =====\n";
    for (int i = 0; i < result.count; ++i) {
        std::cout << "[" << i + 1 << "] " << result.lines[i].text 
                  << " (score: " << result.lines[i].score << ")\n";
    }
    
    ocr_free_result(&result);
    ocr_destroy(handle);
    
    return 0;
}
