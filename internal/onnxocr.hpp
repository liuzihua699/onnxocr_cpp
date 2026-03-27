#pragma once

/**
 * OnnxOCR - Header-Only C++ OCR Library based on ONNX Runtime
 * 
 * Recognition-only build for PPU.
 * 
 * Usage:
 * 
 *   #include "onnxocr/onnxocr.hpp"
 *   
 *   onnxocr::Config config;
 *   config.rec_model_path = "models/rec.onnx";
 *   config.rec_char_dict_path = "models/ppocr_keys.txt";
 *   
 *   onnxocr::OCR ocr(config);
 *   
 *   cv::Mat img = cv::imread("test.jpg");
 *   auto results = ocr(img);
 *   
 *   for (const auto& r : results) {
 *       std::cout << r.text << " [" << r.score << "]" << std::endl;
 *   }
 */

#include "types.hpp"
#include "config.hpp"
#include "preprocess.hpp"
#include "ctc_postprocess.hpp"
#include "onnx_session.hpp"
#include "recognizer.hpp"
#include "text_system.hpp"

namespace onnxocr {

using OCR = TextSystem;

} // namespace onnxocr
