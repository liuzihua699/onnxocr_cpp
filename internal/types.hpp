#pragma once

#include <string>
#include <vector>

namespace onnxocr {

struct RecResult {
    std::string text;
    float score;
};

using OCRResult = std::vector<RecResult>;

} // namespace onnxocr
