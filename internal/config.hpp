#pragma once

#include <string>
#include <array>

namespace onnxocr {

struct Config {
    bool use_gpu = false;
    int gpu_id = 0;
    
    std::string rec_model_path = "models/rec.onnx";
    std::string rec_char_dict_path = "models/ppocr_keys_v1.txt";
    std::array<int, 3> rec_image_shape = {3, 48, 320};
    int rec_batch_num = 6;
    bool use_space_char = true;
    
    float drop_score = 0.5f;
};

} // namespace onnxocr
