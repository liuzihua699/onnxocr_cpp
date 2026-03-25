#pragma once

#include <opencv2/opencv.hpp>
#include <memory>
#include "config.hpp"
#include "types.hpp"
#include "onnx_session.hpp"
#include "preprocess.hpp"
#include "db_postprocess.hpp"
#include "utils.hpp"

namespace onnxocr {

class TextDetector {
public:
    TextDetector(std::shared_ptr<const Config> config) : config_(std::move(config)) {
        session_.init(config_->det_model_path, config_->use_gpu, config_->gpu_id);
        
        postprocess_ = std::make_unique<postprocess::DBPostProcess>(
            config_->det_db_thresh,
            config_->det_db_box_thresh,
            1000,
            config_->det_db_unclip_ratio,
            config_->use_dilation,
            config_->det_db_score_mode,
            config_->det_box_type
        );
    }
    
    std::vector<Box> operator()(const cv::Mat& img) {
        if (img.empty()) {
            return {};
        }
        
        auto prep_result = preprocess::det_preprocess(
            img, config_->det_limit_side_len, config_->det_limit_type);
        
        auto outputs = session_.run(prep_result.data, prep_result.shape);
        
        const float* output_data = outputs[0].GetTensorData<float>();
        auto output_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        int height = static_cast<int>(output_shape[2]);
        int width = static_cast<int>(output_shape[3]);
        
        auto boxes = (*postprocess_)(output_data, height, width,
                                      prep_result.src_h, prep_result.src_w);
        
        std::vector<Box> filtered_boxes;
        filtered_boxes.reserve(boxes.size());
        for (auto& box : boxes) {
            box = utils::order_points_clockwise(box);
            box = utils::clip_box(box, img.rows, img.cols);
            
            float w = static_cast<float>(cv::norm(box[0] - box[1]));
            float h = static_cast<float>(cv::norm(box[0] - box[3]));
            if (w > 3 && h > 3) {
                filtered_boxes.push_back(box);
            }
        }
        
        return filtered_boxes;
    }

private:
    std::shared_ptr<const Config> config_;
    OnnxSession session_;
    std::unique_ptr<postprocess::DBPostProcess> postprocess_;
};

} // namespace onnxocr
