/**
 * Benchmark for libonnxocr.so (recognition-only)
 */

#include <iostream>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <thread>
#include <mutex>
#include <opencv2/core/mat.hpp>
#include <opencv2/imgcodecs.hpp>
#include "onnxocr/onnxocr_api.h"

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cout << "Usage: " << argv[0] << " <image_path> [num_threads]\n";
        return 1;
    }

    const char* image_path = argv[1];
    const int num_threads = (argc > 2) ? std::atoi(argv[2]) : std::thread::hardware_concurrency();
    const int WARMUP_ROUNDS = 10;
    const int TEST_ROUNDS = 100;

    cv::Mat img = cv::imread(image_path);
    if (img.empty()) {
        std::cerr << "Failed to load image: " << image_path << "\n";
        return 1;
    }

    OcrConfig config;
    std::memset(&config, 0, sizeof(config));
    config.rec_model_path = "models/rec.onnx";
    config.rec_char_dict_path = "models/ppocr_keys.txt";
    config.use_gpu = 0;
    config.gpu_id = 0;
    config.drop_score = 0.5f;

    OcrHandle handle = ocr_create(&config);
    if (!handle) {
        std::cerr << "Failed to create OCR: " << ocr_get_last_error() << "\n";
        return 1;
    }

    // Warmup
    for (int i = 0; i < WARMUP_ROUNDS; ++i) {
        OcrResult result;
        ocr_recognize_buffer(handle, img.data, img.cols, img.rows, img.channels(), &result);
        ocr_free_result(&result);
    }

    std::vector<double> all_latencies;
    std::mutex mtx;

    auto start_total = std::chrono::high_resolution_clock::now();

    std::vector<std::thread> threads;
    for (int t = 0; t < num_threads; ++t) {
        threads.emplace_back([&]() {
            std::vector<double> local_latencies;
            local_latencies.reserve(TEST_ROUNDS);

            for (int i = 0; i < TEST_ROUNDS; ++i) {
                auto t0 = std::chrono::high_resolution_clock::now();
                OcrResult result;
                ocr_recognize_buffer(handle, img.data, img.cols, img.rows, img.channels(), &result);
                ocr_free_result(&result);
                auto t1 = std::chrono::high_resolution_clock::now();
                local_latencies.push_back(std::chrono::duration<double>(t1 - t0).count());
            }

            std::lock_guard<std::mutex> lock(mtx);
            all_latencies.insert(all_latencies.end(), local_latencies.begin(), local_latencies.end());
        });
    }

    for (auto& th : threads) th.join();

    auto end_total = std::chrono::high_resolution_clock::now();
    double total_time = std::chrono::duration<double>(end_total - start_total).count();

    std::sort(all_latencies.begin(), all_latencies.end());

    double avg = 0.0;
    for (double lat : all_latencies) avg += lat;
    avg /= all_latencies.size();

    double p50 = all_latencies[all_latencies.size() / 2];
    double p95 = all_latencies[static_cast<size_t>(all_latencies.size() * 0.95)];
    double p99 = all_latencies[static_cast<size_t>(all_latencies.size() * 0.99)];
    double min_lat = all_latencies[0];
    double max_lat = all_latencies[all_latencies.size() - 1];
    double qps = (num_threads * TEST_ROUNDS) / total_time;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Threads: " << num_threads << "\n";
    std::cout << "Rounds: " << (num_threads * TEST_ROUNDS) << "\n";
    std::cout << "Avg:  " << (avg * 1000) << " ms\n";
    std::cout << "P50:  " << (p50 * 1000) << " ms\n";
    std::cout << "P95:  " << (p95 * 1000) << " ms\n";
    std::cout << "P99:  " << (p99 * 1000) << " ms\n";
    std::cout << "Min:  " << (min_lat * 1000) << " ms\n";
    std::cout << "Max:  " << (max_lat * 1000) << " ms\n";
    std::cout << "QPS:  " << qps << "\n";

    ocr_destroy(handle);
    return 0;
}
