/**
 * OnnxOCR C API - Recognition-only build for PPU
 */

#ifndef ONNXOCR_API_H
#define ONNXOCR_API_H

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _WIN32
    #ifdef ONNXOCR_EXPORTS
        #define ONNXOCR_API __declspec(dllexport)
    #else
        #define ONNXOCR_API __declspec(dllimport)
    #endif
#else
    #define ONNXOCR_API __attribute__((visibility("default")))
#endif

typedef void* OcrHandle;

typedef struct {
    char* text;        // recognized text (UTF-8)
    float score;       // confidence
} OcrTextLine;

typedef struct {
    OcrTextLine* lines;
    int count;
} OcrResult;

typedef struct {
    const char* rec_model_path;      // recognition model path
    const char* rec_char_dict_path;  // dictionary file path
    int use_gpu;                     // 0=CPU, 1=GPU
    int gpu_id;                      // GPU device ID
    float drop_score;                // score threshold
} OcrConfig;

/**
 * Create OCR instance
 * @param config configuration
 * @return OCR handle, NULL on failure
 */
ONNXOCR_API OcrHandle ocr_create(const OcrConfig* config);

/**
 * Destroy OCR instance
 * @param handle OCR handle
 */
ONNXOCR_API void ocr_destroy(OcrHandle handle);

/**
 * Recognize text from image file
 * @param handle OCR handle
 * @param image_path image file path
 * @param result output result
 * @return 0 on success, non-zero on failure
 */
ONNXOCR_API int ocr_recognize_file(OcrHandle handle, const char* image_path, OcrResult* result);

/**
 * Recognize text from image buffer in memory
 * @param handle OCR handle
 * @param image_data image data (BGR format)
 * @param width image width
 * @param height image height
 * @param channels number of channels (3)
 * @param result output result
 * @return 0 on success, non-zero on failure
 */
ONNXOCR_API int ocr_recognize_buffer(OcrHandle handle, const unsigned char* image_data, 
                                      int width, int height, int channels, OcrResult* result);

/**
 * Free OCR result
 * @param result result pointer
 */
ONNXOCR_API void ocr_free_result(OcrResult* result);

/**
 * Get last error message
 * @return error message string
 */
ONNXOCR_API const char* ocr_get_last_error();

#ifdef __cplusplus
}
#endif

#endif // ONNXOCR_API_H
