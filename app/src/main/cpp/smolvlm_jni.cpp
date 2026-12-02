#include <jni.h>
#include <string>
#include <mutex>
#include <atomic>
#include <stdexcept>
#include <exception>
#include <chrono>

#include <android/log.h>

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <vector>
#include <memory>

#define LOG_TAG "SMOLVLM_NATIVE"

#define LOGI(...) \
    __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

#define LOGE(...) \
    __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

static std::mutex g_model_mutex;
static std::atomic<bool> g_cancel_requested{false};


extern "C" JNIEXPORT void JNICALL
Java_com_example_executorchllamademo_SmolVlmBridge_nativeResetCancel(
    JNIEnv*, jobject
) {
    g_cancel_requested.store(false, std::memory_order_release);
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_executorchllamademo_SmolVlmBridge_nativeCancel(
    JNIEnv*, jobject
) {
    g_cancel_requested.store(true, std::memory_order_release);
    LOGI("SMOLVLM_CANCEL_REQUESTED");
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_example_executorchllamademo_SmolVlmBridge_nativeStatus(
    JNIEnv* env,
    jobject
) {
    const char* systemInfo = llama_print_system_info();

    std::string result = "SmolVLM2 llama.cpp linked successfully: ";

    result += systemInfo != nullptr
        ? systemInfo
        : "System information unavailable";

    return env->NewStringUTF(result.c_str());
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_example_executorchllamademo_SmolVlmBridge_nativeTestModelLoad(
    JNIEnv* env,
    jobject,
    jstring modelPath,
    jstring projectorPath
) {
    if (modelPath == nullptr || projectorPath == nullptr) {
        return env->NewStringUTF("ERROR: Missing model path");
    }

    std::lock_guard<std::mutex> lock(g_model_mutex);

    const char* modelChars =
        env->GetStringUTFChars(modelPath, nullptr);

    if (modelChars == nullptr) {
        return nullptr;
    }

    const char* projectorChars =
        env->GetStringUTFChars(projectorPath, nullptr);

    if (projectorChars == nullptr) {
        env->ReleaseStringUTFChars(modelPath, modelChars);
        return nullptr;
    }

    std::string modelFile(modelChars);
    std::string projectorFile(projectorChars);

    env->ReleaseStringUTFChars(modelPath, modelChars);
    env->ReleaseStringUTFChars(projectorPath, projectorChars);

    LOGI("Starting SmolVLM2 native model loading");

    llama_model* model = nullptr;
    mtmd_context* vision = nullptr;
    bool backendInitialized = false;

    std::string result;

    try {
        llama_backend_init();
        backendInitialized = true;

        llama_model_params modelParams =
            llama_model_default_params();

        modelParams.n_gpu_layers = 0;

        model = llama_model_load_from_file(
            modelFile.c_str(),
            modelParams
        );

        if (model == nullptr) {
            result = "ERROR: Failed to load SmolVLM2 GGUF model";
        } else {
            LOGI("Language model loaded successfully");

            mtmd_context_params visionParams =
                mtmd_context_params_default();

            visionParams.use_gpu = false;
            visionParams.n_threads = 4;
            visionParams.warmup = false;

            vision = mtmd_init_from_file(
                projectorFile.c_str(),
                model,
                visionParams
            );

            if (vision == nullptr) {
                result = "ERROR: Failed to initialize vision projector";
            } else {
                result = "SUCCESS: SmolVLM2 model and vision projector loaded";
                LOGI("%s", result.c_str());
            }
        }
    } catch (const std::exception& e) {
        result = std::string("ERROR: ") + e.what();
        LOGE("%s", result.c_str());
    } catch (...) {
        result = "ERROR: Unknown native exception";
        LOGE("%s", result.c_str());
    }

    if (vision != nullptr) {
        mtmd_free(vision);
        vision = nullptr;
    }

    if (model != nullptr) {
        llama_model_free(model);
        model = nullptr;
    }

    if (backendInitialized) {
        llama_backend_free();
    }

    LOGI("SmolVLM2 native loading test finished");

    return env->NewStringUTF(result.c_str());
}


extern "C" JNIEXPORT jstring JNICALL
Java_com_example_executorchllamademo_SmolVlmBridge_nativeAnalyzeImage(
    JNIEnv* env,
    jobject,
    jstring modelPath,
    jstring projectorPath,
    jstring imagePath,
    jstring question
) {
    if (!modelPath || !projectorPath || !imagePath || !question) {
        return env->NewStringUTF("ERROR: Missing inference input");
    }

    const char* modelChars = env->GetStringUTFChars(modelPath, nullptr);
    if (!modelChars) return nullptr;

    const char* projectorChars =
        env->GetStringUTFChars(projectorPath, nullptr);
    if (!projectorChars) {
        env->ReleaseStringUTFChars(modelPath, modelChars);
        return nullptr;
    }

    const char* imageChars = env->GetStringUTFChars(imagePath, nullptr);
    if (!imageChars) {
        env->ReleaseStringUTFChars(modelPath, modelChars);
        env->ReleaseStringUTFChars(projectorPath, projectorChars);
        return nullptr;
    }

    const char* questionChars = env->GetStringUTFChars(question, nullptr);
    if (!questionChars) {
        env->ReleaseStringUTFChars(modelPath, modelChars);
        env->ReleaseStringUTFChars(projectorPath, projectorChars);
        env->ReleaseStringUTFChars(imagePath, imageChars);
        return nullptr;
    }

    std::string modelFile(modelChars);
    std::string projectorFile(projectorChars);
    std::string imageFile(imageChars);
    std::string userQuestion(questionChars);

    env->ReleaseStringUTFChars(modelPath, modelChars);
    env->ReleaseStringUTFChars(projectorPath, projectorChars);
    env->ReleaseStringUTFChars(imagePath, imageChars);
    env->ReleaseStringUTFChars(question, questionChars);

    std::lock_guard<std::mutex> lock(g_model_mutex);

    llama_model* model = nullptr;
    llama_context* lctx = nullptr;
    mtmd_context* vision = nullptr;
    mtmd_bitmap* bitmap = nullptr;
    mtmd_input_chunks* chunks = nullptr;
    llama_sampler* sampler = nullptr;

    bool backendInitialized = false;
    std::string result;

    using PerfClock = std::chrono::steady_clock;
    const auto inferenceStart = PerfClock::now();

    auto perfMs = [](PerfClock::time_point start) -> long long {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            PerfClock::now() - start
        ).count();
    };

    PerfClock::time_point stageStart;

    auto ensureNotCancelled = []() {
        if (g_cancel_requested.load(std::memory_order_acquire)) {
            throw std::runtime_error("SMOLVLM_CANCELLED");
        }
    };

    try {
        ensureNotCancelled();
        LOGI("SmolVLM2 image inference started");

        llama_backend_init();
        backendInitialized = true;

        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;

        stageStart = PerfClock::now();
        model = llama_model_load_from_file(
            modelFile.c_str(), mp
        );
        LOGI("SMOLVLM_PERF model_load_ms=%lld", perfMs(stageStart));
        ensureNotCancelled();

        if (!model) {
            result = "ERROR: Language model loading failed";
        } else {
            llama_context_params cp =
                llama_context_default_params();

            cp.n_ctx = 2048;
            cp.n_batch = 512;
            cp.n_ubatch = 512;
            cp.n_threads = 4;
            cp.n_threads_batch = 4;

            stageStart = PerfClock::now();
            lctx = llama_init_from_model(model, cp);
            LOGI("SMOLVLM_PERF context_init_ms=%lld", perfMs(stageStart));
            ensureNotCancelled();

            if (!lctx) {
                result = "ERROR: Llama context initialization failed";
            } else {
                mtmd_context_params vp =
                    mtmd_context_params_default();

                vp.use_gpu = false;
                vp.n_threads = 4;
                vp.warmup = false;

                stageStart = PerfClock::now();
                vision = mtmd_init_from_file(
                    projectorFile.c_str(), model, vp
                );
                LOGI("SMOLVLM_PERF vision_init_ms=%lld", perfMs(stageStart));
                ensureNotCancelled();

                if (!vision) {
                    result = "ERROR: Vision projector initialization failed";
                } else {
                    stageStart = PerfClock::now();
                    auto imageResult =
                        mtmd_helper_bitmap_init_from_file(
                            vision,
                            imageFile.c_str(),
                            false,
                            mtmd_helper_init_opt_default()
                        );

                    bitmap = imageResult.bitmap;
                    LOGI("SMOLVLM_PERF image_decode_ms=%lld", perfMs(stageStart));
                    ensureNotCancelled();

                    if (!bitmap) {
                        result = "ERROR: Image decoding failed";
                    } else {
                        std::string content =
                            std::string(mtmd_default_marker()) +
                            userQuestion;

                        llama_chat_message message = {
                            "user",
                            content.c_str()
                        };

                        const char* tmpl =
                            llama_model_chat_template(model, nullptr);

                        if (!tmpl) {
                            result = "ERROR: Model chat template unavailable";
                        } else {
                            int32_t needed =
                                llama_chat_apply_template(
                                    tmpl, &message, 1, true, nullptr, 0
                                );

                            if (needed <= 0 || needed > 65536) {
                                result = "ERROR: Chat template formatting failed";
                            } else {
                                std::vector<char> formatted(
                                    static_cast<size_t>(needed) + 1, '\0'
                                );

                                int32_t written =
                                    llama_chat_apply_template(
                                        tmpl, &message, 1, true,
                                        formatted.data(),
                                        static_cast<int32_t>(formatted.size())
                                    );

                                if (written < 0 || written > needed) {
                                    result = "ERROR: Chat template output invalid";
                                } else {
                                    mtmd_input_text input = {
                                        formatted.data(),
                                        static_cast<size_t>(written),
                                        true,
                                        true
                                    };

                                    chunks = mtmd_input_chunks_init();

                                    if (!chunks) {
                                        result = "ERROR: Chunk allocation failed";
                                    } else {
                                        const mtmd_bitmap* bitmaps[] = {
                                            bitmap
                                        };

                                        stageStart = PerfClock::now();
                                        int32_t tokenResult =
                                            mtmd_tokenize(
                                                vision,
                                                chunks,
                                                &input,
                                                bitmaps,
                                                1
                                            );

                                        LOGI("SMOLVLM_PERF tokenize_ms=%lld", perfMs(stageStart));
                                        ensureNotCancelled();
                                        if (tokenResult != 0) {
                                            result =
                                                "ERROR: Multimodal tokenization failed: " +
                                                std::to_string(tokenResult);
                                        } else {
                                            llama_pos nPast = 0;

                                            stageStart = PerfClock::now();
                                            int32_t evalResult = 0;
                                            const size_t chunkCount =
                                                mtmd_input_chunks_size(chunks);

                                            LOGI("SMOLVLM_PERF chunk_count=%zu",
                                                 chunkCount);

                                            for (size_t chunkIndex = 0;
                                                 chunkIndex < chunkCount;
                                                 ++chunkIndex) {

                                                ensureNotCancelled();
                                                const mtmd_input_chunk* chunk =
                                                    mtmd_input_chunks_get(
                                                        chunks, chunkIndex
                                                    );

                                                const int chunkType =
                                                    static_cast<int>(
                                                        mtmd_input_chunk_get_type(chunk)
                                                    );

                                                const size_t chunkTokens =
                                                    mtmd_input_chunk_get_n_tokens(chunk);

                                                LOGI(
                                                    "SMOLVLM_PERF chunk_start index=%zu type=%d tokens=%zu",
                                                    chunkIndex,
                                                    chunkType,
                                                    chunkTokens
                                                );

                                                const auto chunkStart =
                                                    PerfClock::now();

                                                const bool lastChunk =
                                                    chunkIndex + 1 == chunkCount;

                                                evalResult =
                                                    mtmd_helper_eval_chunk_single(
                                                        vision,
                                                        lctx,
                                                        chunk,
                                                        nPast,
                                                        0,
                                                        512,
                                                        lastChunk,
                                                        &nPast
                                                    );

                                                LOGI(
                                                    "SMOLVLM_PERF chunk_end index=%zu type=%d tokens=%zu ms=%lld result=%d",
                                                    chunkIndex,
                                                    chunkType,
                                                    chunkTokens,
                                                    perfMs(chunkStart),
                                                    evalResult
                                                );

                                                if (evalResult != 0) {
                                                    break;
                                                }
                                            }

                                            LOGI("SMOLVLM_PERF eval_ms=%lld", perfMs(stageStart));
                                            ensureNotCancelled();
                                            if (evalResult != 0) {
                                                result =
                                                    "ERROR: Multimodal evaluation failed: " +
                                                    std::to_string(evalResult);
                                            } else {
                                                sampler =
                                                    llama_sampler_init_greedy();

                                                const llama_vocab* vocab =
                                                    llama_model_get_vocab(model);

                                                if (!sampler || !vocab) {
                                                    result =
                                                        "ERROR: Sampler initialization failed";
                                                } else {
                                                    std::string answer;

                                                    for (int i = 0; i < 128; ++i) {
                                                        ensureNotCancelled();
                                                        llama_token token =
                                                            llama_sampler_sample(
                                                                sampler, lctx, -1
                                                            );

                                                        if (llama_vocab_is_eog(
                                                                vocab, token)) {
                                                            break;
                                                        }

                                                        char piece[1024];

                                                        int32_t len =
                                                            llama_token_to_piece(
                                                                vocab,
                                                                token,
                                                                piece,
                                                                sizeof(piece),
                                                                0,
                                                                false
                                                            );

                                                        if (len > 0 &&
                                                            len <= static_cast<int32_t>(
                                                                sizeof(piece))) {
                                                            answer.append(piece, len);
                                                        }

                                                        llama_sampler_accept(
                                                            sampler, token
                                                        );

                                                        llama_batch batch =
                                                            llama_batch_get_one(
                                                                &token, 1
                                                            );

                                                        int32_t decodeResult =
                                                            llama_decode(
                                                                lctx, batch
                                                            );

                                                        if (decodeResult != 0) {
                                                            result =
                                                                "ERROR: Token decoding failed";
                                                            break;
                                                        }
                                                    }

                                                    ensureNotCancelled();
                                                    if (result.empty()) {
                                                        result = answer.empty()
                                                            ? "ERROR: Model generated an empty response"
                                                            : answer;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    } catch (const std::exception& e) {
        if (std::string(e.what()) == "SMOLVLM_CANCELLED") {
            result = "Generation stopped by user.";
            LOGI("SMOLVLM_CANCELLED: native inference interrupted");
        } else {
            result = std::string("ERROR: ") + e.what();
            LOGE("%s", result.c_str());
        }
    } catch (...) {
        result = "ERROR: Unknown native inference exception";
        LOGE("%s", result.c_str());
    }

    if (sampler) llama_sampler_free(sampler);
    if (chunks) mtmd_input_chunks_free(chunks);
    if (bitmap) mtmd_bitmap_free(bitmap);
    if (vision) mtmd_free(vision);
    if (lctx) llama_free(lctx);
    if (model) llama_model_free(model);
    if (backendInitialized) llama_backend_free();

    g_cancel_requested.store(false, std::memory_order_release);

    LOGI("SMOLVLM_PERF total_ms=%lld", perfMs(inferenceStart));
    LOGI("SmolVLM2 image inference finished: %zu response bytes",
         result.size());

    return env->NewStringUTF(result.c_str());
}
