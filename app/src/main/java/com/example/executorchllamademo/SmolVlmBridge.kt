package com.example.executorchllamademo

class SmolVlmBridge {

    external fun nativeStatus(): String

    external fun nativeResetCancel()

    external fun nativeCancel()

    external fun nativeTestModelLoad(
        modelPath: String,
        projectorPath: String
    ): String



    external fun nativeAnalyzeImage(
        modelPath: String,
        projectorPath: String,
        imagePath: String,
        question: String
    ): String

    companion object {
        init {
            System.loadLibrary("omp")
            System.loadLibrary("ggml-base")
            System.loadLibrary("ggml-cpu")
            System.loadLibrary("ggml")
            System.loadLibrary("llama")
            System.loadLibrary("mtmd")
            System.loadLibrary("smolvlm_jni")
        }
    }
}
