# BANKAI — Build and Reproduction Notes

## Project scope

This repository contains BANKAI's Android source code,
JNI/C++ implementation, Kotlin application components,
Gradle configuration, and PAD-UFES-20 research scripts.

It is a source-code release for academic review,
not a complete standalone Android distribution.

## Android environment

The application was developed for ARM-based Android
hardware, using a Google Pixel 6 Pro for testing.

Technologies:
- Kotlin and Jetpack Compose
- ExecuTorch for Llama 3 and the skin classifier
- llama.cpp and libmtmd for SmolVLM2 inference
- JNI for communication between Kotlin and C++
- Vosk for offline speech recognition
- Android TextToSpeech
- ML Kit translation
- SQLite for the offline NHS directory

## Files not distributed

The following files are intentionally excluded:

- Precompiled llama.cpp / libmtmd libraries
- Downloaded Llama 3 and SmolVLM2 model files
- Vosk acoustic model files
- Trained skin-classifier model weights
- NHS SQLite dataset
- Original skin-image datasets
- APK builds, caches and signing keys

The native CMake configuration expects compatible
libllama.so and libmtmd.so libraries within the
relevant Android ABI directory under
app/src/main/jniLibs/.

Rebuilding the full application requires obtaining
or building those libraries and supplying the
compatible model files and other runtime assets.

Model and dataset licenses must be checked before
redistribution.

## Research limitations

The PAD-UFES-20 classifier is experimental.
Its outputs are not medical diagnoses.
Numerical parity between the Python reference
and the Android test remains unresolved.

## Offline functionality

Core inference features were tested on-device without
network connectivity. This should not be interpreted
as verification that every legacy source component
is network-disabled or that installation requires
no external dependency preparation.
