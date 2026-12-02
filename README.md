# BANKAI — Offline Multimodal AI for Android

University project: BANKAI, an on-device multimodal
Android assistant for ARM64 hardware.

## Features
- Llama 3 text interaction via ExecuTorch
- SmolVLM2 visual question answering via JNI and llama.cpp
- PAD-UFES-20 research classifier
- Offline Vosk speech recognition and Android TTS
- Multilingual text support
- Offline NHS facility directory

## Repository scope
This repository contains the selected Android application
source and PAD-UFES-20 research scripts.

Precompiled native libraries, trained model weights,
downloaded model files and NHS data are excluded pending
redistribution-rights and reproducibility review.

The repository is not yet a complete standalone build.
External libraries and required runtime assets must be
documented and provisioned appropriately.

## Acknowledgements
Built using the ExecuTorch LlamaDemo foundation.
Upstream licenses and third-party attributions must be
reviewed and retained before public distribution.

## Research limitation
Skin classifier output is experimental and must not be
used as a medical diagnosis. Numerical parity with the
PyTorch reference remains unresolved.
