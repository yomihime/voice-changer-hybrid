# Voice Changer Hybrid

[日本語](README.md) · [简体中文](README.zh-CN.md) · English

Hybrid is the real-time voice conversion engine for [Voice Changer](https://github.com/yomihime/voice-changer). **1.15.0** supports RVC v2 and Beatrice V2 rc.0.

## Getting started

1. Extract the [desktop package](https://github.com/yomihime/voice-changer/releases) and run `Start.bat`.
2. In Server, open Components, install Hybrid and the runtimes you need, then start the service.
3. In Client, select a model you have permission to use, choose your audio devices and start conversion.

Beatrice prefers OpenVINO CPU. You can also select integrated graphics, ONNX Runtime CPU or CUDA when available. Supply your own models and pretrained weights.

## Structure

- `hybrid_worker.py` and `transport.py` manage Host communication and sessions.
- `engine.py` and `stream.py` handle RVC inference and join audio blocks.
- `beatrice.py` and `beatrice_ov.py` run Beatrice ONNX models.

[Build and test](BUILD.md#en) · [Client](https://github.com/yomihime/voice-changer-client) · [License](LICENSE)
