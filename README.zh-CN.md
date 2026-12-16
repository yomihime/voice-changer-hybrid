# Voice Changer Hybrid

[日本語](README.md) · 简体中文 · [English](README.en.md)

[Voice Changer](https://github.com/yomihime/voice-changer) 的实时变声引擎。**1.15.0** 支持 RVC v2 和 Beatrice V2 rc.0。

## 使用

1. 解压[桌面版](https://github.com/yomihime/voice-changer/releases)，运行 `Start.bat`。
2. 在 Server 的组件页安装 Hybrid 和所需运行环境，启动服务。
3. 在 Client 选择有使用权的模型及音频设备，开始变声。

Beatrice 优先使用 OpenVINO CPU，也可按设备和环境选择核显、ONNX Runtime CPU 或 CUDA。模型和预训练权重需另行准备。

## 结构

- `hybrid_worker.py` 和 `transport.py` 负责 Host 通信和会话管理。
- `engine.py` 和 `stream.py` 负责 RVC 推理与音频拼接。
- `beatrice.py` 和 `beatrice_ov.py` 负责 Beatrice ONNX 推理。

[构建与测试](BUILD.md#zh) · [客户端](https://github.com/yomihime/voice-changer-client) · [许可证](LICENSE)
