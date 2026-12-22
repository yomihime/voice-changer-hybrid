# Voice Changer Hybrid

[日本語](README.md) · 简体中文 · [English](README.en.md)

Hybrid 是 [Voice Changer](https://github.com/yomihime/voice-changer) 的实时变声引擎。手里有喜欢的音色了？看一眼文件名末尾的 PTH、ONNX 或 ZIP，就知道从哪里开始啦。

**Hybrid 1.19.0-rc.2** 要求 Client 1.0.0-rc.2 或更高版本。要使用新功能，先更新到 [Desktop RC 4](https://github.com/yomihime/voice-changer/releases/tag/v1.0.0-rc.4)，再到 Server「组件」选择 Hybrid、**TensorRT-RTX** 和 **PyTorch CUDA**。RTX 加速适用于兼容的 Ampere 及更新架构。RTX 20 系等显卡请选兼容的 PyTorch CUDA。

在 Client 选「自动」搭配超级质量 A、质量 E、均衡 D、性能 F 或超级性能 G，优先使用 TensorRT-RTX。适用于 48 kHz、带 F0 的标准 RVC v2 PTH。请使用默认嵌入器，开启 CUDA Graph，关闭音高微批。A 档的额外推理时间最长可设为 10 秒。

首次运行会保留原始 PTH，转换和编译后复用本机缓存。准备失败时会回到 PyTorch CUDA。也可以手选 PyTorch CUDA，直接读取原始 PTH。

Hybrid 的 RVC 优化了显存使用，也减轻了 CPU 和 Intel 核显的计算负担。长时间静音时会暂停部分计算，保留重新开口需要的声音历史。

想开着游戏试试新音色？分块先选 200 ms，声音连贯再试试 160 ms 和 120 ms。

## 先选需要的那一项

| 想用的音色 | 在 Server 准备什么 |
| --- | --- |
| 标准 RVC v2 PTH | 兼容的 NVIDIA 显卡只需 **PyTorch CUDA**，直接读取原文件。 |
| 兼容的 RVC v2 ONNX | **ONNX Runtime** 或 **OpenVINO**。只用 CPU 且想少下载一些，选 ONNX Runtime CPU。 |
| Beatrice V2 rc.0 ZIP | 推荐 **OpenVINO CPU**。用独占模式，原始 ZIP 直接导入，不用解压。 |

1. 打开[桌面版](https://github.com/yomihime/voice-changer/releases)里的 `Start.bat`，让两端一起启动。
2. 在 Server 的「组件」里选择 Hybrid 和要用的运行时，确认后开始下载。RVC 还需要 ContentVec 500 和 RMVPE 权重。
3. 启动服务，在 Client 导入有权使用的音色。用 RVC 的话，先听听「自动」搭配「质量」的效果吧。

有断音时试试「均衡」，想再轻一点就换「性能」。兼容的 RVC 配置最多支持 5 路共享模型，每个人都能自己调音高、清缓冲。

[音色和运行时怎么选](https://github.com/yomihime/voice-changer/blob/master/docs/hybrid.zh-CN.md) · [和朋友一起用](https://github.com/yomihime/voice-changer/blob/master/docs/server-gui.zh-CN.md#shared-lan)

Intel NPU 仅限独占模式，属实验性功能，尚未实机验证。

### ROCm（实验性）

Windows 下在 Hybrid 独立环境手动安装 [AMD 版 PyTorch](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installryz/windows/install-pytorch.html)。在 Server 允许 ROCm 并重启服务，再到 Client 选择。支持标准内容特征、音高提取和原始 RVC v2 PTH 解码。仅有 ONNX 的音色若要在 ROCm 上解码，仍需 MIGraphX。限独占会话，尚未在 AMD 硬件上验证。[诊断步骤](BUILD.md#rocm)

## 结构

- `hybrid_worker.py` 和 `transport.py` 负责 Host 通信和会话管理。
- `engine.py` 和 `stream.py` 处理 RVC 音频，`runtime.py` 选择执行方式，`torch_backend.py` 负责 PyTorch 推理。
- `beatrice.py` 和 `beatrice_ov.py` 负责 Beatrice ONNX 推理。

[构建与测试](BUILD.md#zh) · [客户端](https://github.com/yomihime/voice-changer-client) · [许可证](LICENSE)

[使用指南](https://github.com/yomihime/voice-changer/blob/master/docs/README.zh-CN.md) · [声音的去向](https://github.com/yomihime/voice-changer/blob/master/docs/architecture.zh-CN.md)


Hybrid 代码使用 [MIT 许可证](LICENSE)。音色模型、预训练权重和运行环境各有使用条款。Beatrice 使用 ONNX 推理，不附带官方 DLL。
