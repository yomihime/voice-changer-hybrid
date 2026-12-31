# Voice Changer Hybrid

[日本語](README.md) · 简体中文 · [English](README.en.md)

**Hybrid 是 [Voice Changer](https://github.com/yomihime/voice-changer) 的默认推理引擎。** 由 [如月怜 (yomihime)](https://github.com/yomihime) 开发和维护。使用 RVC v2 时，可以在五档预设里选择适合自己的音质和负载。Beatrice V2 rc.0 通过 ONNX 推理。

**Hybrid 1.20.0** 需要 Client 和 Server 均为 **1.1.0 或更高版本**。Desktop 1.0.0 请继续使用 Hybrid 1.19.0。[下载引擎](https://github.com/yomihime/voice-changer-hybrid/releases/tag/v1.20.0)

从 Hybrid 1.20 起，兼容 RTX 搭配标准 32/40/48 kHz、带 F0 的 RVC v2 PTH，单选 **TensorRT-RTX** 就能使用全部五档。想随时切换到 PyTorch CUDA，可以同时勾选两项。RTX 20 系等旧卡请选择兼容的 PyTorch CUDA。

两项都装时，带 F0 的标准 40 / 48 kHz RVC v2 PTH 在「自动」下优先使用 TensorRT-RTX。请使用默认嵌入器，开启 CUDA Graph，关闭音高微批。

在**推理设置 → 运行时**选择「自动」「TensorRT-RTX」或「PyTorch CUDA」。不确定时用「自动」就好。手动选定后，如果条件不满足，会提示你重新选择。

从 Hybrid 1.20 起使用 `hubert_base.pt` 和 `rmvpe.pt`。Server 已有相同权重就不用重复下载。PyTorch 直接读取，TensorRT-RTX 在内存中转换，OpenVINO 和 ONNX Runtime 首次使用时只生成并缓存所需的图。使用标准 PTH 时可以不装 ONNX Runtime 和 OpenVINO。

Hybrid 的 RVC 优化了显存使用，也减轻了 CPU 和 Intel 核显的计算负担。长时间静音时会暂停部分计算，保留重新开口需要的声音历史。

想开着游戏试试新音色？分块先选 200 ms，声音连贯再试试 160 ms 和 120 ms。

「自动」负责选择运行时。音质档位由你决定，游戏负载升高时也不会自动降档。

<a id="presets"></a>

想试试精简版，可以先在 Server 里[准备需要的权重](WEIGHTS.md#zh)，再到 Client 的「推理设置」里自由组合。切换档位会保留选择。

## 五档预设怎么选

先用 E 说一句熟悉的话。切档后听听第一个辅音、拖长的高音和句尾的气声。除了精度，各档还会决定回看多久、哪些部分值得重新计算。

| 档位 | 适合 | 解码历史上限 | 处理方式 |
| --- | --- | ---: | --- |
| **A** 超级质量 | 高音、升调与表情细节 | 9.96 s | 细化稳定高音，跟随短时音量变化，尝试按周期拼接 |
| **E** 质量（默认） | 聊天、直播的起点 | 2.96 s | 完整提取内容特征，缩短音高分析窗口 |
| **D** 均衡 | 边玩游戏边说话 | 1.6 s | 只在内容编码最后一层保留末尾 91 个查询位置 |
| **F** 性能 | 给其他程序留出更多余量 | 0.8 s | 分三次缩短内容计算范围，保留 128 → 88 → 51 个位置。轻声可能变弱 |
| **G** 超级性能 | 设备吃紧或多人共用 | 0.4 s | 同样三层保留 96 → 56 → 31 个位置，缩短波形生成范围。留意辅音起音 |

表中处理方式以标准 ContentVec、TensorRT-RTX、200 ms 分块和 3 秒额外推理为例。历史上限指能回看的过去，不会让你多等这么久。额外推理 3 秒时，A 和 E 最多都回看 2.96 秒。E 设为 10 秒时，会逐步缩短内容编码末三层的计算范围。不同设备和配置采用的路径可能不同。

[算量与音质对比](https://github.com/yomihime/voice-changer/blob/master/docs/development/hybrid-optimizations.zh-CN.md) · [RVC Sound Lab](https://yomihime.github.io/rvc-sound-lab/zh-CN.html#presets)

## 先选需要的那一项

| 想用的音色 | 在 Server 准备什么 |
| --- | --- |
| 标准 RVC v2 PTH | 兼容的 RTX 可单装 **TensorRT-RTX**，RTX 20 系等旧卡可选 **PyTorch CUDA**。 |
| 兼容的 RVC v2 ONNX | **ONNX Runtime** 或 **OpenVINO**。只用 CPU 且想少下载一些，选 ONNX Runtime CPU。 |
| Beatrice V2 rc.0 ZIP | 推荐 **OpenVINO CPU**。用独占模式，原始 ZIP 直接导入，不用解压。 |

1. 打开[桌面版](https://github.com/yomihime/voice-changer/releases)里的 `Start.bat`，让两端一起启动。
2. 在 Server 的「组件」里选择 Hybrid 和运行时，按引擎版本准备 RVC 所需的两份权重。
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

[权重来源与使用条款](WEIGHTS.md)

Hybrid 代码使用 [MIT 许可证](LICENSE)。音色模型、预训练权重和运行环境各有使用条款。Beatrice 使用 ONNX 推理，不附带官方 DLL。
