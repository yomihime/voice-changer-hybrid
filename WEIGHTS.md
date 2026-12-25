# RVC の共通ウェイト

[日本語](#ja) · [简体中文](#zh) · [English](#en)

<a id="ja"></a>
## どこから来るの？

Hybrid 1.20 では、Server の「構成」で選んだときにだけ、下の 2 ファイルを取得します。同じデータフォルダーの VCC とは両方を、Official とは音高の重みを共用できます。Official の特徴抽出器は別形式です。手元にある声の PTH や index はそのまま使えます。

PyTorch は保存されたテンソルを直接読み、TensorRT-RTX は必要なグラフをメモリ上で作ります。OpenVINO と ONNX Runtime は初回に必要なグラフをローカルに保存します。配布用 ZIP に重みやその変換結果は含めません。再配布を検討する際は、下記の出典と各ファイルの利用条件をご確認ください。

<a id="zh"></a>
## 下载与复用

在 Server 里手动获取。相同数据目录下，Hybrid 1.20 可以和 VCC 共用两份文件，和 Official 共用音高权重。Official 的内容编码器另有格式。PyTorch 直接读取张量，TensorRT-RTX 在内存中建图，OpenVINO 与 ONNX Runtime 按需生成本地图缓存。引擎包不含权重或转换产物。再次分发前请核对各份文件的授权。

<a id="en"></a>
## Downloads and reuse

Start downloads in Server. Hybrid 1.20 can share both checkpoints with VCC and the pitch checkpoint with Official in the same data directory. Official uses a different encoder format. PyTorch reads the tensors directly. TensorRT-RTX builds graphs in memory. OpenVINO and ONNX Runtime cache derived graphs locally on demand. Engine archives contain neither checkpoints nor derived graphs. Check each asset's terms before redistribution.

## Sources and attribution

[RVC model card](https://huggingface.co/lj1995/VoiceConversionWebUI/tree/e6d0c1a17da07c33557852f9dfa2bd44cc75737d) · MIT metadata · SHA-256 below

| Checkpoint | Purpose | SHA-256 |
| --- | --- | --- |
| [hubert_base.pt](https://huggingface.co/lj1995/VoiceConversionWebUI/blob/e6d0c1a17da07c33557852f9dfa2bd44cc75737d/hubert_base.pt) | ContentVec L12 | `f54b40fd2802423a5643779c4861af1e9ee9c1564dc9d32f54f20b5ffba7db96` |
| [rmvpe.pt](https://huggingface.co/lj1995/VoiceConversionWebUI/blob/e6d0c1a17da07c33557852f9dfa2bd44cc75737d/rmvpe.pt) | Pitch | `6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193` |

- [ContentVec reference implementation](https://github.com/auspicious3000/contentvec/blob/main/LICENSE) · MIT · Copyright (c) 2019
- [RVC reference implementation](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/blob/main/LICENSE) · MIT · Copyright (c) 2023 liujing04, 源文雨, Ftps
- [RMVPE architecture](https://github.com/Dream-High/RMVPE) · [RVC checkpoint background by yxlllc](https://github.com/w-okada/voice-changer/issues/930)
- [ddPn08](https://huggingface.co/ddPn08/rvc-webui-models) and [Applio](https://huggingface.co/IAHispano/Applio) serve alternate copies. The same size and digest checks apply.
- The [legacy ONNX repository](https://huggingface.co/wok000/weights_gpl) declares GPL-3.0. Hybrid can still read the old pair separately. Neither ONNX file is used to derive graphs from PT.

The [Hybrid code license](LICENSE) covers the code in this repository. Model card metadata and code licenses alone do not establish a full chain of rights to every checkpoint, training dataset or voice.
