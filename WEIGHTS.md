# RVC の共通ウェイト

[日本語](#ja) · [简体中文](#zh) · [English](#en)

<a id="ja"></a>
## どこから来るの？

Hybrid 1.20 では、Server の「構成」で選んだときにだけ、下の 2 ファイルを取得します。同じデータフォルダーの VCC とは両方を、Official とは音高の重みを共用できます。Official の特徴抽出器は別形式です。手元にある声の PTH や index はそのまま使えます。

PyTorch は保存されたテンソルを直接読み、TensorRT-RTX は必要なグラフをメモリ上で作ります。OpenVINO と ONNX Runtime は初回に必要なグラフをローカルに保存します。配布用 ZIP に重みやその変換結果は含めません。再配布を検討する際は、下記の出典と各ファイルの利用条件をご確認ください。

### 軽量版を試すには

「重みを管理」で通常版から作成するか、信頼できる Hybrid 用ファイルを読み込んでください。作成には CPU と同梱の計算処理を使います。声のモデルや録音は読みません。Client の「推論設定」で、ContentVec と RMVPE を別々に選べます。配布用のダウンロード先はまだありません。

<a id="zh"></a>
## 下载与复用

在 Server 里手动获取。相同数据目录下，Hybrid 1.20 可以和 VCC 共用两份文件，和 Official 共用音高权重。Official 的内容编码器另有格式。PyTorch 直接读取张量，TensorRT-RTX 在内存中建图，OpenVINO 与 ONNX Runtime 按需生成本地图缓存。引擎包不含权重或转换产物。再次分发前请核对各份文件的授权。

### 试试精简版

在 Server 的「管理权重」中从完整版生成，也可导入可信的 Hybrid 精简文件。生成只用 CPU 和合成的测试信号，不读取音色模型或录音。在 Client 的「推理设置」中分别选择 ContentVec 和 RMVPE。精简版暂未提供下载地址。

<a id="en"></a>
## Downloads and reuse

Start downloads in Server. Hybrid 1.20 can share both checkpoints with VCC and the pitch checkpoint with Official in the same data directory. Official uses a different encoder format. PyTorch reads the tensors directly. TensorRT-RTX builds graphs in memory. OpenVINO and ONNX Runtime cache derived graphs locally on demand. Engine archives contain neither checkpoints nor derived graphs. Check each asset's terms before redistribution.

### Trying compact files

In Server → Manage weights, generate a compact file from an installed original or import a trusted Hybrid file. Generation uses the CPU and synthetic inputs. It never reads voices or recordings. Pick ContentVec and RMVPE separately in Client → Compute. Compact files currently have no direct download source.

| Hybrid RVC | MiB | 元ファイル / 来源 / Original | ID |
| --- | ---: | --- | --- |
| `contentvec_384.pth` | 144.2 | `hubert_base.pt` | `v384` |
| `rmvpe_256.pth` | 59.6 | `rmvpe.pt` | `w256` |
| `rmvpe_core32.pth` | 78.1 | `rmvpe.pt` † | `core32` |

† 32 フレーム以外は通常版を使うので、両方残してください。 / 其他音高窗口仍用完整版，请同时保留两份文件。 / Keep both files. Other pitch windows use the original.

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
