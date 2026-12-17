# Hybrid 1.16.0

[日本語](README.md) · [简体中文](README.zh-CN.md) · [English](README.en.md)

[Voice Changer](https://github.com/yomihime/voice-changer) の `hybrid` サブモジュールとして使用します。Windows x64 の開発環境を準備した親リポジトリで下のコマンドを実行します。共有モデル管理、変換モジュール、依存関係のロック、パッケージ作成ツールは親リポジトリが提供します。アプリの再ビルドは不要です。

<a id="zh"></a>
## 构建与测试

将本仓库检出到主仓库的 `hybrid` 子目录。在准备好 Windows x64 开发环境的主仓库根目录执行以下命令。共享模型管理、转换模块、依赖锁和打包工具由主仓库提供。可单独生成引擎 ZIP。

<a id="en"></a>
## Build and test

Check out this repository as `hybrid` under a matching Windows x64 Voice Changer development checkout. Run the commands below from the parent directory. The parent supplies the shared model library, converter, dependency locks and packaging tools. The engine ZIP builds independently of the desktop apps.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s hybrid/tests
.\.venv\Scripts\python.exe -B hybrid/build.py dist/hybrid-1.16.0
```

<a id="torch-cuda"></a>
### PyTorch CUDA · RVC v2 PTH

Windows x64、Python 3.12、CUDA 13.0 対応ドライバー向けの開発用構成です。標準の特徴抽出と音高推定を使い、PTH を直接読み込みます。ONNX Runtime と OpenVINO は不要です。標準の前処理モデルを読むために `onnx` は使います。1.16 対応の Server からも導入できます。

纯 CUDA 使用独立环境、标准前端和原始 RVC v2 PTH，不需要 ONNX Runtime 或 OpenVINO。仍需 `onnx` 读取前端权重。单独安装时不支持自定义嵌入器、纯 ONNX 音色和 Beatrice。支持 1.16 的 Server 也可安装。

For dedicated and shared RVC v2 PTH sessions with the standard front ends. This Windows x64 lock needs Python 3.12 and a CUDA 13.0 compatible driver. It includes the ONNX file reader, with no ONNX Runtime or OpenVINO. Server builds supporting 1.16 also offer this environment. Custom embedders, ONNX-only voices and Beatrice require another configuration.

親リポジトリのルートで実行します。依存関係のインストール時のみダウンロードが発生します。
在主仓库根目录运行。仅安装依赖的命令会下载文件。
Run in the parent checkout. Only the explicit installation command downloads packages.

```powershell
py -3.12 -m venv .runtime/torch-cuda
& ./.runtime/torch-cuda/Scripts/python.exe -m pip install -r ./hybrid/windows-torch-cuda.lock
```

Host の準備済み Python を使い、標準の `content_vec_500.onnx` と `rmvpe.onnx` を含むフォルダーを指定します。
用已配置的 Host 环境启动，预训练目录应包含上述两个标准权重。
Use the prepared Host interpreter. Set the pretrain folder to the directory containing both standard weights. The example uses a separate model library.

```powershell
$env:VC_HYBRID_VARIANT = 'torch-cuda'
$env:VC_HYBRID_POLICY = '222'
$env:VC_HYBRID_ACCEL = 'graph'
$env:VC_HYBRID_PROFILE = 'cuda-all'
$env:VC_HYBRID_PREFER_QUALITY = '1'
& ./.venv/Scripts/python.exe -B -m host --plugin-dir hybrid --worker-python .runtime/torch-cuda/Scripts/python.exe --data-dir .runtime/torch-cuda-data --pretrain-dir .runtime/offline/resources/pretrain
```

<a id="rocm"></a>
### ROCm 診断 · 诊断 · Diagnostics

Windows では Hybrid の ORT CPU 環境に [AMD 版 PyTorch](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installryz/windows/install-pytorch.html) と対応ドライバーを用意します。CUDA 版 PyTorch とは環境を分けます。親リポジトリで次を実行します。

Windows 下为 Hybrid 选择独立的 ORT CPU 环境，按 AMD 文档安装匹配的驱动和 PyTorch。不要与 CUDA 版 PyTorch 混装。以下命令在主仓库根目录运行。

On Windows, use the Hybrid ORT CPU environment with a matching AMD driver and PyTorch HIP build. Keep CUDA PyTorch separate. Run these checks from the parent checkout using the worker interpreter. The matrix check alone does not establish model compatibility.

```sh
python -m hybrid.rocm
python -m hybrid.rocm --stage vec --model path/to/content_vec_500.onnx --frames 9600 --tier e
python -m hybrid.rocm --stage f0 --model path/to/rmvpe.onnx --frames 9600 --tier e
python -m hybrid.rocm --stage rvc --model path/to/voice.pth --frames 9600 --tier e

# Optional HIP Graph check for PyTorch HIP. Compare the result with the eager run above.
python -m hybrid.rocm --stage vec --model path/to/content_vec_500.onnx --frames 9600 --tier e --hip-graph

# MIGraphX only
python -m hybrid.rocm --stage rvc --model path/to/decoder.onnx --frames 23040
python -m hybrid.rocm --stage rvc --model path/to/decoder.onnx --frames 9600 --tier e
python -m hybrid.npu --stage rvc --model path/to/decoder.onnx --pretrain path/to/pretrain --frames 9600 --platform 4000 --tier e
```

With `--tier`, `--frames` is the PCM block length at 48 kHz. Otherwise use the stage graph length. Check the first run and median of five warm runs. HIP requires the standard front ends and RVC v2 PTH. MIGraphX checks GPU node assignment. CPU-only fallback fails the check. Set `VC_HYBRID_ROCM=1` and `VC_HYBRID_POLICY=111` in an ORT-capable environment. Choose `mix-r-o-o` for content only or `mix-r-r-r-qe` for all three stages at Quality E.

### RVC のストリーミング · RVC 流式拼接 · RVC streaming

Server が `qualityTiers` を返す場合、RVC の `mix-` 構成の末尾に `-qa`、`-qe`、`-qd`、`-qf`、`-qg` を付けます（例 `mix-r-o-r-qe`）。従来の指定はそのまま使えます。診断の `--tier` 指定時、`--frames` は 48 kHz のブロック長です。NPU 診断はソースからのオフラインコンパイル専用です。

服务端返回 `qualityTiers` 时，RVC 的 `mix-` 组合可追加质量档，如 `mix-r-o-r-qe`。旧配置保持原有行为。诊断命令指定 `--tier` 时，`--frames` 表示 48 kHz 下的分块采样数。NPU 诊断仅在源码环境离线编译。

When Server advertises `qualityTiers`, append a quality suffix to an RVC mix, for example `mix-r-o-r-qe`. Existing profiles retain their behavior. With `--tier`, diagnostic commands take the 48 kHz block size in `--frames`. The NPU check compiles offline from a source checkout.

OpenVINO GPU can use mixed graphs for half-precision stages. On ROCm, check the stage runtime and graphPrecision. MIGraphX uses static graphs with assignment checks. CPU and NPU retain native precision. Intel NPU and ROCm are experimental and have not been tested on physical devices.

品質を指定した RVC プリセットでは、追加推論時間から 40 ms を引いた範囲で、下表の上限まで過去の音声を復号します。追加推論の初期値は 3 秒です。実際の長さは `stream.decoderHistoryMs` で確認できます。

**対応する CUDA 環境では「高品質 E」が初期設定です。** 普段は E を使い、負荷が高ければ「バランス D」、さらに軽くするなら「高速 F」を選びます。保存した選択は維持されます。 「最高品質 A」と「最速 G」は特殊な用途向けです。A は GPU に余裕があり、処理時間より音質を優先するときに選びます。G は低スペックの PC や同時接続が多い環境で、音質より処理速度を優先するときに選びます。

RVC 质量预设的解码历史取额外推理时长减去 40 ms，最多使用下表所列时长。额外推理默认 3 秒，实际解码历史可查看 `stream.decoderHistoryMs`。

**支持 CUDA 质量预设时，默认使用质量 E。** 日常使用选 E，负载较高时选均衡 D，需要进一步提速时选性能 F。手动保存的选择会保留。 超级质量 A 和超级性能 G 面向特殊需求，不建议日常使用。A 适合硬件充裕、愿意用更多算力追求音质的用户。G 适合低配设备或多路并发，优先保障处理速度，允许牺牲部分音质。

RVC quality presets decode up to the extra inference time minus 40 ms, subject to the limits below. Extra inference defaults to 3 seconds. See `stream.decoderHistoryMs` for the effective history.

**Quality E is the default on supported CUDA setups.** Use E for everyday speech, Balanced D when GPU load rises, and Performance F for more headroom. Saved choices are preserved. Reserve Ultra Quality A and Ultra Performance G for special cases. Choose A when you have GPU capacity to spare and quality takes priority over speed. Choose G on limited hardware or for many concurrent streams when throughput matters more than sound quality.

| A | E | D | F | G |
|---:|---:|---:|---:|---:|
| 9960 ms | 2960 ms | 1600 ms | 800 ms | 400 ms |

対応する RVC v2 のグラフでは、波形を生成する最後の畳み込みだけを「現在のブロック ＋ 直前の最大 400 ms」に限定します。200 ms のブロックなら最大 600 ms です。音高と位相は元の長さで計算します。実際の波形長は `stream.waveformFrames`（1 フレーム 10 ms）で確認できます。未対応の構造では全区間を生成します。

兼容的 RVC v2 计算图 只在最后的波形卷积阶段保留当前分块及最多 400 ms 的历史。200 ms 分块最多生成 600 ms 波形。音高和相位仍按原窗口计算。实际长度见 `stream.waveformFrames`，每帧 10 ms。无法识别的模型结构保留完整波形生成。

Compatible RVC v2 graphs run the final waveform convolutions on the current block and up to 400 ms of history. A 200 ms block generates at most 600 ms of audio. Pitch and phase retain their original windows. `stream.waveformFrames` counts 10 ms frames. Unrecognized layouts retain full synthesis.

外部から位相を指定できるモデルでは、重なり区間の中央付近で発振器の位相を合わせます。SOLA は通常どおり波形を照合します。クロスフェードが 60 ms 以上で、両側が十分に静かでピークも低い場合は、探索範囲の中央に戻します。

对于可传入初始相位的模型，发振器在交叉淡化中心附近对齐相位。SOLA 继续按波形匹配，只有在淡化长度至少 60 ms 且两侧能量和峰值都很低时，才回到搜索区间中点。

For models with an explicit phase input, the oscillator aligns near the midpoint of the crossfade. SOLA still matches waveforms. It recenters the search only for fades of at least 60 ms when both sides have low energy and low peaks.

40 ms 以上のクロスフェードでは、SOLA で一致しにくい箇所だけを WSOLA で補正します。補正は重なり区間に限り、次のブロックの位置を変更しません。

交叉淡化至少 40 ms 时，局部 WSOLA 仅修复 SOLA 对齐后匹配不佳的交界。修复限于重叠区，不移动下一块的位置。

For fades of at least 40 ms, local WSOLA can refine weak SOLA matches. Only the overlap changes. The next packet keeps its original position. `stream.wsola` reports whether the last packet used the refinement.

### RVC の精度比較 · RVC 精度对照 · RVC precision controls

CUDA と ONNX Runtime CPU では、対応する RVC の位相を既定で FP64 積算します。CUDA ではサンプル単位の長い積算を並列化します。CUDA の最高品質設定では復号のみ TF32 を無効にします。未対応のモデルは元の位相計算を使います。モデルファイルは変更しません。

CUDA 和 ONNX Runtime CPU 默认对兼容的 RVC 模型使用 FP64 相位累加。CUDA 并行计算长序列。超级质量档默认仅关闭解码器的 TF32，内容特征和音高计算保持原设置。未识别的模型保留原相位计算方式，不修改模型文件。

Compatible RVC decoders on CUDA and ONNX Runtime CPU accumulate phase in FP64 by default. CUDA uses a parallel scan for the known 48 kHz sample integral. Other graphs keep their original execution path. Set overrides before starting the worker. Model files stay intact.

| Variable | 対象 · 范围 · Scope |
| --- | --- |
| `VC_HYBRID_PHASE64` | Unset for automatic selection. Set to `0` to disable or `1` to require FP64 on eligible RVC routes. Only the two oscillator sums use FP64, including in mixed CUDA presets. Check `stages.rvc.phase64` and `phase64Fallback` for the actual result. |
| `VC_HYBRID_DECODER_TF32` | Unset disables TF32 for the RVC decoder only on `cuda-all` and the equivalent same-card `mix-gNa-gNa-gNa` route (N is the GPU index). Set `0` to disable it for all FP32 CUDA decoders or `1` to keep the runtime default. Feature extraction, pitch prediction and mixed-precision decoders are unaffected. |

For index comparisons, `stream.indexDownloadBytes` measures only the ContentVec tail read back from a bound CUDA session. A null value means this path was not used. Index lookup can run alongside pitch estimation. Its time in `stream.ms.index` is included in `stream.ms.front`.

### 別の場所から · 独立检出 · Separate checkout

```powershell
python build.py dist/hybrid-1.16.0 --host E:\src\voice-changer
```

`VERSION` → `rvc-hybrid-engine-1.16.0-windows-x64-cpu.zip` + `SHA256SUMS`
