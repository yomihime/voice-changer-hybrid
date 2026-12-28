# Hybrid · ビルドとテスト

[日本語](README.md) · [简体中文](README.zh-CN.md) · [English](README.en.md)

[Voice Changer](https://github.com/yomihime/voice-changer) の `hybrid` サブモジュールとして使用します。Windows x64 の開発環境を準備した親リポジトリで下のコマンドを実行します。共有モデル管理、変換モジュール、依存関係のロック、パッケージ作成ツールは親リポジトリが提供します。対象のバージョンは [VERSION](VERSION) で確認できます。

<a id="zh"></a>
## 构建与测试

将本仓库检出到主仓库的 `hybrid` 子目录。在准备好 Windows x64 开发环境的主仓库根目录执行以下命令。共享模型管理、转换模块、依赖锁和打包工具由主仓库提供。可单独生成引擎 ZIP。

<a id="en"></a>
## Build and test

Check out this repository as `hybrid` under a matching Windows x64 Voice Changer development checkout. Run the commands below from the parent directory. The parent supplies the shared model library, converter, dependency locks and packaging tools. The engine ZIP builds independently of the desktop apps.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s hybrid/tests
.\.venv\Scripts\python.exe -B hybrid/build.py dist/hybrid-local
```

### RVC の軽量版とセッション

Server の `resources/pretrain/` に置く [軽量版](WEIGHTS.md) は Hybrid 専用の数値ファイルです。通常の音色モデルとは別に扱います。変換器は既知の元ファイルから作成し、形式、元ファイルの識別子、配列の順序と長さ、有限値、ペイロードの SHA-256 を検査します。公開配布用のファイルは同梱しません。

- `contentvec_384.pth` は特徴抽出の畳み込みを 384 チャネルに絞り、投影行列を 32 要素ごとの 12 ビットで保存します。出力は引き続き 768 次元です。
- `rmvpe_256.pth` は中間層の幅を 256 に絞り、対象の畳み込みを 6 ビットで保存します。どちらも保存精度と実行精度は別です。声質や音高の変化は素材により異なります。
- `rmvpe_core32.pth` は内部の音高窓が 32 フレームのときだけ使います。時間軸が 1 行まで縮む層では中央の行だけを保存し、量子化の基準には元の 3 × 3 の最大絶対値を残します。窓が変わったら `rmvpe.pt` を使います。音声ブロックの長さとは別の値です。

Client は `pipelineInfo.inference.weightOptions` の ID から組み合わせを選びます。専用セッションは `hybridWindow`・`hybridProfile`・`hybridRuntime` の値の末尾に `@v384.w256` などを付け、共有セッションは取得時に `X-VCC-Weights` を渡します。再生中のほかの音声を守るため、未準備の経路は空き時間に用意します。選択は `weights`、埋め込み設定や窓の条件を反映した結果は `effectiveWeights` で確認できます。

### TensorRT-RTX · Windows x64

最高品質 A（`cuda-all`）では、3 段とも TF32 を無効にしてコンパイルします。追加推論を 10 秒にすると、200 ms ブロックでデコーダーの入力は 1,016 フレームになります。高品質 E とはコンパイル済みのグラフを分けています。

超级质量 A（`cuda-all`）的三个阶段都在编译时关闭 TF32。200 ms 分块配合 10 秒额外推理时，解码器接收 1,016 帧。编译缓存与质量 E 分开。

Ultra Quality A (`cuda-all`) disables TF32 when compiling all three stages. With 200 ms blocks and 10 seconds of extra inference, the decoder receives 1,016 frames. A and E use separate compiled plans.

200 ms のブロックでは、音声の特徴抽出と音高推定を並列に実行し、デコーダーは特徴抽出後の作業領域を再利用します。インデックス検索中は段階ごとに処理します。Worker 単体で比較するときは `VC_HYBRID_RTX_PIPELINE=0` で従来の実行方式に戻せます。

200 ms 分块下，内容和音高并行计算，解码器复用内容提取完成后的工作区。索引检索期间使用分阶段推理。独立运行 Worker 时可用 `VC_HYBRID_RTX_PIPELINE=0` 恢复原路径。

With 200 ms blocks the two front ends run in parallel and the decoder reuses the feature workspace. Index retrieval uses staged inference. Set `VC_HYBRID_RTX_PIPELINE=0` when running the Worker directly to restore the previous execution path.

複数の音声ストリームが同じ特徴抽出器を使う場合は、デコーダーの作業領域を分けて次の入力を並行処理します。重みは共有したままです。

多路共用内容提取器时，解码器使用独立工作区，下一路可以同时提取特征。各路继续共享权重。

When multiple streams use the same encoder, the decoder gets separate scratch space so the next stream can encode concurrently. Weights remain shared.

Hybrid 1.20 対応の Server では [単体構成](RTX_NATIVE.md) に `rtx-only`、PyTorch CUDA との併用に `torch-rtx-cuda` を選びます。選択したときだけ CUDA 13 版の `tensorrt-rtx-cu13-bindings` と `tensorrt-rtx-cu13-libs` を追加します。どちらも 1.8.2.18 に固定し、配布 ZIP に NVIDIA のバイナリやコンパイル済みモデルは含めません。自動選択は [Ampere 以降の RTX](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/getting-started/support-matrix.html) を対象とします。

Hybrid 1.20 的[独立版](RTX_NATIVE.md#zh)使用 `rtx-only`。选择 `torch-rtx-cuda` 会同时安装 PyTorch CUDA。用 `torch-rtx-all` 可另外保留 ONNX Runtime CUDA 和 OpenVINO。仅加载本机生成的编译缓存，目录为数据目录下的 `cache/tensorrt-rtx`，容量上限 2 GiB。

Use `rtx-only` with Hybrid 1.20 for the [standalone runtime](RTX_NATIVE.md#en). Choose `torch-rtx-cuda` to install the accelerator alongside PyTorch CUDA. Use `torch-rtx-all` to retain ONNX Runtime CUDA and OpenVINO too. The worker keeps up to 2 GiB of locally compiled plans and runtime caches in `cache/tensorrt-rtx` under its data directory.

TensorRT-RTX のディスクキャッシュは既定で有効です。システムメモリへの保存は既定でオフです。変更するにはサービスを停止し、Server の推論設定を開きます。

TensorRT-RTX 默认开启磁盘缓存，关闭系统内存缓存。要修改设置，请先停止服务，打开 Server 的「推理策略」。

TensorRT-RTX caches compiled plans on disk by default. Its system RAM cache is off by default. Stop the service before changing cache settings in Server.

<a id="torch-cuda"></a>
### PyTorch CUDA · RVC v2 PTH

Windows x64、Python 3.12、CUDA 13.0 対応ドライバー向けの開発用構成です。標準の特徴抽出と音高推定を使い、PTH を直接読み込みます。ONNX Runtime と OpenVINO は不要です。標準の PT は直接読み込み、変換と旧形式の読み込みに `onnx` を使います。

纯 CUDA 使用独立环境、标准前端和原始 RVC v2 PTH，不需要 ONNX Runtime 或 OpenVINO。标准 PT 直接读取，`onnx` 用于转换和旧格式兼容。单独安装时不支持自定义嵌入器、纯 ONNX 音色和 Beatrice。

For dedicated and shared RVC v2 PTH sessions with the standard front ends. This Windows x64 lock needs Python 3.12 and a CUDA 13.0 compatible driver. It includes the ONNX file reader, with no ONNX Runtime or OpenVINO. Standard PT files load directly. Custom embedders, ONNX-only voices and Beatrice require another configuration.

親リポジトリのルートで実行します。依存関係のインストール時のみダウンロードが発生します。
在主仓库根目录运行。仅安装依赖的命令会下载文件。
Run in the parent checkout. Only the explicit installation command downloads packages.

```powershell
py -3.12 -m venv .runtime/torch-cuda
& ./.runtime/torch-cuda/Scripts/python.exe -m pip install -r ./hybrid/windows-torch-cuda.lock
```

Host の準備済み Python を使い、標準の `hubert_base.pt` と `rmvpe.pt` を含むフォルダーを指定します。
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
python -m hybrid.rocm --stage vec --model path/to/hubert_base.pt --frames 9600 --tier e
python -m hybrid.rocm --stage f0 --model path/to/rmvpe.pt --frames 9600 --tier e
python -m hybrid.rocm --stage rvc --model path/to/voice.pth --frames 9600 --tier e

# Optional HIP Graph check for PyTorch HIP. Compare the result with the eager run above.
python -m hybrid.rocm --stage vec --model path/to/hubert_base.pt --frames 9600 --tier e --hip-graph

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

対応する RVC v2 のグラフでは、波形を生成する最後の畳み込みだけを「現在のブロック ＋ 直前の最大 400 ms」に限定します。PyTorch CUDA の最速 G では、速度を優先して直前の波形を最大 200 ms に短縮します。200 ms のブロックなら、高速 F で最大 600 ms、最速 G で最大 400 ms を生成します。音高と位相は元の長さで計算します。実際の波形長は `stream.waveformFrames`（1 フレーム 10 ms）で確認できます。未対応の構造では全区間を生成します。

兼容的 RVC v2 计算图在最后的波形卷积阶段保留当前分块及最多 400 ms 的历史。PyTorch CUDA 的超级性能 G 将这段历史缩至最多 200 ms。以 200 ms 分块为例，F 最多生成 600 ms 波形，G 最多生成 400 ms。音高和相位仍按原窗口计算。实际长度见 `stream.waveformFrames`，每帧 10 ms。无法识别的模型结构保留完整波形生成。

Compatible RVC v2 graphs run the final waveform convolutions on the current block and up to 400 ms of history. Ultra Performance G on PyTorch CUDA limits this history to 200 ms. For a 200 ms block, F generates up to 600 ms of audio and G up to 400 ms. Pitch and phase retain their original windows. `stream.waveformFrames` counts 10 ms frames. Unrecognized layouts retain full synthesis.

RVC の A では、音高列を取り出せる経路で安定した有声音の周期を自己相関で補正します。移調で 600 Hz を超えると、前後の周期を使って半分の周波数の成分を抑えます。RMS は 2.5 ms ごとの変化と緩やかな音量の動きを分けて扱います。E・D では 10 ms 間隔のまま中央に重みを置きます。ブロックがクロスフェードと探索幅の合計より短いときは従来の処理を使います。

在能读取音高序列的路径上，RVC 的 A 档用自相关微调稳定有声段的周期。升调后超过 600 Hz 时，利用前后周期抑制半频成分。RMS 分别跟踪 2.5 ms 间隔的快速变化和缓慢的音量起伏。E、D 保持 10 ms 间隔，增加中心权重。分块短于淡化与搜索宽度之和时沿用原处理。

On paths with an accessible pitch track, RVC preset A refines stable voiced periods using autocorrelation. Above 600 Hz after an upward pitch shift, adjacent periods help attenuate subharmonics. RMS tracks fast changes at 2.5 ms intervals separately from slower level changes. E and D retain a 10 ms grid with more weight at the center. Blocks shorter than the fade plus the search interval keep the previous processing.

外部から位相を指定できるモデルでは、重なり区間の中央付近で発振器の位相を合わせます。SOLA は通常どおり波形を照合します。クロスフェードが 60 ms 以上で、両側が十分に静かでピークも低い場合は、探索範囲の中央に戻します。

对于可传入初始相位的模型，发振器在交叉淡化中心附近对齐相位。SOLA 继续按波形匹配，只有在淡化长度至少 60 ms 且两侧能量和峰值都很低时，才回到搜索区间中点。

For models with an explicit phase input, the oscillator aligns near the midpoint of the crossfade. SOLA still matches waveforms. It recenters the search only for fades of at least 60 ms when both sides have low energy and low peaks.

40 ms や 80 ms のブロックでも、指定した 85 ms のクロスフェードを保てます。まだ出力していない部分だけを次のブロックに引き継ぎます。短いブロックほど推論の回数が増えるので、音が途切れるときは少し長くしてみてください。

即使分块只有 40 或 80 ms，也能保留 85 ms 交叉淡化。下一块只会接着混合尚未输出的部分。分块越短，每秒推理次数越多，断音时可以适当加长分块。

With 40 or 80 ms packets the full 85 ms fade carries over to the next packet. Only pending audio is mixed again. Shorter packets require more inferences per second. Increase the packet length if audio drops out. Check `clientCapabilities.hybridMultiBlockFade` and `stream.overlapSamples`.

40 ms 以上のクロスフェードでは、SOLA で一致しにくい箇所だけを WSOLA で補正します。補正は重なり区間に限り、次のブロックの位置を変更しません。

交叉淡化至少 40 ms 时，局部 WSOLA 仅修复 SOLA 对齐后匹配不佳的交界。修复限于重叠区，不移动下一块的位置。

For fades of at least 40 ms, local WSOLA can refine weak SOLA matches. Only the overlap changes. The next packet keeps its original position. `stream.wsola` reports whether the last packet used the refinement.

#### ささやきと息のつなぎ目 · 轻声接缝 · Breath and whisper joins

相関の低い息を重ねると、同じ強さの音でも中央で約 3 dB 小さくなることがあります。SOLA で位置を決めた後、前後のレベルが近く、入力が続いているつなぎ目だけ、相関に応じて音量を補います。話し始めや静かな背景、ピークに余裕のない区間では通常のフェードを保ちます。次の音を待つ時間は増えません。

两段强度相近、相关性很低的气声交叉淡化时，中央的功率可能下降约 3 dB。SOLA 对齐后，只在持续发声、两侧电平接近时，按相关性补偿接缝。检测到起音、安静底噪或峰值余量不足时保留原淡化。只读取已有历史，不增加等待时间。

Two equally loud, uncorrelated signals can lose about 3 dB at the centre of a crossfade. After SOLA alignment, a correlation-dependent gain restores power for sustained, level-matched sounds. Detected attacks, quiet backgrounds and peaks with little headroom keep the original fade. The check uses existing history and adds no look-ahead.

### PyTorch CUDA の計測 · 流式对照 · Streaming benchmark

同じ GPU で index を使わないとき、内容特徴量は GPU 上で受け渡します。PyTorch CUDA の最高品質 A・高品質 E・バランス D では RMVPE の中間部の畳み込みのみ FP16 を使い、音高推定の TF32 を無効にします。同じ GPU を使う A のプリセットは 2 枚目以降にも適用します。

同卡且不用索引时，内容特征保留在 GPU 上。PyTorch CUDA 的 A、E、D 预设只将 RMVPE 中间部分的卷积降到 FP16，音高计算关闭 TF32。A 也适用于客户端在其他单张 GPU 上选择的同档预设。

On the same GPU without an index, content features stay on the device. PyTorch CUDA presets A, E and D use FP16 for the intermediate RMVPE convolutions and disable TF32 for pitch. This includes the client's A preset on secondary GPUs.

```powershell
.\.venv\Scripts\python.exe -B -m hybrid.tests.benchmark_stream voice.pth pretrain input.wav --tier e --extra 3 --lanes 1
```

Use a mono PCM16 WAV at 48 kHz. The benchmark feeds 200 ms packets as fast as possible. Try `--block 40 --fade-ms 85` to test shorter packets. Each batch must finish within one packet period. Compare `late_batches` with `late` for individual requests. Use `--extra 10`, `--lanes 1` through `5`, or `--index voice.index` for separate comparisons. Stage timings overlap and include host scheduling. With asynchronous features, the decoder can wait for outstanding work. Peak allocation covers PyTorch tensors only. Set `VC_TEST_TORCH_CUDA=1` to include the synthetic GPU tests in unittest discovery.

For long-context comparisons, run the same input with `--tier a --extra 10` and `--tier e --extra 10`. The benchmark reports `encoder_frames`, `flow_frames` and `waveform_frames` in 10 ms units. A standard 48 kHz pitched model on A with 200 ms packets uses 1016, 84 and 60 respectively. Phase accumulation and encoder attention retain the entire conditioning history. The flow window depends on the actual convolution stack. A shorter history or an unrecognized stack can leave the flow at full length.

To compare synchronized arrivals with evenly spaced ones, run `--block 40 --lanes 5` with `--pacing sync` and then `--pacing staggered`. Both replay in real time. Latency includes any backlog from the original release time of each packet. `process_p95_ms` measures only the engine call. These are synthetic arrival patterns and exclude audio devices, client queues and transport.

### RVC の精度比較 · RVC 精度对照 · RVC precision controls

CUDA と ONNX Runtime CPU では、対応する RVC の位相を既定で FP64 積算します。最高品質 A の PyTorch CUDA では波形合成の cuDNN 畳み込みだけに TF32 を許可し、特徴抽出と復号前段の精度を保ちます。ORT CUDA の復号では TF32 は無効です。モデルファイルは変更しません。

CUDA 和 ONNX Runtime CPU 默认对兼容的 RVC 模型使用 FP64 相位累加。超级质量 A 在 PyTorch CUDA 路径仅允许波形合成的 cuDNN 卷积使用 TF32，内容特征、解码前段仍保持严格精度。ORT CUDA 解码仍关闭 TF32。模型文件保持不变。

Compatible RVC decoders on CUDA and ONNX Runtime CPU accumulate phase in FP64 by default. CUDA uses a parallel scan for the known 48 kHz sample integral. Other graphs keep their original execution path. Set overrides before starting the worker. Model files stay intact.

| Variable | 対象 · 范围 · Scope |
| --- | --- |
| `VC_HYBRID_TORCH_FEATURES` | Set to `0` to run the PyTorch feature transfer through host memory for comparison. |
| `VC_HYBRID_PITCH_BATCH` | Enable **Inference → Pitch batching** in a compatible Server, or set to `1` before starting the worker to capture an additional PyTorch CUDA Graph for up to four RMVPE requests already waiting on the same graph. Off by default. No extra wait to fill a batch. Check `stages.f0.batchCapacity` or `batchFallback`. Budget extra VRAM per graph shape. |
| `VC_HYBRID_PARALLEL_FRONT` | Set to `0` for sequential content and pitch extraction or `1` to allow overlap. Explicit serial mode takes priority. Automatic overlap applies to CUDA and to two ONNX Runtime CPU stages on systems with at least eight logical processors. |
| `VC_HYBRID_A_STRICT` | Set to `1` before startup to restore full FP32 pitch and disable waveform TF32 on PyTorch CUDA A. The experimental unfold path also keeps strict precision. |
| `VC_HYBRID_TORCH_RMVPE` | Set to `0` before startup for full FP32 pitch on PyTorch CUDA A, E and D. |
| `VC_HYBRID_PHASE64` | Unset for automatic selection. Set to `0` to disable or `1` to require FP64 on eligible RVC routes. Only the two oscillator sums use FP64, including in mixed CUDA presets. Check `stages.rvc.phase64` and `phase64Fallback` for the actual result. |
| `VC_HYBRID_DECODER_TF32` | On PyTorch CUDA A, `0` disables the waveform-only exception. Inspect `stages.rvc.waveformTF32` to see whether it is permitted. On ORT, leaving this unset disables TF32 for the RVC decoder only on `cuda-all` and the equivalent same-card `mix-gNa-gNa-gNa` route (N is the GPU index). Set `0` to disable it for all FP32 CUDA decoders or `1` to keep the runtime default. Feature extraction, pitch prediction and mixed-precision decoders are unaffected. |

For index comparisons, `stream.indexDownloadBytes` counts the ContentVec tail on supported device paths. `stream.indexUploadBytes` counts packed features and row indices for a captured PyTorch decoder. These are logical payload sizes. A null value means this path was not used. Index lookup can run alongside pitch estimation. Its time in `stream.ms.index` is included in `stream.ms.front`.

### PyTorch CUDA の最速 G を比較する

Host のルートから標準の RVC v2 PTH と 48 kHz モノラル PCM16 WAV を指定する。比較音声と JSON の出力先には新しいフォルダー名を使う。

```powershell
python -m hybrid.tests.benchmark_residuals voice.pth pretrain speech.wav comparison --mask grouped 7776 6666
python -m hybrid.tests.benchmark_pitch_phase pretrain/rmvpe.pt speech.wav --block 200
```

最初のコマンドは各段の分岐を幅 3・7・11 の順に 1・2・4 で表す。各桁が 1 段に対応し、7 は全分岐、6 は幅 7 と 11 を使う。`--mask` を省くと各分岐を一つずつ外す。`grouped` は全分岐のまま畳み込みをまとめる。二つ目は FP32 を基準に、G とエンコーダーの残差加算だけを FP32 に戻す案を比較する。音高判定の差と次のブロックに残る位相差を別々に表示する。

### CUDA の残差畳み込みを比較する

同一 GPU 上の PyTorch CUDA Graph と、標準構成の 4 段 NSF デコーダーが対象。通常の設定では無効。Worker 起動前に次の環境変数で有効にできる。

| 環境変数 | 対象 | 動作 |
|---|---|---|
| `VC_HYBRID_GROUPED=1` | D・F・G | 全分岐のカーネル幅を揃え、FP16 でまとめて計算する。 |
| `VC_HYBRID_A_UNFOLD=1` | A | 元のカーネル幅のまま入力を展開し、FP32 の行列積で計算する。TF32 は無効。 |

明示的に 0 を指定すると通常経路に戻る。旧 `VC_HYBRID_G_GROUPED` は新しい分岐設定が未指定の場合に G のみに適用する。E と他の実行環境には影響しない。未対応の構成やグラフ作成時の実行エラーでは同じ GPU 上で通常の畳み込みを使う。`pipelineInfo.stages.rvc` の `groupedResiduals` と `unfoldResiduals` で実際の経路を確認できる。

```powershell
python -m hybrid.tests.benchmark_stream voice.pth pretrain speech.wav --tier g --residuals grouped --lanes 5 --pacing sync
python -m hybrid.tests.benchmark_stream voice.pth pretrain speech.wav --tier a --residuals unfold
```

同じ条件で `--residuals stock` に切り替えて比較する。同期送信は `sync`、等間隔にずらす場合は `staggered` を指定する。計測値は送信予定時刻から処理終了まで。メモリは PyTorch の割り当て量で、ドライバーを含むプロセス全体の使用量とは異なる。

同じ音色・GPU・設定・形状のセッションはグラフを共有する。別の形状で再構築するときも、同じモデルの既存エンジンからグループ化済みの重みを引き継げる。`reused` はグラフの再利用、`reusedGroupedWeights` はグラフ作成時の重みの再利用を示す。音声履歴、位相、つなぎ目はセッションごとに管理する。

### CPU・内蔵 GPU・実験的なデバイス

OpenVINO GPU の発振器で分割累積を使うと `pipelineInfo.stages.rvc.phaseTile` が 160 になります。コンパイルできない場合は同じデバイスで再試行し、`phaseTileFallback` に理由を記録します。CPU の並列化を比較するには `VC_HYBRID_PARALLEL_FRONT=0` で直列に戻せます。NPU と ROCm は実験的で、実機未検証です。

OpenVINO GPU 使用分块相位累加时，`pipelineInfo.stages.rvc.phaseTile` 为 160。编译失败会在同一设备重试，原因见 `phaseTileFallback`。设置 `VC_HYBRID_PARALLEL_FRONT=0` 可对照 CPU 串行前端。NPU 和 ROCm 为实验性适配，尚未实机验证。

On OpenVINO GPU, `pipelineInfo.stages.rvc.phaseTile` is 160 when the oscillator uses a tiled scan. A compilation failure triggers a retry on the same device and records the reason in `phaseTileFallback`. Set `VC_HYBRID_PARALLEL_FRONT=0` to compare serial CPU front ends. NPU and ROCm are experimental and unverified on hardware.

### OpenVINO CPU の履歴 · CPU 历史复用 · CPU history reuse

Server 起動前に `VC_HYBRID_OV_HISTORY=1` を指定すると、OpenVINO CPU の E / D / F / G で履歴を再利用できます。対象は全段 CPU、`hubert_base.pt`、200 ms ブロック、3 秒または 10 秒の履歴です。下表の幅だけ末尾を再計算します。発話の再開時は最初の 3 ブロックを丸ごと計算します。例外は G の 400 ms で、履歴が有効な場合や初期履歴が完全な無音の場合に限り、末尾を 32 から 64 フレームに広げて再計算します。メモリ使用量や起動時間は環境によって変わり、声色に差が出ることもあります。初期設定はオフです。変数を削除して再起動すると元に戻ります。G は履歴 3 秒なら 400 ms にも対応します。初回用と差分用のグラフと共有セッションで 通常は 73 個の FP16 投影行列を共有し、履歴は音声ごとに保持します。

启动 Server 前设置 `VC_HYBRID_OV_HISTORY=1` 可试用 OpenVINO CPU 增量推理。仅适用于全部阶段选 CPU 的 E、D、F、G 档、`hubert_base.pt`、200 ms 分块及 3 秒或 10 秒历史。按下表刷新末尾特征，重新开口的前三块通常完整计算。G 档 400 ms 在已有有效历史或初始历史全零时，前三块将末尾刷新范围从 32 帧扩大到 64 帧。内存占用和启动时间因环境而异，音色也可能略有变化。默认关闭，删除变量并重启即可还原。G 档在 3 秒历史下还支持 400 ms。常规路径的完整图、增量图及共享会话共用 73 个 FP16 投影矩阵，各路历史独立。

Set `VC_HYBRID_OV_HISTORY=1` before starting Server to try incremental OpenVINO CPU inference. It requires an all-CPU E, D, F or G preset with `hubert_base.pt`, 200 ms blocks and 3 or 10 seconds of history. The table shows how much of the tail is refreshed. The first three blocks after a gap normally use full computation. On G at 400 ms, a valid history or an all-zero initial prefix lets those three blocks refresh 64 frames instead of the usual 32. Memory use and startup time vary by system. The voice may sound slightly different. Off by default. Unset and restart to restore normal processing. G also supports 400 ms blocks with 3 s of history. Outside the compact F and G paths, the full and incremental graphs and their forks share 73 FP16 projection matrices. Each stream has its own history.

| Profile | Layers 1–8 (20 ms frames) | Layers 9–12 |
|---|---:|---:|
| `mix-c-c-c-qe` | 128 | 32 |
| `mix-c-c-c-qd` / `mix-c-c-c-qf` | 64 | 64 |
| `mix-c-c-c-qg` | 32 | 32 |

`pipelineInfo.stages.vec.historyRing` · `historyBytes` · `historyFallback` · `sharedProjectionBytes`

Server CLI (OpenVINO / ONNX Runtime)

- `VC_HYBRID_CPU_THREADS=0` (auto) or `1`–`64` (inference thread limit).
- `VC_HYBRID_CPU_CORES=auto` / `p` / `e` / `lpe` / `llcN` (Windows, one processor group). For example, `llc1` selects cache group #1 if Windows exposes multiple last-level caches. The index is local to Windows, not a physical CCD number. A manual thread limit prefers distinct physical cores and, within each efficiency tier, fills the largest available cache group first. Auto with no limit leaves affinity unchanged. Reselect unavailable groups after hardware changes.

### OpenVINO CPU · 計算グラフの切り替え / 可选计算图 / Optional graphs

標準では、対応する 40 kHz RVC、または 48 kHz RVC の 60 フレーム窓と G の 80 フレーム窓で、CPU は 4 段のアップサンプリングを多相行列積に変換します。全段 CPU の G で標準の `rmvpe.pt` と音高窓（31 フレーム、400 ms では 63 フレーム）を使うときは、深部の畳み込み 51 層を INT8 にします。未対応のグラフでは通常の計算に戻ります。音高の判定にわずかな差が出ることがあります。

`VC_HYBRID_OV_CPU_PLAN` を指定すると標準動作を上書きできます。変数を削除して Server を再起動すると標準に戻ります。

- `off` · 上記の変換を使いません。
- `polyphase` · 多相変換だけを使います。
- `tiles` · 全段 CPU、G、200 ms、履歴 3 秒、差分推論で投影行列を 768 行ずつ処理します。
- `both` · `tiles` と `polyphase` を使います。深部の INT8 は使いません。

默认对符合条件的 40 kHz RVC 解码器，以及 48 kHz 解码器的 60 帧窗口和 G 档 80 帧窗口使用多相融合。全 CPU 的 G 档使用标准 `rmvpe.pt` 和 31 帧音高窗口（400 ms 时为 63 帧）时，还会把深层 51 个卷积转为 INT8。音高判定可能略有变化。不支持时回退。用 `off` 关闭两项，`polyphase` 只用多相融合，`tiles` 只做投影分块（全 CPU、G、200 ms、3 秒历史、增量推理），`both` 组合后两项。删除变量并重启 Server 恢复默认。

CPU uses polyphase upsampling for compatible 40 kHz RVC decoders and for 48 kHz models with a 60-frame window or an 80-frame G window. All-CPU G with the standard `rmvpe.pt` and a 31-frame pitch window (63 at 400 ms) also uses INT8 for 51 deep convolutions. Pitch decisions can differ slightly. Unsupported graphs fall back independently. Override with `off` for neither, `polyphase` for upsampling alone, `tiles` for 768-row projection tiles alone (all-CPU G, 200 ms, 3 s, incremental), or `both` for tiles and polyphase. Unset and restart Server to restore defaults.

全段 CPU の G（200 / 400 ms）では、対応する 40 / 48 kHz RVC v2 の残差畳み込み 72 層を INT8 で実行します。最終 18 層では、モデルごとに合成入力からチャンネル別の振幅を求め、重みとのバランスを取ります。校正やコンパイルに失敗すると 54 層、続いて浮動小数点へ戻ります。`VC_HYBRID_OV_Q72=0` で最終段を FP32 に、`VC_HYBRID_OV_CPU_PLAN=floatdecoder` でデコーダー全体を浮動小数点に戻せます。

全 CPU G 档、200 或 400 ms、支持的 40 / 48 kHz RVC v2 使用 72 层残差卷积 INT8。末级 18 层以合成输入逐通道校准，平衡激活值和权重的范围。校准或编译失败时先回退到 54 层，再回退到浮点。`VC_HYBRID_OV_Q72=0` 保持末级 FP32，`VC_HYBRID_OV_CPU_PLAN=floatdecoder` 只关闭解码器量化。

On supported all-CPU G graphs (40 or 48 kHz RVC v2, 200 or 400 ms), 72 residual convolutions use INT8. Eight synthetic probes measure activation peaks. The last 18 layers balance input channels against their weights before quantization. Calibration or compilation failure retries 54 layers, then float. Set `VC_HYBRID_OV_Q72=0` for a float final stage or `VC_HYBRID_OV_CPU_PLAN=floatdecoder` to disable decoder quantization. Inspect `pipelineInfo.stages.rvc` for `decoderInt8`, `decoderCalibration`, `channelFallback` and `decoderInt8Fallback`.

OpenVINO GPU では対応する 40 / 48 kHz デコーダーの多相アップサンプリングと、60 / 80 フレーム窓の受容野に合わせた切り詰めを各プリセットで使えます。`VC_HYBRID_OV_GPU_POLYPHASE=0` で従来の経路に戻せます。NPU と ROCm の新しい処理は実機未検証です。`VC_HYBRID_EXPERIMENTAL_DECODER=1` で試せます。

OpenVINO GPU 各档对支持的 40 / 48 kHz 解码器使用多相上采样，60 / 80 帧窗口可按感受野精准裁剪。设 `VC_HYBRID_OV_GPU_POLYPHASE=0` 可恢复原路径。NPU 与 ROCm 的新解码路径未经实机验证，需显式设置 `VC_HYBRID_EXPERIMENTAL_DECODER=1`。

OpenVINO GPU uses polyphase upsampling on compatible 40 or 48 kHz decoders and precise receptive-field cuts for 60/80-frame windows across presets. Set `VC_HYBRID_OV_GPU_POLYPHASE=0` to restore the previous path. Experimental NPU and ROCm paths require `VC_HYBRID_EXPERIMENTAL_DECODER=1`. NPU targets 64 INT8 layers in those windows (offline option `--experimental-decoder`). ROCm protects eight sensitive convolutions from autocast on the mixed-precision PTH path. Neither has been verified on physical target hardware.

### 内蔵 GPU で CPU の負荷を抑える · 核显低 CPU 占用 · Integrated GPU with light CPU assistance

試すには Server の起動前に `VC_HYBRID_OV_IGPU=1` を設定し、D / F / G の 3 段すべてで同じ OpenVINO 内蔵 GPU（混合精度）を選びます。対応する 40 / 48 kHz モデルでは、CPU の使用が許可されていれば、正弦波の生成だけを CPU 1 スレッドで処理します。標準の PT 重みと 3 秒の履歴では、200 ms（G は 400 ms も）で特徴量を再利用できます。200 ms では音高推定の一部を INT8 で実行します。初回の準備は長くなり、声の細部が変わることがあります。既定はオフです。

实验开关 `VC_HYBRID_OV_IGPU=1` 在 Server 启动前设置。D / F / G 三阶段需选择同一块 OpenVINO 核显和混合精度。对于支持的 40 / 48 kHz 模型，允许使用 CPU 时只把正弦激励交给单线程 CPU。标准 PT 权重、3 秒历史、200 ms 分块（G 还支持 400 ms）可复用内容特征。200 ms 时会尝试音高网络深层 INT8。首次编译更久，声音细节可能变化。默认关闭。

Set `VC_HYBRID_OV_IGPU=1` before starting Server to opt in. Select the same integrated OpenVINO GPU with mixed precision for all three stages in D, F or G. For supported 40 or 48 kHz models only the sine source runs on one CPU thread when permitted. Standard PT weights and 3 s history allow feature reuse at 200 ms (also 400 ms in G). At 200 ms, the pitch model attempts deep INT8 convolutions. Initial compilation can take longer and voice details may change. Check `integrated`, `refreshFrames`, `phaseDevice`, `deepInt8` and `integratedFallback` in the relevant stages. Unset the flag and restart to restore defaults.

200 ms では、内蔵 GPU に各ストリーム専用の履歴を 2 面用意し、読み出しと書き込みを交互に切り替えます。D / F / G の更新幅は 64 / 48 / 32 フレームで、話し始めの 3 ブロックは 64 フレームです。D と F は励振信号の畳み込みを隣接する区間の行列積に置き換えます。インデックスが 64 MiB 以下なら、混合が 0 でも準備中に読み込むことがあります。混合率は変わりません。

200 ms 时每路各有两组核显历史缓存，交替读写。D / F / G 分别刷新 64 / 48 / 32 帧，开口前 3 块统一用 64 帧。D 和 F 把激励下采样卷积改写为相邻窗口的矩阵乘。即使索引混合为 0，也会尝试提前读取不超过 64 MiB 的索引，混合比例保持不变。

At 200 ms each stream alternates between two private GPU history buffers. D / F / G refresh 64 / 48 / 32 frames, using 64 for the first three blocks at onset. D and F evaluate excitation downsampling with matrix products over adjacent windows. An index up to 64 MiB may be primed at startup even at zero mix. This leaves the mix unchanged. Check `residentHistory`, `residentFallback` and `packedSource` on the relevant stages. Unsupported remote tensors fall back to host history. A failed update retries the current block with the full graph.

### ContentVec · 無音時のストリーム状態

履歴を持つエンコーダーは、無音でも毎ブロック処理できる場合に限り、`stages.vec.advanceOnIdle` に真偽値の `true` を返せます。音高と合成が独自の状態を持たず、入力履歴とリサンプル後の信号がともに完全なゼロのときだけ処理を省きます。ストリームごとに設定を確認し、先頭ブロックで初期化してください。

有状态的内容编码器如果支持在静音时继续逐包更新，可以返回布尔值 `stages.vec.advanceOnIdle = true`。仅当音高和合成阶段无内部状态，且输入历史与重采样后的信号全零时，才允许跳过计算。每路独立声明，首包初始化。

A streaming encoder may set `stages.vec.advanceOnIdle` to boolean `true` to keep running once per silent block. Skipping requires stateless pitch and synthesis stages and exact zero input and resampled histories. Advertise this per stream and initialize on its first block.

### ContentVec · OpenVINO CPU

RVC の自動選択で全段 CPU を使う場合は G から始めます。全段 OpenVINO CPU、G（200 / 400 ms）または F（200 ms）、履歴 3 秒、標準の `hubert_base.pt` では、8 種類の合成音で入力範囲を測ります。F は第 4・6・8・10・11・12 層を浮動小数点で残し、ほかの 6 層の FFN 投影 12 個を INT8 にします。G は先頭 9 層の FFN 投影 18 個に INT8 を使い、末尾 3 層は FP16 の重みと浮動小数点演算を残します。差分推論では初回と差分で同じグラフを使い、履歴は各音声に分けます。`VC_HYBRID_OV_CPU_PLAN=floatcontent` で音高とデコーダーの高速化を残したまま、特徴抽出を元に戻せます。

全 CPU 的 RVC 自动档从 G 开始。全程 OpenVINO CPU、G 档（200 或 400 ms）或 F 档（200 ms）、3 秒历史和标准 `hubert_base.pt` 下，用 8 组合成信号校准。F 档保留第 4、6、8、10、11、12 层的浮点运算，另外 6 层的 12 个前馈投影用 INT8。G 档前 9 层的 18 个前馈投影用 INT8，末三层保留 FP16 权重与浮点运算。开启增量推理后，完整刷新和增量共用一张计算图，每路历史独立。设为 `floatcontent` 可保留音高和解码优化，单独还原内容特征路径。

Automatic all-CPU RVC starts at G. For OpenVINO CPU throughout, G (200 or 400 ms) or F (200 ms), 3 seconds of history and the standard `hubert_base.pt`, eight synthetic signals calibrate activation ranges. F keeps layers 4, 6, 8, 10, 11 and 12 in floating point and uses INT8 for the 12 feed-forward projections in the other layers. On G the first nine layers use INT8 for 18 feed-forward projections. The last three retain FP16 weights and floating-point arithmetic. Incremental mode shares one compiled graph across full and partial refreshes with independent history per stream. Set `VC_HYBRID_OV_CPU_PLAN=floatcontent` to keep only the pitch and decoder optimizations. Inspect `pipelineInfo.stages.vec.contentInt8` and `sharedContentGraph`.

履歴の末尾を再計算するときも、時間は新しい入力分だけ進めます。差分出力の行が足りないときは、不完全な履歴を破棄して同じ入力を全体グラフで処理し直します。

重新计算历史末尾时，时间轴只按新增帧推进。增量输出缺行时，丢弃未完成的缓存更新，用完整计算图重算当前分块。

Revising the history tail advances the clock only by the new frames. If an update returns too few rows, the stream discards the partial history and retries the same packet on the full graph.

Check `pipelineInfo.stages.rvc.polyphase`, `pipelineInfo.stages.f0.deepInt8` and `pipelineInfo.stages.vec.projectionTileRows` for actual use.

ローカルの重みで照合 · 使用本地权重核对 · Optional parity test (OpenVINO CPU + ONNX Runtime)

```powershell
$env:VC_TEST_HUBERT_PT = (Resolve-Path .\hubert_base.pt).Path
python -m unittest hybrid.tests.test_ov_history
```

### 40 kHz · RVC v2 F0

標準の 40 kHz モデルでは、音声の入出力は 48 kHz のままです。TensorRT-RTX は波形の生成に必要な範囲だけを計算します。OpenVINO の実行情報では `sampleCuts` が各段で省いた位置の数、`polyphase` が多相アップサンプリングの適用を示します。CPU の G で量子化の影響を切り分けるには、`VC_HYBRID_OV_CPU_PLAN=floatdecoder` で比較できます。

标准 40 kHz 模型仍使用 48 kHz 音频输入输出。TensorRT-RTX 只合成所需的波形范围。OpenVINO 运行信息里的 `sampleCuts` 表示各级跳过的位置数，`polyphase` 表示是否使用多相上采样。CPU 的 G 档可用 `VC_HYBRID_OV_CPU_PLAN=floatdecoder` 单独对照浮点解码。

Standard 40 kHz models keep 48 kHz audio I/O. TensorRT-RTX limits synthesis to the required waveform region. In OpenVINO diagnostics, `sampleCuts` lists the positions skipped at each stage and `polyphase` indicates polyphase upsampling. To isolate decoder quantization on CPU preset G, compare with `VC_HYBRID_OV_CPU_PLAN=floatdecoder`.

### 発話の再開 · 静音唤醒 · Wake-up checks

親リポジトリから 48 kHz モノラル PCM16 の音声で実行します。各例は独立しています。入力はローカルで処理し、録音・再生は行いません。

在主仓库中使用 48 kHz 单声道 PCM16 语音。下面两条命令独立运行，不采集麦克风或播放音频。

Run either example from the parent checkout with a 48 kHz mono PCM16 speech file. Neither command opens a microphone or plays audio.

```powershell
python -m hybrid.tests.benchmark_stream voice.pth pretrain speech.wav --tier e --lanes 5 --pacing sync --seconds 360
python -m hybrid.tests.benchmark_wake voice.pth pretrain speech.wav --profile cuda-all-e --index voice.index --block 40
python -m hybrid.tests.benchmark_wake voice.hybrid.onnx pretrain speech.wav --block 280
```

| Worker | 日本語 | 简体中文 | English |
| --- | --- | --- | --- |
| `VC_HYBRID_IDLE_SKIP=0` | 無音でも全段を実行 | 静音也完整推理 | Run all stages during digital silence |
| `VC_HYBRID_TRIM_RESIDUALS=0` | TensorRT-RTX・OpenVINO CPU/GPU・ORT CPU で段ごとの短縮を無効化 | 关闭 TensorRT-RTX、OpenVINO CPU/GPU 和 ORT CPU 的分层裁剪 | Disable progressive trimming on TensorRT-RTX, OpenVINO CPU/GPU and ORT CPU |
| `VC_HYBRID_RTX_RESIDENT=0` | TensorRT-RTX の HuBERT 重み共有を無効にします。通常は FP16 で正確に保持できる場合だけ GPU に常駐させ、演算前に FP32 に戻します | 禁用 TensorRT-RTX 的 HuBERT 权重共享。默认仅在权重可精确表示时以 FP16 常驻显存，计算前恢复 FP32 | Disable shared TensorRT-RTX HuBERT weights. By default, exactly representable weights stay on the GPU as FP16 and are cast back to FP32 before use |
| `VC_HYBRID_TRIM_RESIDUALS=1` | 対応する TensorRT-RTX の 48 kHz・200 ms では、全 5 段階で畳み込みの境界に合わせて波形を短縮します。1 で従来の方式に戻せます | TensorRT-RTX 支持的 48 kHz、200 ms 视图默认在五档融合卷积裁剪。设为 1 恢复常规路径 | Supported 48 kHz, 200 ms TensorRT-RTX decoders fuse the crop into the convolutions across all five tiers. Use 1 for the previous standard path |
| `VC_HYBRID_TRIM_RESIDUALS=precise` | フレーム単位の短縮に戻す | 回到按整帧裁剪 | Use the older whole-frame cuts |
| `VC_HYBRID_SHORT_PITCH=0` | 200 ms の D・F・G と TensorRT-RTX の E（履歴 3 秒）で RMVPE の窓の短縮を無効化 | 关闭 200 ms 分块下 D、F、G 和 TensorRT-RTX E（3 秒历史）的短音高窗口 | Disable short RMVPE windows at 200 ms for D, F, G and TensorRT-RTX E (3 s history) |
| `VC_HYBRID_E_QUERIES=0` | E の全位置を計算。標準常駐 ContentVec・TensorRT-RTX・200 ms・履歴 10 秒では通常、第 10・11・12 層で末尾 320・240・159 位置を保持 | E 恢复完整编码。标准常驻 ContentVec、TensorRT-RTX、200 ms 分块、10 秒历史时，第 10、11、12 层默认保留末尾 320、240、159 个位置 | Restore full encoding on E. With resident standard ContentVec on TensorRT-RTX at 200 ms and 10 s history, layers 10, 11 and 12 normally keep the last 320, 240 and 159 positions |
| `VC_HYBRID_D_QUERIES=0` | D の全位置を計算。同じ構成で履歴 3 秒のとき、第 12 層は通常 91 位置 | D 恢复完整编码。同样配置下，3 秒历史时第 12 层默认保留 91 个位置 | Restore full encoding on D. With the same setup and 3 s history, layer 12 normally keeps 91 positions |
| `VC_HYBRID_F_QUERIES=0` | F の全位置を計算。履歴 3 秒では第 7・10・12 層で通常 128・88・51 位置を保持 | F 恢复完整编码。3 秒历史时第 7、10、12 层默认保留 128、88、51 个位置 | Restore full encoding on F. At 3 s history, layers 7, 10 and 12 normally keep 128, 88 and 51 positions |
| `VC_HYBRID_G_QUERIES=0` | 最速 G で HuBERT の全区間を計算します。標準の常駐モデル・200 ms・追加 3 秒では通常、第 7・10・12 層の出力位置を 96・56・31 に絞ります。声の立ち上がりが変わることがあります | 让 G 恢复完整内容计算。默认常驻嵌入器、200 ms 分块、3 秒历史下，第 7、10、12 层分别保留 96、56、31 个位置，可能改变起音 | Restore full HuBERT context in G. With the standard resident encoder, 200 ms blocks and 3 s history, layers 7, 10 and 12 keep 96, 56 and 31 query positions. Speech onsets may change |
| `VC_HYBRID_OCTAVE_GUARD=1` | 原音の周期で孤立したオクターブ差を検査 | 用原声周期检查孤立八度跳变 | Check isolated octave jumps against input periodicity |
| `VC_HYBRID_ADAPTIVE_INDEX=1` | L2 検索の混合率を距離で調整 | 按 L2 距离降低索引混合率 | Attenuate the L2 index mix on weak matches |
| `VC_HYBRID_ADAPTIVE_FADE=1` | 周期フェードを試す | 实验性周期淡化 | Try a period-aligned fade inside the selected overlap |
| `VC_HYBRID_OV_CACHE_DIR` | 専用の絶対パス | 本机私有缓存绝对路径 | Absolute path to a private local cache directory |
| `VC_HYBRID_OV_CACHE_MB` | 容量の目安、既定 1024 MiB | 缓存容量目标，默认 1024 MiB | Cache budget in MiB, default 1024 |

OpenVINO の永続キャッシュは初期設定で無効です。コンパイル済みモデルを含むため、共有先や同期先は使わないでください。削除するときは Worker を終了し、保存先の設定を維持したまま次を実行します。

OpenVINO 磁盘缓存默认关闭，包含编译后的模型。请使用私有目录，避开共享与同步文件夹。清理前先停止 Worker，保留缓存路径设置，再执行下方命令。

OpenVINO disk caching is off by default. Cached data includes compiled models. Avoid shared or synced storage. Stop the Worker and keep the cache path set before clearing it.

```powershell
python -m hybrid.ov_gpu --clear-cache
```

### 別の場所から · 独立检出 · Separate checkout

```powershell
python build.py dist/hybrid-local --host E:\src\voice-changer
```

[`VERSION`](VERSION) → `rvc-hybrid-engine-<version>-windows-x64-cpu.zip` + `SHA256SUMS`
