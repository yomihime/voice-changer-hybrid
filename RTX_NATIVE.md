# TensorRT-RTX 単独実行 · Windows x64

[ビルド手順](BUILD.md) · [简体中文](#zh) · [English](#en)

音声変換の 3 段を TensorRT-RTX で実行し、CUDA ドライバーからストリームとメモリを直接管理します。内容特徴の展開、音高の処理と位相の計算を CUDA Graph にまとめます。A の高音補正と各ストリームの履歴、音量、つなぎ目には NumPy を使います。PyTorch と ONNX Runtime は実行時に不要です。ONNX はグラフの構築に使います。

対象は、対応する RTX と Python 3.12、検証済みの `hubert_base.pt` / `rmvpe.pt`、Hybrid で書き出した 32/40/48 kHz・F0 付き RVC v2 デコーダーです。標準の 32/40/48 kHz・F0 付き RVC v2（ZIP 形式、プロトコル 2～4）は親リポジトリの `--portable` で変換できます。元の PTH はそのまま残ります。下の構成には FAISS やサーバーは含まれません。Server の単体構成は `rtx-only` です。

各ステージで重みと入出力をまとめて確保します。さらに VRAM を節約したい場合は、起動前に `VC_HYBRID_RTX_COMPACT_F0=1` を設定できます。A・E・D では `rmvpe.pt` の大きな畳み込み重みを元の FP16 で保持し、計算時に FP32 で正規化を復元します。ブロックごとの処理時間が少し増えるため、既定では無効です。F・G は従来の設定を使います。切り替えると音高推定用のキャッシュが別に作られます。

<a id="zh"></a>
## 独立运行

三段网络都用 TensorRT-RTX，直接通过显卡驱动管理显存和流。内容特征展开、音高处理和相位计算合入 CUDA Graph。A 档高音修正、各路历史、音量和拼接仍用 NumPy。ONNX 用来构图，运行时无需 PyTorch 或 ONNX Runtime。

请准备兼容 RTX、Python 3.12、已校验的两份 PT 基础权重及 Hybrid 导出的 32/40/48 kHz 带音高 RVC v2 解码器。主仓的 `--portable` 可直接转换标准 32/40/48 kHz、带音高的 RVC v2 PTH（ZIP 格式、协议 2～4），并保留原文件。Server 的独立安装选项为 `rtx-only`，以下最小依赖不含 FAISS 和服务端。

每个阶段把权重和输入输出放在一块连续显存中。若想进一步节省显存，可在启动前设置 `VC_HYBRID_RTX_COMPACT_F0=1`。A、E、D 会保留 `rmvpe.pt` 中大型卷积核原有的 FP16 权重，在计算时用 FP32 恢复归一化后的权重。每块耗时会略有增加，默认关闭。F、G 保持原有设置。切换后音高模型会单独建立缓存。

<a id="en"></a>
## Standalone execution

All three networks use TensorRT-RTX. The CUDA driver manages streams and memory. CUDA Graph handles feature expansion, pitch conditioning and phase. NumPy handles high-note refinement on A, per-lane history, envelope and stitching. ONNX constructs the graphs. Neither PyTorch nor ONNX Runtime is needed during inference.

Use a compatible RTX GPU, Python 3.12, the two verified PT checkpoints and a trusted Hybrid export of a 32/40/48 kHz RVC v2 voice with F0 and external sources. Use `--portable` from the parent checkout for standard 32/40/48 kHz RVC v2 F0 PTH files (ZIP, protocols 2–4). The original file is kept. The Server package uses the `rtx-only` variant. The minimal dependencies exclude FAISS and the server.

Each stage allocates its weights and I/O in one contiguous device buffer. To save more VRAM, set `VC_HYBRID_RTX_COMPACT_F0=1` before startup. On A, E and D the largest convolution kernels retain their original FP16 values from `rmvpe.pt`. FP32 scaling restores the normalized weights at execution time. This option adds a little processing time per block and is off by default. F and G are unchanged. The compact pitch model has its own cache entry.

### 実行例 · 示例 · Example

```powershell
# From the parent checkout, in a clean CPython 3.12 x64 environment
python -m pip install --only-binary :all: --require-hashes -r hybrid/requirements-rtx-native.txt
$env:VC_HYBRID_ACCEL = "graph"
# Optional. Use a local, private cache for plans generated on this machine.
$env:VC_HYBRID_RTX_CACHE = Join-Path $env:LOCALAPPDATA "VoiceChanger\StandaloneRTX"
python -B -m unittest hybrid.tests.test_rtx_native hybrid.tests.test_rtx_store
python -B -m server.model_converter --portable voice.pth voice.hybrid.onnx
```

```python
from contextlib import closing
from pathlib import Path

from hybrid.engine import Options
from hybrid.rtx_native import create

# A / E / D / F / G = cuda-all / cuda-all-e / cuda-all-d / cuda-all-f / cuda-all-g
options = Options(extra=144000, overlap=4080)
with closing(create(Path("voice.hybrid.onnx"), Path("pretrain"), "cuda-all-e")) as main:
    main.warmup(9600, options)
    with closing(main.fork()) as second:
        # Supply one 200 ms block of mono int16 PCM per lane, 48 kHz.
        out_a = main.process(block_a, options)
        out_b = second.process(block_b, options)
```

- 各ストリームは 1 スレッドから操作します。同じ形状なら計算資源を共有し、履歴は独立します。別の音色は `main.fork(other_onnx)` で指定します。
- 每路由单一线程操作。同形状共享前端，同音色还共享解码器。不同音色用 `main.fork(other_onnx)`。各路历史独立，共用工作区的阶段会排队。改变分块或历史长度导致形状变化时，该路会独立重建。
- Keep one owner per lane. Matching shapes share front ends, identical voices also share the decoder. Use `main.fork(other_onnx)` for another voice. Timelines remain separate. Stages sharing scratch space serialize. A shape change rebuilds that lane separately.

### プリセット間の共有 · 跨档位共享 · Sharing across presets

- 同じ GPU 上で別のプリセットを開くときは `share_with` にウォームアップ済みのエンジンを渡します。新しいエンジンの準備が終わるまで元のエンジンを閉じないでください。検証済みの PT のうち、外部に保持する重みと一致するコンパイル結果を共有します。音声の履歴、位相、クロスフェードは各ストリームが管理します。
- 同一 GPU 切换档位时，把已预热的引擎传给 `share_with`，等新引擎预热成功再关闭原引擎。只读外置权重按已验证的 PT 和布局复用，编译计划完全匹配时可复用同一引擎。各路独立维护音频历史、相位和淡化状态。
- Pass a warmed engine on the same GPU as `share_with`. Keep it open until the new preset warms up. Matching verified PT bindings share immutable weights. Matching plan keys can reuse a compiled engine. Audio history, phase and crossfade state remain local to each stream.

```python
with closing(create(model, pretrain, "cuda-all-e")) as quality:
    quality.warmup(9600, options)
    with closing(create(model, pretrain, "cuda-all-d", share_with=quality)) as balanced:
        balanced.warmup(9600, options)
        out = balanced.process(block, options)
```

- 初回の準備は 3 段階を並行して進めます。メインメモリに余裕がないときは `VC_HYBRID_RTX_PARALLEL=0` で順番に読み込めます。
- 三个阶段默认并行准备。若系统内存紧张，可设置 `VC_HYBRID_RTX_PARALLEL=0` 依次加载。
- All three stages prepare concurrently by default. Set `VC_HYBRID_RTX_PARALLEL=0` to load them in sequence when system memory is limited.

### RMVPE

音高の入力が 4,960 サンプルのとき、最深部の時間軸は 1 行です。`rmvpe.pt` ではゼロにしか掛からない上下の行を自動で省きます。この形状では上記の軽量設定より優先されます。

音高输入为 4,960 个采样点时，最深层的时间轴只剩一行。`rmvpe.pt` 自动省去只与零填充相乘的上下两行卷积核。此时优先应用这项裁剪，上面的紧凑选项不生效。

With 4,960 input samples, the deepest pitch layer has one time row. For `rmvpe.pt`, the two outer kernel rows multiply only padding and are automatically omitted. This takes precedence over compact mode for that shape.

### ContentVec の履歴 · 内容特征历史 · Content history

単独版で `hubert_base.pt` を使い、分割を 200 ms にしたときの設定です。過去の特徴を FP16 で記憶し、新しい部分だけを GPU 上で更新します。無音から戻るときは最初の 3 ブロックを全区間で計算します。再開時に待たずに済むよう、通常用と再開用のグラフを起動時に準備します。長い履歴では処理が軽くなりますが、音色が少し変わることがあります。

独立版使用 `hubert_base.pt`、200 ms 分块时，按下表复用历史。GPU 以 FP16 保存历史特征，只写回新计算的部分。静音后重新开口的前三块按完整窗口计算。启动时会预热增量和重建两张图。长历史下可减少计算量，音色可能略有变化。

Standalone RTX uses the following defaults with `hubert_base.pt` and 200 ms blocks. The GPU stores history in FP16 and writes back only the refreshed features. Both graphs warm up before streaming. The first three blocks after silence rebuild the full window. Reusing history reduces work on long windows and can change the sound slightly.

| プリセット / 档位 / Preset | 3 s | 10 s |
|---|---|---|
| A | Off | Off |
| E | Off | Layer |
| D | Off | 64 |
| F | Off | 64 |
| G | Off | 32 |

履歴を使う場合、再開用と更新用のグラフは 72 個の射影行列を共有します。元の値に正確に戻せる重みだけを FP16 で保持し、各層の入力が揃った時点で FP32 に戻します。常駐する射影行列は 324 MiB から 162 MiB に減ります。実際の VRAM 使用量は作業領域によって変わります。

启用历史复用时，重建图与增量图共享 72 个投影矩阵。只将能精确还原的权重以 FP16 常驻，各层输入就绪后再展开为 FP32。投影矩阵本身从 324 MiB 降到 162 MiB，实际显存节省量取决于运行时工作区。

With history reuse enabled, the rebuild and update graphs share 72 projection matrices. Only weights that round-trip exactly are stored in FP16. Each layer expands its weights to FP32 when its input is ready. The resident matrices shrink from 324 to 162 MiB. Total VRAM savings depend on the runtime workspace.

3 秒では声の立ち上がりを優先し、通常の処理を使います。1 フレームは 20 ms です。Layer では最初の 8 層で 128 フレーム、残りの 4 層で 32 フレームを更新します。ほかの履歴長では通常の計算に戻ります。VRAM が少ないときは追加グラフの作成を見送ります。Server 起動前に `VC_HYBRID_RTX_REFRESH` で指定できます。無効は `0`、固定は `32` / `64`、層別は `layer`。変数を削除して再起動すると表の設定に戻ります。A は常に無効です。

3 秒时优先保留原有起音，使用常规计算。每帧 20 ms。Layer 表示前 8 层刷新 128 帧，后 4 层刷新 32 帧。其他历史长度保留常规计算，显存紧张时跳过新图构建。可在启动 Server 前设置 `VC_HYBRID_RTX_REFRESH`，用 `0` 关闭复用、`32` 或 `64` 固定帧数、`layer` 启用分层。删除变量并重启即可恢复默认。A 始终关闭。

At 3 seconds the standard path preserves the original onset. One frame is 20 ms. Layer refreshes 128 frames in the first eight layers and 32 in the last four. Other history lengths retain the standard path. Low VRAM prevents new history graphs from being built. Before starting Server, set `VC_HYBRID_RTX_REFRESH` to `0` to disable reuse, `32` or `64` for a fixed width, or `layer` for the layered schedule. Unset and restart to restore the defaults. A always keeps the standard path.

3 秒だけ畳み込みの履歴を試す場合は `VC_HYBRID_RTX_REFRESH=conv` を指定します。E / D / F / G で直近 32 フレームの投影を更新し、残りを FP32 で再利用します。注意機構は各プリセットの範囲で再計算します。10 秒では表の設定が適用されます。計算量は減りますが、VRAM の使用量が増え、声の響きが変わることがあります。

设置 `VC_HYBRID_RTX_REFRESH=conv` 可在 3 秒历史下试用卷积缓存。E、D、F、G 只刷新最近 32 帧的投影，较早的投影以 FP32 复用。注意力仍按各档的范围重算。10 秒沿用上表设置。此选项减少计算量，但需要额外显存，音色可能略有变化。

Use `VC_HYBRID_RTX_REFRESH=conv` to try convolution reuse at 3 seconds. E, D, F and G refresh the most recent 32 projected frames and reuse older projections in FP32. Each preset still computes attention over its usual query range. At 10 seconds the table above applies. This saves arithmetic at the cost of extra VRAM and may change the sound.

### キャッシュ · 缓存 · Cache

- 同じコンパイル結果はプリセットをまたいで共有します。Server の「ストレージ」で GPU キャッシュを個別に削除できます。次回は再コンパイルが必要です。先読みはローカル接続の待機時のみ。予備のグラフは最大 1 件で、音声履歴や位相は引き継ぎません。
- 不同档位的编译结果按内容去重。在 Server 存储管理中可单独清理 GPU 缓存，清理后需要重新编译。预测预热只在本机空闲时执行，最多保留一套备用计算图。每路音频的历史和相位独立。
- Identical plan sections share storage across presets. Clear the GPU cache separately in Server storage settings to force a rebuild. Prewarm runs on idle local connections and keeps at most one spare graph set. Each stream keeps its own audio history and phase.

### 変声中の切り替え · 实时切换 · Live switching

本機の TensorRT-RTX では、単体版でも PyTorch 同梱版でも、同じ GPU のまま品質、ブロック長、追加履歴、クロスフェード、導入済みの重みをまとめて変更できます。対応する RVC モデルへの切り替えにも、同じ接続の履歴、位相、つなぎ目を引き継ぎます。

本机连接时，独立版和与 PyTorch 一起安装的 TensorRT-RTX 都可在同一显卡上切换档位、分块、历史长度、交叉淡化和已安装的前端权重。切换到兼容的 RVC 模型时，沿用本会话的声音历史、相位和拼接状态。

The local Host forwards a leased request without resetting the PCM sequence. The selected runtime and device assignment stay fixed. The Worker advertises eligible presets in `liveProfiles`, compatible model numbers in `liveSlots`, and support for installed ContentVec/RMVPE combinations in `liveWeights`. Requests accept a preset, an optional `slot`, a verified `weights` ID and, with `liveWindow`, an optional `window`. The `chunk` field counts groups of 128 samples. Both `extra` and `fade` count samples at 48 kHz. Changing voices resets the speaker to zero and disables index mixing. The previous route stays active during compilation.

For a different block size, the Worker waits for the first packet of the prepared size. The client gradually adjusts playback lead using overlap-add. It holds the first result until it verifies the settings. On explicit rejection it regroups the buffered input at the old size without repeating input effects. At the same block size the Worker can retry a failed first block directly on the old engine. No session sends dry audio as a fallback.

- Automatic standby retains one previous set per stream for 30 seconds. Set `VC_HYBRID_RTX_VRAM_SECONDS` to 5–3600 seconds, or use `VC_HYBRID_RTX_VRAM=off` to release it immediately. Shared and server-owned graphs remain resident while referenced.
- `VC_HYBRID_RTX_FAST=1` writes new entries uncompressed under the same disk budget. Older entries remain readable. Live compilation of a missing preset requires writable disk caching.
- With enough free memory, startup can use up to three compiler processes. `VC_HYBRID_RTX_PARALLEL=0` disables parallel building.

`VC_HYBRID_RTX_PIPELINE=0` selects staged execution. `VC_HYBRID_RTX_DISK=0` disables the standalone disk cache. The bundled PTX runs through the GPU driver. Only maintainers regenerating it need the developer toolkit.

```powershell
nvcc -ptx -arch=compute_80 --fmad=false -o hybrid/rtx_bridge.ptx hybrid/rtx_bridge.cu
```
