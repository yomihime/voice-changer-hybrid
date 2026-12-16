# Hybrid 1.15.0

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
.\.venv\Scripts\python.exe -B hybrid/build.py dist/hybrid-1.15.0
```

<a id="rocm"></a>
### ROCm 診断 · 诊断 · Diagnostics

MIGraphX 用の独立した環境で、親リポジトリのルートから実行します。最初に行列積を検証し、必要に応じて各段の変換済みグラフを指定します。実際の音声は使いません。

在独立的 MIGraphX 环境中从主仓库根目录运行。先验证矩阵乘法，也可指定各阶段的已转换模型。只使用合成输入。

Use a separate MIGraphX environment at the parent repository root. Check matrix multiplication first. Optionally test each prepared graph with synthetic inputs. A successful matrix check alone does not establish model compatibility.

```sh
python -m hybrid.rocm
python -m hybrid.rocm --stage vec --model path/to/content.onnx --frames 147840
python -m hybrid.rocm --stage f0 --model path/to/pitch.onnx --frames 30720
python -m hybrid.rocm --stage rvc --model path/to/decoder.onnx --frames 23040
```

`--frames` is the stage graph length at 48 kHz. Supply the actual length for fixed graphs. Each check requires GPU node assignment and reports setup time, the first run and the median of five warm runs. CPU-only fallback fails the check. To enable the worker route directly, set `VC_HYBRID_ROCM=1` and `VC_HYBRID_POLICY=111` in an ORT-capable worker environment. Choose `mix-r-o-o` for content only or `mix-r-r-r` for all three stages.

### 別の場所から · 独立检出 · Separate checkout

```powershell
python build.py dist/hybrid-1.15.0 --host E:\src\voice-changer
```

`VERSION` → `rvc-hybrid-engine-1.15.0-windows-x64-cpu.zip` + `SHA256SUMS`
