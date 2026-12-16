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

### 別の場所から · 独立检出 · Separate checkout

```powershell
python build.py dist/hybrid-1.15.0 --host E:\src\voice-changer
```

`VERSION` → `rvc-hybrid-engine-1.15.0-windows-x64-cpu.zip` + `SHA256SUMS`
