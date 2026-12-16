# Voice Changer Hybrid

日本語 · [简体中文](README.zh-CN.md) · [English](README.en.md)

[Voice Changer](https://github.com/yomihime/voice-changer) のリアルタイム音声変換エンジンです。**1.15.0** では RVC v2 と Beatrice V2 rc.0 を扱えます。

## 使い方

1. [デスクトップ版](https://github.com/yomihime/voice-changer/releases) を展開し、`Start.bat` を開きます。
2. Server の「構成」で Hybrid と使用する実行環境を導入し、サービスを起動します。
3. Client で使用許可のあるモデルと音声機器を選び、変声を開始します。

Beatrice は OpenVINO CPU を優先します。対応環境では内蔵 GPU、ONNX Runtime CPU、CUDA も選べます。モデルと学習済み重みは別途用意してください。

### ROCm（試験対応）

RVC の専用セッションで、[MIGraphX](https://onnxruntime.ai/docs/execution-providers/MIGraphX-ExecutionProvider.html) を利用できる環境が対象です。Server で ROCm を許可すると、検出した先頭の対応 GPU を Client の詳細設定から段ごとに選べます。Windows 配布版に専用ドライバーやプラグインは含まれません。AMD 実機での動作は未確認です。[動作確認](BUILD.md#rocm)

## 構成

- `hybrid_worker.py` と `transport.py` が Host との通信とセッションを管理します。
- `engine.py` と `stream.py` が RVC の推論と音声のつなぎ合わせを担当します。
- `beatrice.py` と `beatrice_ov.py` が Beatrice ONNX を処理します。

[ビルドとテスト](BUILD.md) · [Client](https://github.com/yomihime/voice-changer-client) · [ライセンス](LICENSE)
