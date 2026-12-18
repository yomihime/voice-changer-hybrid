# Voice Changer Hybrid

日本語 · [简体中文](README.zh-CN.md) · [English](README.en.md)

[Voice Changer](https://github.com/yomihime/voice-changer) で、あなたの声を好きな音色に変えるエンジンです。お手元のモデルは PTH、ONNX、それとも ZIP？ ファイルの名前の最後を、ちょこっと見てみてね。

**Hybrid 1.17.0 · Beta 3**　Client と Server を更新したら、Server で Hybrid 1.17.0 も選んでね。

Hybrid の RVC では、40 ms や 80 ms のブロックでもクロスフェードを 85 ms に保てます。 PyTorch CUDA で長めの追加推論や最速 G の処理を軽くしました。高音の細かな違いが気になるときは、高品質 E がおすすめです。 複数人で使うときは、Server で音高の推定をまとめて処理できます。ビデオメモリーを多く使うため、初期設定ではオフです。

## 最初に選ぶもの

| 使いたい声 | Server で用意するもの |
| --- | --- |
| 標準の RVC v2 PTH | 対応する NVIDIA GPU なら **PyTorch CUDA** だけで直接読めます。 |
| 対応する RVC v2 ONNX | **ONNX Runtime** または **OpenVINO**。CPU だけで始めるなら ONNX Runtime CPU が最小構成です。 |
| Beatrice V2 rc.0 ZIP | **OpenVINO CPU** がおすすめ。ZIP は開かず、そのまま専用モードで使えます。 |

1. [デスクトップ版](https://github.com/yomihime/voice-changer/releases)の `Start.bat` で両方の画面を開きます。
2. Server の「構成」で Hybrid と必要なものを選び、ダウンロードを開始します。RVC には ContentVec 500 と RMVPE の重みも用意します。
3. サービスを起動して、Client から使用許可のある声を登録します。RVC は「自動」と「高品質」から試してみてね。

音が途切れたら「バランス」、もう少し軽くしたいときは「高速」へ。対応する RVC の設定なら最大 5 セッションでモデルを共有できます。音の高さやバッファーは一人ずつ別々です。

[声とランタイムの選び方](https://github.com/yomihime/voice-changer/blob/master/docs/hybrid.md) · [みんなで使う](https://github.com/yomihime/voice-changer/blob/master/docs/server-gui.md#shared-lan)

Intel NPU は専用モード限定の試験機能で、実機では未確認です。

### ROCm（試験対応）

Windows では Hybrid 専用の環境に [AMD 版 PyTorch](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installryz/windows/install-pytorch.html) を手動で導入します。Server で ROCm を許可して再起動し、Client で選びます。標準の特徴抽出と音高推定、元の RVC v2 PTH による復号が対象です。ONNX のみの音声モデルを ROCm で復号するには MIGraphX が必要です。専用セッション限定で、AMD 実機では未検証です。[動作確認](BUILD.md#rocm)

## 構成

- `hybrid_worker.py` と `transport.py` が Host との通信とセッションを管理します。
- `engine.py` と `stream.py` が RVC の音声処理、`runtime.py` が実行環境の選択、`torch_backend.py` が PyTorch での推論を担当します。
- `beatrice.py` と `beatrice_ov.py` が Beatrice ONNX を処理します。

[ビルドとテスト](BUILD.md) · [Client](https://github.com/yomihime/voice-changer-client) · [ライセンス](LICENSE)
