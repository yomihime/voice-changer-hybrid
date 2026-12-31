# Voice Changer Hybrid

日本語 · [简体中文](README.zh-CN.md) · [English](README.en.md)

**Hybrid は [Voice Changer](https://github.com/yomihime/voice-changer) の標準推論エンジンです。** [如月怜 (yomihime)](https://github.com/yomihime) が開発・保守しています。RVC v2 は声の細かさと PC の負荷に合わせて 5 段階から選べます。Beatrice V2 rc.0 は ONNX で動きます。

**Hybrid 1.20.0** は Client と Server がどちらも **1.1.0 以上** で使えます。Desktop 1.0.0 では引き続き Hybrid 1.19.0 をお使いください。 [配布ページ](https://github.com/yomihime/voice-changer-hybrid/releases/tag/v1.20.0)

Hybrid 1.20 では、対応する RTX と 32/40/48 kHz・F0 ありの標準 RVC v2 PTH なら **TensorRT-RTX** だけで 5 段階を使えます。PyTorch CUDA にも切り替えたいときは、両方にチェックを入れてください。RTX 20 シリーズなどでは対応する PyTorch CUDA を選んでください。

両方を入れたときは、標準の 40 / 48 kHz・F0 ありの RVC v2 PTH で「自動」を選ぶと、TensorRT-RTX が優先されます。埋め込みモデルは既定のまま、CUDA Graph はオン、音高の一括処理はオフにしてください。

**推論設定 → ランタイム** で「自動」「TensorRT-RTX」「PyTorch CUDA」を切り替えられます。迷ったら「自動」がおすすめ。手動で選んだ方式が使えない場合は、勝手に切り替えずお知らせします。

Hybrid 1.20 からは `hubert_base.pt` と `rmvpe.pt` を使います。Server に同じ重みがあれば、もう一度ダウンロードする必要はありません。PyTorch は直接読み込み、TensorRT-RTX はメモリ上で変換します。OpenVINO と ONNX Runtime は初回に必要なグラフだけをローカルに保存します。標準の PTH なら ONNX Runtime と OpenVINO は省けます。

Hybrid の RVC で、GPU メモリの使い方を見直し、CPU や Intel 内蔵 GPU での処理も軽くしました。 無音が続くと計算の一部を休ませ、話し始めに必要な音の履歴は残します。

ゲームや配信と一緒なら 200 ms から始めてみてください。音が滑らかなら、160 ms、120 ms と少しずつ短くできます。

「自動」が選ぶのはランタイムです。品質は自分で選べます。ゲーム中に負荷が上がっても、選んだ段階は変わりません。

<a id="presets"></a>

軽量版も試したいときは、Server で[使いたい重みだけ](WEIGHTS.md#ja)を用意してください。Client の「推論設定」で組み合わせを選べます。プリセットを変更しても、この選択は変わりません。

## 声に合わせて選ぶ 5 段階

まずは E で、いつものひと言を。次に同じ声で、最初の子音と語尾の息を聴き比べてみてください。演算精度のほかに、過去の声をどこまで使い、何を計算し直すかが変わります。

| 設定 | こんなとき | 復号履歴の上限 | 主な処理 |
| --- | --- | ---: | --- |
| **A** 最高品質 | 高い声や抑揚を大切にしたい | 9.96 s | 安定した高音を再確認し、細かい音量変化や周期に合わせてつなぐ |
| **E** 高品質（標準） | ふだんの通話や配信 | 2.96 s | 内容を全区間で読み、音高だけを短い窓で推定 |
| **D** バランス | ゲーム中の負荷を抑えたい | 1.6 s | 内容特徴の最終層だけを末尾 91 位置に絞る |
| **F** 高速 | ほかの処理にも余裕を残したい | 0.8 s | 後半の 3 層を 128 → 88 → 51 位置に短縮。小さな息が弱まることも |
| **G** 最速 | 軽さを最優先にしたい | 0.4 s | 同じ層で 96 → 56 → 31 位置を残し、波形合成も短縮。子音の出だしに注意 |

表は標準の ContentVec を使う TensorRT-RTX、200 ms、追加 3 秒の例です。履歴の上限は待ち時間ではありません。追加 3 秒なら A も E も復号に使える過去は最大 2.96 秒です。追加 10 秒の E は内容抽出の最後の 3 層を段階的に短縮します。他の機器や設定では処理が変わります。

[計算と音の比較](https://github.com/yomihime/voice-changer/blob/master/docs/development/hybrid-optimizations.md) · [RVC Sound Lab](https://yomihime.github.io/rvc-sound-lab/#presets)

## 最初に選ぶもの

| 使いたい声 | Server で用意するもの |
| --- | --- |
| 標準の RVC v2 PTH | 対応する RTX なら **TensorRT-RTX** 単体で使えます。RTX 20 シリーズなどは **PyTorch CUDA** をどうぞ。 |
| 対応する RVC v2 ONNX | **ONNX Runtime** または **OpenVINO**。CPU だけで始めるなら ONNX Runtime CPU が最小構成です。 |
| Beatrice V2 rc.0 ZIP | **OpenVINO CPU** がおすすめ。ZIP は開かず、そのまま専用モードで使えます。 |

1. [デスクトップ版](https://github.com/yomihime/voice-changer/releases)の `Start.bat` で両方の画面を開きます。
2. Server の「構成」で Hybrid とランタイムを選び、[バージョンに合う重み](https://github.com/yomihime/voice-changer/blob/master/docs/windows-setup.md#pth)を用意します。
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

[使い方](https://github.com/yomihime/voice-changer/blob/master/docs/README.md) · [声の通り道](https://github.com/yomihime/voice-changer/blob/master/docs/architecture.md)

[重みの出典と利用条件](WEIGHTS.md)

[MIT](LICENSE) は Hybrid のコードに適用されます。音声モデル、重み、実行環境にはそれぞれの利用条件があります。Beatrice は ONNX で処理し、公式 DLL は同梱しません。
