# Voice Changer Hybrid

[日本語](README.md) · [简体中文](README.zh-CN.md) · English

**Hybrid is the default inference engine for [Voice Changer](https://github.com/yomihime/voice-changer).** Developed and maintained by [如月怜 (yomihime)](https://github.com/yomihime), it offers five RVC v2 presets for different listening and compute needs. Beatrice V2 rc.0 runs through ONNX.

**Hybrid 1.20.0** requires **Client and Server 1.1.0 or later**. Keep Hybrid 1.19.0 if you use Desktop 1.0.0. [Engine downloads](https://github.com/yomihime/voice-changer-hybrid/releases/tag/v1.20.0)

With Hybrid 1.20, a supported RTX card and a standard 32/40/48 kHz RVC v2 PTH voice with F0, **TensorRT-RTX** alone runs all five presets. Select both components to switch to PyTorch CUDA as well. For older cards such as the RTX 20 series, choose a compatible PyTorch CUDA build.

With both installed, Auto prefers TensorRT-RTX for standard 40 or 48 kHz RVC v2 PTH voices with F0. Keep the default embedder, enable CUDA Graph and turn off pitch batching.

Choose **Auto**, **TensorRT-RTX** or **PyTorch CUDA** under **Inference → Runtime**. Auto is a good starting point. A manual choice stays pinned and reports an error if unavailable.

Starting with Hybrid 1.20, Server reuses matching `hubert_base.pt` and `rmvpe.pt` files. PyTorch reads them directly. TensorRT-RTX converts them in memory. OpenVINO and ONNX Runtime generate and cache only the graphs they need on first use. With a standard PTH voice you can skip ONNX Runtime and OpenVINO.

Hybrid RVC uses GPU memory more efficiently and reduces work on the CPU and Intel integrated graphics. During sustained silence, Hybrid pauses some calculations and keeps the audio history needed when speech resumes.

Try a 200 ms block with your usual games open. If playback stays smooth, try 160 ms and then 120 ms.

Auto selects the runtime. You choose the quality preset, and it stays put even when a game gets busy.

<a id="presets"></a>

To try compact files, [prepare the weights](WEIGHTS.md#en) in Server and choose a pair in Client → Compute. Your choice stays with you across preset changes.

## What changes across the five presets?

Start on E with a familiar phrase. Listen for the first consonant, a sustained high note and the breath at the end. Along with precision, each preset chooses how much history to use and which parts to recompute.

| Preset | Best for | Decoder history cap | Processing |
| --- | --- | ---: | --- |
| **A** Ultra quality | High notes and expressive speech | 9.96 s | Refine steady high notes, track quick changes in level and try period-aligned joins |
| **E** Quality (default) | Everyday calls and streams | 2.96 s | Keep the full content window and shorten pitch analysis |
| **D** Balanced | Gaming while chatting | 1.6 s | Keep the last 91 queries in the final content layer only |
| **F** Performance | More headroom for other apps | 0.8 s | Reduce queries in three steps to 128 → 88 → 51. Quiet breaths may soften |
| **G** Ultra performance | Limited hardware or multiple streams | 0.4 s | Keep 96 → 56 → 31 queries and synthesize a shorter tail. Check consonant onsets |

Examples use resident ContentVec on TensorRT-RTX, 200 ms blocks and 3 s of extra context. The cap refers to past audio and adds no equivalent wait. At 3 s, A and E both use at most 2.96 s of decoder history. At 10 s, E progressively trims the last three content layers. Other settings and runtimes may use different paths.

[Compute and voice quality](https://github.com/yomihime/voice-changer/blob/master/docs/development/hybrid-optimizations.en.md) · [RVC Sound Lab](https://yomihime.github.io/rvc-sound-lab/en.html#presets)

## Start with your voice file

| Voice | What to set up in Server |
| --- | --- |
| Standard RVC v2 PTH | Use **TensorRT-RTX** alone on compatible RTX cards or **PyTorch CUDA** on older cards such as the RTX 20 series. |
| Compatible RVC v2 ONNX | **ONNX Runtime** or **OpenVINO**. ONNX Runtime CPU is the smallest CPU setup. |
| Beatrice V2 rc.0 ZIP | Try **OpenVINO CPU** in Exclusive mode. Leave the ZIP intact. |

1. Open `Start.bat` in the [desktop package](https://github.com/yomihime/voice-changer/releases) to launch both apps.
2. In Server → Components, choose Hybrid and your runtimes. For RVC, get the two weights listed for your engine version.
3. Start the service and import a voice you have permission to use in Client. For RVC, try Auto with the Quality preset first.

If you hear gaps, try Balanced, then Performance for a little more headroom. Up to five compatible RVC sessions can share models. Everyone gets their own pitch controls and audio buffer.

[Pick a voice and runtime](https://github.com/yomihime/voice-changer/blob/master/docs/hybrid.en.md) · [Share with friends](https://github.com/yomihime/voice-changer/blob/master/docs/server-gui.en.md#shared-lan)

Intel NPU is experimental, exclusive to single-user sessions and untested on hardware.

### ROCm (experimental)

On Windows, install [AMD PyTorch](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installryz/windows/install-pytorch.html) manually in the separate Hybrid environment. Allow ROCm in Server, restart the service and select it in Client. Use the standard content and pitch models and the original RVC v2 PTH. ONNX-only voices still need MIGraphX for ROCm decoding. Dedicated sessions only. AMD hardware validation is pending. [Diagnostics](BUILD.md#rocm)

## Structure

- `hybrid_worker.py` and `transport.py` manage Host communication and sessions.
- `engine.py` and `stream.py` handle RVC audio. `runtime.py` selects the execution path and `torch_backend.py` runs PyTorch inference.
- `beatrice.py` and `beatrice_ov.py` run Beatrice ONNX models.

[Build and test](BUILD.md#en) · [Client](https://github.com/yomihime/voice-changer-client) · [License](LICENSE)

[Guide](https://github.com/yomihime/voice-changer/blob/master/docs/README.en.md) · [Follow the audio](https://github.com/yomihime/voice-changer/blob/master/docs/architecture.en.md)

[Weight sources and terms](WEIGHTS.md)

Hybrid code uses the [MIT license](LICENSE). Voice models, pretrained weights and runtimes have separate terms. Beatrice runs through ONNX. The official DLL is not bundled.
