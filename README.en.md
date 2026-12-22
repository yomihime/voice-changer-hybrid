# Voice Changer Hybrid

[日本語](README.md) · [简体中文](README.zh-CN.md) · English

Hybrid turns your speech into the voice you choose in [Voice Changer](https://github.com/yomihime/voice-changer). Found a voice you like? Take a peek at the end of its filename to get started.

**Hybrid 1.19.0-rc.2** requires Client 1.0.0-rc.2 or later. For the new features, update to [Desktop RC 4](https://github.com/yomihime/voice-changer/releases/tag/v1.0.0-rc.4) and select Hybrid, **TensorRT-RTX** and **PyTorch CUDA** in Server’s Components tab. RTX acceleration requires a compatible Ampere or newer RTX GPU. For RTX 20 series and other NVIDIA cards, use a compatible PyTorch CUDA build.

In Client, Auto prioritizes TensorRT-RTX with Ultra Quality A, Quality E, Balanced D, Performance F or Ultra Performance G for standard 48 kHz RVC v2 PTH voices with F0. Use the default embedder with CUDA Graph on and pitch batching off. A supports up to 10 seconds of extra inference history.

The first run converts and compiles a copy, keeping your original PTH. Later runs reuse the local cache. If preparation fails, Hybrid falls back to PyTorch CUDA. You can also select PyTorch CUDA to read the PTH directly.

Hybrid RVC uses GPU memory more efficiently and reduces work on the CPU and Intel integrated graphics. During sustained silence, Hybrid pauses some calculations and keeps the audio history needed when speech resumes.

Try a 200 ms block with your usual games open. If playback stays smooth, try 160 ms and then 120 ms.

## Start with your voice file

| Voice | What to set up in Server |
| --- | --- |
| Standard RVC v2 PTH | On a compatible NVIDIA GPU, **PyTorch CUDA** alone can read the original file. |
| Compatible RVC v2 ONNX | **ONNX Runtime** or **OpenVINO**. ONNX Runtime CPU is the smallest CPU setup. |
| Beatrice V2 rc.0 ZIP | Try **OpenVINO CPU** in Exclusive mode. Leave the ZIP intact. |

1. Open `Start.bat` in the [desktop package](https://github.com/yomihime/voice-changer/releases) to launch both apps.
2. Choose Hybrid and your runtimes in Server’s Components tab, then confirm the download. RVC also needs the ContentVec 500 and RMVPE weights.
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


Hybrid code uses the [MIT license](LICENSE). Voice models, pretrained weights and runtimes have separate terms. Beatrice runs through ONNX. The official DLL is not bundled.
