# Voice Changer Hybrid

[日本語](README.md) · [简体中文](README.zh-CN.md) · English

Hybrid turns your speech into the voice you choose in [Voice Changer](https://github.com/yomihime/voice-changer). Found a voice you like? Take a peek at the end of its filename to get started.

**Hybrid 1.17.0 · Beta 3**　Update Client and Server, then update Hybrid to 1.17.0 in Server.

Hybrid RVC can keep an 85 ms crossfade with 40 or 80 ms blocks. PyTorch CUDA speeds up long contexts and Ultra Performance G. Choose Quality E if high notes sound different. Server can batch pitch estimation across concurrent streams. This uses extra GPU memory and is off by default.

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
