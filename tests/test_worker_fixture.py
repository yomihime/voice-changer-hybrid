"""Minimal engine used only by tests in an isolated copy of the Worker."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Options:
    pitch: int = 0
    speaker: int = 0
    index_rate: float = 0.
    protect: float = .5
    rms_mix: float = 1.
    volume_mode: str = "rms"
    rmvpe_threshold: float = .03
    index_scope: str = "auto"
    extra: int = 144000
    overlap: int = 4080


class Engine:
    def __init__(self, *, model, pretrain, profile, index):
        self.model = model
        self.pretrain = pretrain
        self.profile = profile
        self.index = index
        self.closed = False
        self.resets = 0

    def warmup(self, frames, options):
        if self.model.name == "bad.onnx" or (frames == 5760 and self.model.name == "large.onnx"):
            raise RuntimeError("unsupported test shape")
        self.frames = frames

    def info(self):
        return {"device": "CPU", "stages": {"test": {"runs": self.resets}}, "profile": self.profile}

    def reset(self):
        self.resets += 1

    def reuse_from(self, previous, standby):
        self.standby = standby

    def decoder(self):
        return self.model

    @property
    def can_share(self):
        return not self.closed and self.profile == "cpu"

    def fork(self, model=None, index=None):
        if model is None:
            model, index = self.model, self.index
        child = Engine(model=model, pretrain=self.pretrain, profile=self.profile, index=index)
        child.warmup(self.frames, Options())
        return child

    def process(self, pcm, options):
        if self.closed or len(pcm) != self.frames or pcm[0] == 13:
            raise RuntimeError("conversion failed")
        if pcm[0] == 14:
            return pcm[:1]
        return -pcm

    def close(self):
        self.closed = True
