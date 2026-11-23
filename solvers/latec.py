import torch
from benchopt.helpers.requires_gpu import gpu_available
from latec import MODELS, GNNCodec

from benchmark_utils.compressor import CheckpointCompressor


class Solver(CheckpointCompressor):

    name = "LATEC"
    shipped = MODELS

    requirements = [
        'pip::"latec @ git+https://github.com/etyl/LATEC.git'
        '@refactor-cleanup"',
        "pip::torch", "pip::pyyaml",
    ]

    parameters = {
        # default/fast (shipped), finetuned, a named label or a path: see
        # config/checkpoints.yml
        "checkpoint": ["default"],
        "pwe": [1e-1],
        "device": ["cuda"],
    }

    def skip(self, tensor):
        if self.device == "cuda" and not gpu_available(self):
            return True, "Requires a GPU"
        if tensor.size == 0:
            return True, "Cannot compress an empty tensor."
        return False, None

    def compress(self, tensor):
        (checkpoint,) = self.checkpoint_paths(self.dataset_name)
        meta = {"checkpoint": checkpoint, "device": self.device}
        codec = GNNCodec(meta["checkpoint"], device=meta["device"])
        stream = codec.compress(
            torch.from_numpy(tensor), error_bound=float(self.pwe)
        )
        return stream, meta

    @staticmethod
    def decompress(stream, meta):
        codec = GNNCodec(meta["checkpoint"], device=meta["device"])
        return codec.uncompress(stream).detach().cpu().numpy()
