from __future__ import annotations

from abc import abstractmethod
from contextlib import contextmanager
import gc
import math
import os
from pathlib import Path
import shutil
import sys
import threading
import time

from benchopt import BaseSolver
from numpy.typing import NDArray
import psutil
import yaml


SLURM_SOLVERS = (
    Path(__file__).resolve().parent.parent / "config" / "slurm_solvers.yml"
)
CHECKPOINTS = (
    Path(__file__).resolve().parent.parent / "config" / "checkpoints.yml"
)


def work_shape(shape, max_ndim=None, min_ndim=1, squeeze=True):
    """Shape a codec is given for an array of ``shape``.

    Size-1 axes are dropped (``squeeze``), leading axes are folded into one
    so at most ``max_ndim`` remain, and leading 1s pad up to ``min_ndim``.
    The flat C order is unchanged: ``out.reshape(shape)`` undoes it.
    """
    dims = [int(s) for s in shape if s != 1 or not squeeze]
    if max_ndim is not None and len(dims) > max_ndim:
        cut = len(dims) - max_ndim + 1
        dims = [math.prod(dims[:cut])] + dims[cut:]
    return (1,) * (min_ndim - len(dims)) + tuple(dims)


def find_binary(name):
    """CLI codec path: ``$<NAME>_BIN``, then PATH."""
    return os.environ.get(f"{name.upper()}_BIN") or shutil.which(name)


def strip_label(checkpoint):
    """Path part of a checkpoint given as ``/path`` or ``label=/path``.

    The label only names the curve in the plots (see ``solver_label``).
    """
    label, sep, path = checkpoint.partition("=")
    return path if sep and "/" not in label else checkpoint


_PROCESS = psutil.Process()


def _rss():
    """RSS of this process plus its children (CLI codecs: HPEZ, TTHRESH)."""
    total = _PROCESS.memory_info().rss
    for child in _PROCESS.children(recursive=True):
        try:
            total += child.memory_info().rss
        except psutil.Error:  # exited between listing and reading
            pass
    return total


@contextmanager
def _ram_peak():
    """Sample RSS in a background thread; yields a list whose [0] is the peak.

    psutil only exposes current RSS, so a resettable high-water mark means
    polling.
    """
    peak = [_rss()]
    done = threading.Event()

    def sample():
        while not done.wait(0.005):
            peak[0] = max(peak[0], _rss())

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield peak
    finally:
        done.set()
        thread.join()
        peak[0] = max(peak[0], _rss())


def _cuda():
    """``torch.cuda`` if a solver already initialized it, else None.

    torch is only imported by the solvers that need it, so the others never
    pay for it here.
    """
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        return torch.cuda
    return None


def _free_memory():
    # Leftovers from the previous stage would inflate the measured peak.
    gc.collect()
    if _cuda():
        _cuda().empty_cache()


def _measure(fn):
    """Run ``fn()``; return (result, peak RAM bytes, peak VRAM bytes, seconds).

    RAM is the sampled peak of process RSS, so it includes native allocations
    (e.g. inside codec libraries) and the already-resident input tensor —
    i.e. the number that matters for an OOM kill. Wall-clock time brackets a
    ``cuda.synchronize()`` on both ends so GPU work isn't undercounted.
    """
    _free_memory()
    cuda = _cuda()
    if cuda:
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
    with _ram_peak() as ram:
        start = time.perf_counter()
        result = fn()
        cuda = _cuda()
        if cuda:
            cuda.synchronize()
        elapsed = time.perf_counter() - start
    return (
        result,
        ram[0],
        cuda.max_memory_allocated() if cuda else 0,
        elapsed,
    )


class Compressor(BaseSolver):

    sampling_strategy = "run_once"

    @property
    def slurm_params(self):
        """Per-solver overrides of config/slurm.yml, from
        config/slurm_solvers.yml.

        Optional: without the file, every solver uses the slurm.yml defaults.
        """
        if not SLURM_SOLVERS.exists():
            return {}
        overrides = yaml.safe_load(SLURM_SOLVERS.read_text()) or {}
        return overrides.get(self.name, {})

    @abstractmethod
    def compress(self, tensor: NDArray) -> tuple[bytes, dict]:
        """Return ``(stream, meta)``.

        ``stream`` is the compressed payload and the only thing counted
        towards the compressed size. ``meta`` is a small dict of side
        information (original shape/dtype, codec settings) handed back to
        :meth:`decompress` as-is — free, but it must stay small enough to be
        realistic: a few scalars, not data.
        """
        ...

    @staticmethod
    @abstractmethod
    def decompress(stream: bytes, meta: dict) -> NDArray:
        ...

    def __init_subclass__(cls, **kwargs):
        # decompress must rebuild the tensor from (stream, meta) alone.
        super().__init_subclass__(**kwargs)
        decompress = cls.__dict__.get("decompress")
        if decompress is not None and not isinstance(decompress, staticmethod):
            raise TypeError(
                f"{cls.__name__}.decompress must be a @staticmethod so it can "
                f"reconstruct from the compressed bytes alone; it cannot rely "
                f"on instance state (e.g. self.tensor)."
            )

    @property
    def dataset_name(self):
        """Name of the dataset being compressed, e.g. ``"MHD-64"``.

        benchopt hands solvers the data, not the dataset, so this reads it
        off the objective (set before ``skip``/``set_objective`` are called).
        """
        return self._objective._dataset.name

    def set_objective(self, tensor):
        self.tensor = tensor

    def run(self, _):
        packed, self._c_ram, self._c_vram, self._c_time = _measure(
            lambda: self.compress(self.tensor)
        )
        self.compressed_bytes, meta = packed
        self.reconstructed, self._d_ram, self._d_vram, self._d_time = _measure(
            lambda: self.decompress(self.compressed_bytes, meta)
        )

    def get_result(self):
        result = dict(
            reconstructed=self.reconstructed,
            compressed_bytes=self.compressed_bytes,
            compress_ram_peak=self._c_ram,
            compress_vram_peak=self._c_vram,
            decompress_ram_peak=self._d_ram,
            decompress_vram_peak=self._d_vram,
            compress_time=self._c_time,
            decompress_time=self._d_time,
        )
        del self.reconstructed, self.compressed_bytes
        return result


class CheckpointCompressor(Compressor):
    """Compressor with a ``checkpoint`` parameter, resolved per dataset.

    ``checkpoint`` is a comma-separated list of: a shipped model name
    (``shipped``), ``finetuned`` (the entry for the dataset under
    ``<name>: finetuned:`` in ``config/checkpoints.yml``), a ``named:`` label
    of that file, or a path (``label=/path`` names the curve in the plots).
    """

    shipped = ()

    def checkpoint_paths(self, dataset_name):
        """Resolved ``checkpoint``: one shipped name or path per list item."""
        config = yaml.safe_load(CHECKPOINTS.read_text()) or {}
        config = config.get(self.name) or {}
        return [
            self._resolve(c, config, dataset_name)
            for c in self.checkpoint.split(",")
        ]

    def _resolve(self, checkpoint, config, dataset_name):
        if checkpoint in self.shipped:
            return checkpoint
        if checkpoint == "finetuned":
            path = (config.get("finetuned") or {}).get(dataset_name)
            if not path:
                raise ValueError(
                    f"No finetuned {self.name} checkpoint for dataset "
                    f"{dataset_name!r}; add one under `{self.name}: "
                    f"finetuned:` in {CHECKPOINTS}."
                )
        else:
            # Short label from `named:` (keeps '=' and '/' out of benchopt
            # names), or a raw path.
            path = (config.get("named") or {}).get(checkpoint)
            path = path or strip_label(checkpoint)
        path = Path(path).expanduser().resolve()
        if not path.exists():
            # Not a skip: a skipped run would stay skipped in the cache after
            # the checkpoint is copied in.
            raise FileNotFoundError(
                f"{self.name} checkpoint not found: {path}"
            )
        return str(path)

    def _get_state(self):
        # benchopt's cache key is the pickled solver (`__reduce__`), i.e. its
        # parameters plus this state. Labels resolve through
        # config/checkpoints.yml, which benchopt does not see: add the resolved
        # paths, else an edited checkpoint silently hits a stale result. On a
        # failed lookup use the whole config, so the run raises from
        # `compress` rather than from the hashing.
        ctx = getattr(self, "_run_context", None)
        # repr(dataset), i.e. "MHD-64[param=value]"
        name = (getattr(ctx, "dataset_name", None) or "").split("[")[0]
        try:
            return {"checkpoint": self.checkpoint_paths(name)}
        except (ValueError, FileNotFoundError):
            return {"checkpoint": CHECKPOINTS.read_text()}

    def __setstate__(self, state):
        # The state only feeds the cache key; workers recompute the paths.
        pass
