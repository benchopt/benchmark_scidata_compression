from __future__ import annotations

import sdrbench
from benchmark_utils import ChoicesDataset


class SDRBenchDataset(ChoicesDataset):
    """One SDRBench field, fetched from https://huggingface.co/sdrbench
    through the ``sdrbench`` package.

    Files go to the Hugging Face cache, or ``$SDRBENCH_CACHE`` if set; local
    copies under ``$SDRBENCH_DATA`` are used instead of downloading.

    Subclasses set ``name``, ``repo`` and ``variant`` (``sdrbench.dataset``
    arguments) and ``field`` (a field name of that variant, usually a
    parameter).
    """

    requirements = ["pip::sdrbench"]
    repo = None
    variant = None

    def _field(self):
        return sdrbench.dataset(self.repo, self.variant).field(self.field)

    def prepare(self):
        self._field().download()

    def get_data(self):
        # Downloads if `benchopt prepare` was skipped. The submit scripts set
        # HF_HUB_OFFLINE=1 so this fails fast on compute nodes instead of
        # hanging in sdrbench's Globus fallback (10 retries x 120 s).
        return dict(tensor=self._field().load(mmap=False))
