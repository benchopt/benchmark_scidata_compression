import h5py
import numpy as np
from benchopt import BaseDataset


class Dataset(BaseDataset):

    name = "Gysela"

    requirements = ["pip::h5py"]

    parameters = {
        "path": [""],
    }

    def prepare(self):
        pass  # local file, nothing to download

    def get_data(self):
        with h5py.File(self.path, "r") as f:
            arr = np.asarray(f["f"], dtype=np.float32)
        return {"tensor": arr}
