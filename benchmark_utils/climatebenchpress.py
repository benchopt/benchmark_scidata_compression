from pathlib import Path
import os

from benchopt.config import get_data_path
import numpy as np

from benchmark_utils import ChoicesDataset, time_index


class ClimateBenchPressDataset(ChoicesDataset):
    """One ClimateBenchPress v1.0 field (Reichelt et al., GMD 2026).

    Read with xarray from the public sources of
    https://github.com/ClimateBenchPress/data-loader, with the same
    selections, and cached as one ``.npy`` per parameter combination under
    ``$CLIMATEBENCHPRESS_DATA``, otherwise ``<data_home>/climatebenchpress``.

    Subclasses set ``name`` and ``parameters`` and implement ``_load()``,
    returning the selected field as a lazy ``xarray.DataArray``. A
    ``timestep`` parameter (None = all, an int, or a ``"start:stop"`` slice)
    selects frames of the leading time axis; the whole field is cached either
    way.
    """

    requirements = [
        "pip::xarray", "pip::zarr", "pip::fsspec", "pip::aiohttp",
        "pip::h5netcdf", "pip::cftime", "pip::tqdm", "pip::pandas",
    ]

    def _load(self):
        raise NotImplementedError

    @property
    def path(self):
        base = (os.environ.get("CLIMATEBENCHPRESS_DATA")
                or get_data_path("climatebenchpress"))
        stem = "_".join(str(getattr(self, k)) for k in self.parameters
                        if k != "timestep")
        stem = stem or "data"
        return Path(base) / self.name / f"{stem}.npy"

    def prepare(self):
        path = self.path
        if path.exists():
            return
        try:
            tensor = np.squeeze(self._load().values)
        finally:
            bar = self.__dict__.pop("_bar", None)
            if bar is not None:
                bar.close()

        nan = np.isnan(tensor)
        if nan.any():
            tensor[nan] = np.nanmean(tensor)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        with open(tmp, "wb") as f:
            np.save(f, tensor)
        tmp.replace(path)

    def _open_remote(self, url):
        """Open a remote NetCDF-4/HDF5 file lazily, through HTTP range reads,
        with a progress bar of the bytes read."""
        import fsspec
        from tqdm import tqdm
        import xarray as xr

        f = fsspec.open(url, block_size=1 << 24, **STORAGE_OPTIONS).open()
        # Counts the bytes h5py reads. No total, since a crop only reads
        # part of the file.
        self._bar = tqdm(desc=self.name, unit="B", unit_scale=True)
        readinto = f.readinto  # h5py reads through readinto, not read

        def counted(b):
            n = readinto(b)
            self._bar.update(n)
            return n

        f.readinto = counted
        return xr.open_dataset(f, engine="h5netcdf")

    def get_data(self):
        if not self.path.exists():
            raise RuntimeError(
                f"{self.name} is not downloaded. Run "
                f"`benchopt prepare . -d \"{self.name}\"` first."
            )
        tensor = np.load(self.path, mmap_mode="r")
        timestep = time_index(getattr(self, "timestep", None))
        if timestep is not None:
            tensor = tensor[timestep]
        return dict(tensor=np.array(tensor))


# aiohttp (behind fsspec) ignores $HTTPS_PROXY unless asked, and fsspec then
# reports any connection failure as FileNotFoundError.
STORAGE_OPTIONS = {"client_kwargs": {"trust_env": True}}
