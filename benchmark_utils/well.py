from fnmatch import fnmatch
from pathlib import Path
import os
import subprocess

from benchopt.config import get_data_path
import io

import h5py
import numpy as np
import requests
import yaml

from benchmark_utils import ChoicesDataset, time_index


SPLIT = "test"
TRAJECTORY_INDEX = 0


def _default_base_path():
    for env_var in ("THE_WELL_DATA_DIR", "WELL_DATA_DIR"):
        if os.environ.get(env_var):
            return Path(os.environ[env_var]).expanduser()
    return Path(get_data_path("the_well"))


def _curl_download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["curl", "--create-dirs", "--continue-at", "-", "-o", str(path), url],
        check=True,
    )


class _HTTPFile(io.RawIOBase):
    """Read-only, seekable view of a remote file through HTTP range requests.

    Lets h5py read one frame of a multi-GB Well file without downloading it.
    """

    # The block cache is unbounded: fine for the one frame read through it.
    def __init__(self, url, block_size=1 << 20):
        self.url, self.block_size = url, block_size
        self.pos, self.blocks = 0, {}
        self.session = requests.Session()
        r = self.session.head(url, timeout=30, allow_redirects=True)
        r.raise_for_status()
        self.size = int(r.headers["content-length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = (offset, self.pos + offset, self.size + offset)[whence]
        return self.pos

    def _block(self, i):
        if i not in self.blocks:
            start = i * self.block_size
            r = self.session.get(self.url, timeout=30, headers={
                "Range": f"bytes={start}-{start + self.block_size - 1}"})
            r.raise_for_status()
            self.blocks[i] = r.content
        return self.blocks[i]

    def readinto(self, b):
        n = max(0, min(len(b), self.size - self.pos))
        out = bytearray()
        while len(out) < n:
            i, offset = divmod(self.pos + len(out), self.block_size)
            out += self._block(i)[offset:offset + n - len(out)]
        b[:n] = out
        self.pos += n
        return n


def _first_match(directory, glob, pattern):
    return next((p for p in sorted(directory.glob(glob))
                 if fnmatch(p.stem, pattern)), None)


def _valid_hdf5_file(split_dir, pattern):
    """First readable, non-empty HDF5 file whose stem matches ``pattern``."""
    for file_path in sorted(split_dir.glob("*.h*5")):
        if (not fnmatch(file_path.stem, pattern)
                or file_path.stat().st_size == 0):
            continue
        try:
            with h5py.File(file_path, "r"):
                pass
        except OSError:
            continue
        return file_path


class WellDataset(ChoicesDataset):
    """Base class for one field of one Well simulation, as (T, *space).

    Subclasses set ``name``, ``well_name``, list their fields in
    ``choices["field"]`` and declare their file-selection parameters, then
    implement :meth:`file_token`. A vector field ``v`` is exposed as one
    ``v_<component>`` field per component, listed in storage order.
    """

    requirements = ["pip::h5py", "pip::pyyaml", "pip::the_well"]
    well_name = None  # dataset key in The Well registry
    # Configs with an int timestep fetch that frame per field; full files are
    # downloaded once and prepare() returns early for the other fields.
    prepare_cache_ignore = ("base_seed",)

    @property
    def parameter_template(self):
        # benchopt names are `k=str(v)` and its plot parser chokes on the
        # ":" of a "0:32" timestep, so quote those values (as format template).
        return ",".join(
            f"{k}={v!r}" if ":" in str(v) else f"{k}={v}"
            for k, v in sorted(self._parameters.items())
        ).replace("{", "{{").replace("}", "}}")

    def file_token(self):
        """Glob pattern matching this configuration's file stem."""
        raise NotImplementedError

    def available_files(self, urls):
        """Human-readable hint listed when ``file_token`` matches nothing."""
        return sorted(Path(url).stem for url in urls)

    @property
    def split_dir(self):
        return (_default_base_path() / "datasets" / self.well_name
                / "data" / SPLIT)

    def _time_index(self):
        return time_index(getattr(self, "timestep", None))

    @property
    def frame_dir(self):
        """Where single frames (int ``timestep``) are cached as .npy."""
        return (self.split_dir.parent.parent / "frames"
                / f"{self.field}_t{self.timestep}")

    def prepare(self):
        """Fetch the data matching ``file_token``.

        With an int ``timestep``, only that frame of ``field`` is read
        remotely (a few MB); otherwise, slices included, the whole HDF5 file
        is downloaded (and stats): a remote slice of a 4-D field would pull
        GBs through 1 MB range requests.
        """
        from the_well.utils.download import WELL_REGISTRY

        split_dir = self.split_dir
        token = self.file_token()
        timestep = self._time_index()
        if _valid_hdf5_file(split_dir, token) or (
                isinstance(timestep, int)
                and _first_match(self.frame_dir, "*.npy", token)):
            return

        with open(WELL_REGISTRY) as f:
            registry = yaml.safe_load(f)

        split_urls = registry[self.well_name][SPLIT]
        urls = [url for url in split_urls if fnmatch(Path(url).stem, token)]
        if not urls:
            raise ValueError(
                f"No {self.well_name} file matches {token!r}; available files "
                f"are {tuple(self.available_files(split_urls))}."
            )

        if isinstance(timestep, int):
            frame_path = self.frame_dir / f"{Path(urls[0]).stem}.npy"
            frame_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = frame_path.with_suffix(".part")
            try:
                frame = self._read_field(_HTTPFile(urls[0]), timestep)
                with open(tmp, "wb") as f:
                    np.save(f, frame)
            except Exception as exc:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Failed to read frame {timestep} of {urls[0]}: {exc}"
                ) from exc
            tmp.replace(frame_path)
            return

        dataset_dir = split_dir.parent.parent
        try:
            _curl_download(registry[self.well_name]["stats"],
                           dataset_dir / "stats.yaml")
            _curl_download(urls[0], split_dir / Path(urls[0]).name)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to download The Well {self.well_name} dataset. "
                "Install the pip package 'the_well', make sure 'curl' can "
                "reach The Well registry URLs, or pre-place the files under "
                f"{dataset_dir}."
            ) from exc

        if not _valid_hdf5_file(split_dir, token):
            raise RuntimeError(
                "The Well downloader finished without producing an HDF5 file "
                f"for {self.well_name}/{SPLIT} under {split_dir}. Check "
                "curl/network access, or pre-place the dataset files there."
            )

    def get_data(self):
        token = self.file_token()
        timestep = self._time_index()
        if isinstance(timestep, int):
            frame_path = _first_match(self.frame_dir, "*.npy", token)
            if frame_path is not None:
                return dict(tensor=np.load(frame_path).astype(np.float32))
        path = _valid_hdf5_file(self.split_dir, token)
        if path is None:
            raise RuntimeError(
                f"{self} is not downloaded under {self.split_dir}. Run "
                f"`benchopt prepare . -d \"{self}\"` first."
            )
        tensor = self._read_field(path, timestep)
        return dict(tensor=tensor.astype(np.float32))

    def _field_group(self, file, base_field):
        for group_name in ("t0_fields", "t1_fields", "t2_fields"):
            group = file[group_name]
            if base_field in map(_as_str, group.attrs["field_names"]):
                return group[base_field]
        return None

    def _read_field(self, file_path, timestep=None):
        """Read ``field`` as (T, *space), or the ``timestep`` frames.

        An int ``timestep`` gives one (*space) frame, a slice those frames.
        """
        field = self.field
        with h5py.File(file_path, "r") as file:
            # A stored field, or the component of a stored vector field.
            base_field, component = field, None
            dataset = self._field_group(file, field)
            if dataset is None:
                base_field, _, component = field.rpartition("_")
                dataset = self._field_group(file, base_field)
            if dataset is None:
                raise ValueError(
                    f"Field {field!r} not found in {file.filename}. "
                    f"Available benchmark fields are {self.choices['field']}."
                )

            if not dataset.attrs["time_varying"]:
                raise ValueError(f"Field {field!r} is not time varying.")

            index = ()
            if dataset.attrs["sample_varying"]:
                n_trajectories = int(file.attrs["n_trajectories"])
                if not 0 <= TRAJECTORY_INDEX < n_trajectories:
                    raise IndexError(
                        f"trajectory_index={TRAJECTORY_INDEX} is out of range "
                        f"for {n_trajectories} trajectories in {file_path}."
                    )
                index += (TRAJECTORY_INDEX,)
            index += (slice(None) if timestep is None else timestep,)

            tensor = np.asarray(dataset[index])

            if component is not None:
                if tensor.ndim < 3:
                    raise ValueError(
                        f"Vector component {field!r} expected a vector field, "
                        f"got shape {tuple(tensor.shape)}."
                    )
                spatial_dims = tuple(
                    map(_as_str, file["dimensions"].attrs["spatial_dims"])
                )
                # Fall back to the order of the components in
                # choices["field"] for datasets whose vector axis isn't named
                # after the spatial dims (e.g. r/theta/phi).
                components = [
                    f.removeprefix(f"{base_field}_")
                    for f in self.choices["field"]
                    if f.startswith(f"{base_field}_")
                ]
                axis = (
                    spatial_dims.index(component)
                    if component in spatial_dims
                    else components.index(component)
                )
                tensor = tensor[..., axis]

            expected_dim = (not isinstance(timestep, int)) + sum(
                bool(dim) for dim in dataset.attrs["dim_varying"]
            )
            if tensor.ndim != expected_dim:
                raise RuntimeError(
                    f"Expected {field!r} to produce a time axis followed by "
                    f"{expected_dim - 1} varying spatial axes, "
                    f"got shape {tuple(tensor.shape)}."
                )
            return tensor


def _as_str(value):
    return value.decode() if isinstance(value, bytes) else str(value)
