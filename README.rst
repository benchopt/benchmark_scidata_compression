Lossy Compression of Scientific Data
================================================
|Build Status| |Python 3.11+|

A `benchopt <https://github.com/benchopt/benchopt>`_ benchmark for **lossy
compressors on scientific data**, from 1-D particle data to 6-D kinetic
simulations. Each (dataset, compressor, parameters) run compresses one field,
decompresses it, and records the rate, the distortion and the cost.

Datasets
--------

Everything except Gysela is downloaded by ``benchopt prepare`` (see Run);
``benchopt run`` errors on data that was not prepared.
Sources and references to cite are listed in `CITATIONS.rst <CITATIONS.rst>`_.

.. list-table::
   :header-rows: 1

   * - Name
     - Source
     - Dimensions
   * - EXAALT, NWChem
     - SDRBench
     - 1-D
   * - CESM-ATM-2D
     - SDRBench
     - 2-D
   * - Basilisk-Turbulence
     - SDRBench
     - 3-D (time × 2-D), or 2-D with a ``timestep``
   * - Hurricane ISABEL, Miranda, S3D, NYX, CESM-ATM, SCALE-LETKF, EXAFEL
     - SDRBench
     - 3-D
   * - QMCPACK
     - SDRBench
     - 4-D
   * - Gray-Scott, Euler-Multi-Quadrants, Turbulent-Radiative-Layer-2D,
       Active-Matter, Shear-Flow, Rayleigh-Benard
     - The Well
     - 3-D (time × 2-D), or 2-D with a ``timestep``
   * - RT-Instability, Gravity-Cooling, MHD-64, Supernova-Explosion,
       Convective-Envelope
     - The Well
     - 4-D (time × 3-D), or 3-D with a ``timestep``
   * - GyroSwin
     - Hugging Face (``gerkone/cbc-gyroswin-256traj``)
     - 6-D (time × 5-D), or 5-D with a ``timestep``, bf16
   * - CARE-2D
     - Hugging Face (``scidata-benchmark/Care2D``)
     - 2-D
   * - Breast-USCT
     - Hugging Face (``scidata-benchmark/BreastUSCT``, test split)
     - 2-D
   * - ERA5, CMIP6 (``tos``)
     - ClimateBenchPress
     - 3-D
   * - CAMS-NO2, CMIP6 (``ta``)
     - ClimateBenchPress
     - 4-D
   * - ESA-Biomass-CCI
     - ClimateBenchPress
     - 2-D
   * - Gysela
     - local HDF5 file
     - 5-D
   * - Synthetic
     - generated (smoothed, warped noise)
     - any

The Well datasets use the first trajectory of the test split. The valid values
of each simulation parameter are listed at the top of its ``datasets/*.py``
file.

Datasets with a time axis take a ``timestep`` parameter that selects frames
on it:

- an int: that one frame.
- a ``"start:stop[:step]"`` string: those frames, as Python slicing does
  (``"0:128"``, ``"10:90:2"``, ``"64:"``), kept as a leading time axis.
- ``None``: all frames. Basilisk-Turbulence and GyroSwin default to one frame
  instead, since their full trajectories are 16 GB and 12 GB, and GyroSwin
  does not accept ``None``.


Data locations:

- SDRBench fields are downloaded one file at a time from
  https://huggingface.co/sdrbench (via the ``sdrbench`` package) to the
  Hugging Face cache (``HF_HOME``), or ``$SDRBENCH_CACHE`` if set. Existing
  local copies are picked up from ``$SDRBENCH_DATA``. Brown is not on the Hub
  and is left out.
- The Well files go to ``$THE_WELL_DATA_DIR`` if set, otherwise
  ``<data_home>/the_well``.
- GyroSwin uses the Hugging Face cache (``HF_HOME``).
- ClimateBenchPress fields (`Reichelt et al., GMD 2026
  <https://gmd.copernicus.org/articles/19/5933/2026/>`_) are read from the
  public sources of its `data-loader
  <https://github.com/ClimateBenchPress/data-loader>`_, with the same
  selections, and cached as ``.npy`` under ``$CLIMATEBENCHPRESS_DATA`` if set,
  otherwise ``<data_home>/climatebenchpress``. NaNs (land in CMIP6 ``tos``) are
  set to the mean of the valid values. ESA-Biomass-CCI reads ~2 GB of its
  19 GB source file. IFS-uncompressed, IFS-humidity and NextGEMS are left
  out: they need GRIB regridding (``gribscan``, ``earthkit``) and a pinned
  ``intake``.

Compressors
-----------

.. list-table::
   :header-rows: 1

   * - Solver
     - Codec
     - Dimensions
     - Hardware
   * - ZFP
     - `ZFP <https://github.com/LLNL/zfp>`_ via ``zfpy``
     - 1-4
     - CPU
   * - SPERR
     - `SPERR <https://github.com/NCAR/SPERR>`_ via ``imagecodecs``
     - 2-3
     - CPU
   * - SZ3
     - `SZ3 <https://github.com/szcompressor/SZ3>`_ via ``pysz``
     - 1-4
     - CPU
   * - HPEZ
     - `HPEZ / QoZ 2.0 <https://github.com/JLiu-1/HPEZ-QoZ2.0>`_ CLI
     - 1-4
     - CPU
   * - TTHRESH
     - `tthresh <https://github.com/rballester/tthresh>`_ CLI
     - 3+
     - CPU
   * - LATEC
     - `LATEC <https://github.com/etyl/LATEC>`_ (learned)
     - any
     - GPU
   * - JPEG-XL
     - `JPEG XL <https://github.com/libjxl/libjxl>`_ via
       ``imagecodecs``
     - 2
     - CPU
   * - cuSZ
     - `cuSZ <https://github.com/szcompressor/cuSZ>`_ via its ``psz``
       binding
     - 1-3
     - GPU
   * - cuSZ-Hi
     - cuSZ's ``hicr`` preset
     - 1-3
     - GPU
   * - cuSZp
     - `cuSZp <https://github.com/szcompressor/cuSZp>`_ shared library via
       ``ctypes``
     - 1-3
     - GPU

Dimensions are the ones the codec handles natively. A field with more gets its
leading axes merged, keeping the trailing ones intact. A field with fewer is
padded. A solver that cannot run (missing binary, checkpoint or GPU) is skipped
with a message, and the rest of rhe run continues.

A ``checkpoint`` can be written as ``label=/path/to/model.pt``. The
label becomes part of the curve name in the plots, so several checkpoints of
the same model can be compared. LATEC also resolves its
``checkpoint`` through its section of ``config/checkpoints.yml``: it can be a
shipped model (``default`` or ``fast``), ``finetuned`` for the
``finetuned:`` entry matching the dataset name (it errors out when there is
none), or a ``named:`` label.

Install
-------

.. code-block:: bash

   pip install -U benchopt
   git clone https://github.com/etyl/benchmark-scientific-data-compression
   cd benchmark-scientific-data-compression
   benchopt install . --config config/config_latec.yml

HPEZ, TTHRESH, cuSZ and cuSZp are not on PyPI, so they are installed by
``install_scripts/*.sh``, which ``benchopt install`` runs when the solver is
not available. HPEZ and TTHRESH are built into the conda env's ``bin/``,
cuSZp into its ``lib/``, and cuSZ's ``psz`` binding is pip-installed (its
source tree is kept in ``share/cusz-src``). The CUDA builds take ``nvcc``
from conda-forge at torch's CUDA version; set ``CUDAARCHS`` to target GPUs
other than V100/A100/H100 (``70;80;90``). These scripts are Linux only; on Windows, use WSL.

- The binaries are looked up in ``$HPEZ_BIN`` / ``$TTHRESH_BIN``, then on
  ``PATH``.
- LATEC reads its checkpoints from ``config/checkpoints.yml``.

HPEZ and TTHRESH exchange the field with their CLI through temporary files.
On a cluster, point ``TMPDIR`` at a scratch area with room for a raw copy of
the largest field.

Run
---

A sweep is described by a YAML config listing the datasets, the solvers and
their parameter grids. Ready-made configs live in ``config/``:

- ``config/config_latec.yml``: 3-D, 4-D and 5-D fields, as used in LATEC.
- ``config/config_2d.yml``: 2-D fields (CESM-ATM-2D, CARE-2D, Breast-USCT, and
  single frames of Basilisk-Turbulence and the 2-D Well simulations).

**1. Download the data.** ``benchopt prepare`` fetches every dataset of a
config (or a single one with ``-d``). Each archive/file is downloaded once.

.. code-block:: bash

   benchopt prepare . --config config/config_latec.yml
   benchopt prepare . -d "Hurricane ISABEL"

**2. Set local paths.** The checkpoints (``config/checkpoints.yml``)
and the Gysela file (``path`` in ``config/config_latec.yml``) point to cluster
locations: edit them to match your setup.

**3. Run.** See ``benchopt run -h`` for more options.

.. code-block:: bash

   benchopt run . --config config/config_latec.yml

**On a SLURM cluster**, each run can be submitted as its own job (requires
``pip install submitit``):

1. Copy ``config/slurm.yml.example`` to ``config/slurm.yml`` (default job
   resources).
2. Optionally, copy ``config/slurm_solvers.yml.example`` to
   ``config/slurm_solvers.yml`` (per-solver overrides, e.g. a GPU for the
   neural codecs).
3. Fill in your partition/account, then run:

.. code-block:: bash

   benchopt run . --config config/config_latec.yml --parallel-config config/slurm.yml


Plots
-----

The results page is configured in ``config.yml``:

- **Global Savings**: the same gain averaged over all datasets, with a
  quantile or std band, for each error bound.
- **Rate Distortion**: PSNR or relative max error against bpp, or the rate
  gain against SZ3 at equal distortion.
- **Saving Rate-Distortion** (table): mean bpp gain against a reference solver
  at equal PSNR, per dataset.
- **Saving Rate-Error** (table): mean bpp gain against the reference at the same
  error bound. Solvers without ``pwe`` are interpolated along their curve
  (marked ``*``).
- **Metrics**: median time and memory per solver.
- **Dataset Info** (table): one row per dataset, with the parameter
  combinations that were run, the shape, the stored ``dtype`` and the resulting
  size on disk.
- **Data Slice**: middle 2-D slice of each dataset.

``focus: <solver>`` in ``config/plot_config.yml`` draws that solver (and its
variants) on top of the curves and bolds it in the tables.

Adding a compressor
-------------------

Add a file to ``solvers/`` that subclasses ``benchmark_utils.compressor.Compressor``. The
base class handles timing, memory measurement and the benchopt plumbing:

.. code-block:: python

   from benchmark_utils.compressor import Compressor

   class Solver(Compressor):
       name = "MyCodec"
       parameters = {"pwe": [1e-3]}

       def compress(self, tensor):
           stream = ...  # bytes
           return stream, {"shape": tuple(tensor.shape), "dtype": tensor.dtype}

       @staticmethod
       def decompress(stream, meta):
           return ...  # torch tensor with meta["shape"]

``decompress`` must be a ``staticmethod``: it rebuilds the field from the
stream and ``meta`` alone. Keep ``meta`` small (a few scalars, never data),
since it is not counted in the rate. Implement
``skip(self, tensor) -> (bool, reason)`` to opt out of unsupported inputs.


.. |Build Status| image:: https://github.com/etyl/benchmark-scientific-data-compression/workflows/Tests/badge.svg
   :target: https://github.com/etyl/benchmark-scientific-data-compression/actions
.. |Python 3.11+| image:: https://img.shields.io/badge/python-3.11%2B-blue
   :target: https://www.python.org/downloads/
