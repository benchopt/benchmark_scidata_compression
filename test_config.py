import sys

import pytest


def check_test_solver_run(solver):
    binary = {"HPEZ": "hpez", "TTHRESH": "tthresh"}.get(solver.name)
    if binary is None:
        return
    from benchmark_utils.compressor import find_binary
    if find_binary(binary) is None:
        pytest.skip(f"{binary} binary not found; run `benchopt install`.")


def check_test_solver_install(solver):
    if solver.name in ("LATEC", "cuSZ", "cuSZ-Hi", "cuSZp"):
        pytest.skip(f"{solver.name} needs torch, too large to install in CI.")
    if sys.platform != "linux" and solver.install_script:
        pytest.skip(f"{solver.name} install script is Linux-only.")


def check_test_dataset_install(dataset):
    # the_well depends on torch, too large to install in CI.
    if "pip::the_well" in (dataset.requirements or []):
        pytest.skip(f"{dataset.name} needs the_well (torch), too large.")


def check_test_dataset_get_data(dataset):
    import importlib.util

    # Runs before the test's own is_installed() skip: without its deps the
    # dataset is a FailedImport placeholder (no `_download`, no sdrbench).
    if not dataset.is_installed():
        pytest.skip(f"{dataset.name} is not installed")

    if "pip::the_well" in (dataset.requirements or []):
        if importlib.util.find_spec("the_well") is None:
            pytest.skip(f"{dataset.name} needs the_well (torch), too large.")
        # get_data no longer downloads: fetch the default file first.
        dataset.get_instance().prepare()
        return

    if dataset.name == "NIH-Chest-X-ray":
        dataset.get_instance().prepare()  # one ~1 MB PNG
        return

    if dataset.name in ("CARE-2D", "Breast-USCT"):
        from huggingface_hub.errors import LocalEntryNotFoundError
        try:
            dataset.get_instance()._download(local_files_only=True)
        except LocalEntryNotFoundError:
            pytest.skip(f"{dataset.name} needs `benchopt prepare` first.")

    if dataset.name == "GyroSwin":
        from huggingface_hub.errors import LocalEntryNotFoundError
        inst = dataset.get_instance()
        try:
            inst._download(inst._timesteps(), local_files_only=True)
        except LocalEntryNotFoundError:
            pytest.skip(f"{dataset.name} needs `benchopt prepare` first.")

    from benchmark_utils.climatebenchpress import ClimateBenchPressDataset
    if (issubclass(dataset, ClimateBenchPressDataset)
            and not dataset.get_instance().path.exists()):
        pytest.skip(f"{dataset.name} needs `benchopt prepare` first.")

    if dataset.name == "Gysela":
        pytest.skip("Gysela reads a local HDF5 file given by `path`.")

    if "pip::sdrbench" in (dataset.requirements or []):
        import sdrbench
        from huggingface_hub import try_to_load_from_cache

        f = dataset.get_instance()._field()
        meta = sdrbench.catalog()["datasets"][f.dataset]
        if not isinstance(try_to_load_from_cache(
            meta["repo"], f.path, revision=meta.get("revision"),
            repo_type="dataset",
        ), str):
            pytest.skip(f"{dataset.name} needs `benchopt prepare` first.")
