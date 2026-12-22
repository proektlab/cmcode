# cmcode tests

## Layout

- `unit/` mirrors the package: `unit/util/test_paths.py` tests `cmcode/util/paths.py`, and so on.
  Long modules are split across several files (e.g. `test_image.py` and `test_image_borders.py`).
- `integration/` (to come) is for tests that run several pipeline stages together or need real data.
  Mark these with `@pytest.mark.integration`.
- `conftest.py` has shared fixtures. Importing cmcode applies `cmcode/private/local_environment.py`,
  so tests that depend on the root data dir, root mappings or network hosts should use the fixtures
  there (`root_data_dir`, `no_root_mappings`, `network`, ...) instead of whatever the machine has configured.
  Use `fake_cluster` for anything that would touch `cma.cluster`, which starts a real cluster on first access.
- Helpers shared by several test modules:
  - `helpers.py`: plain functions used across areas (F-order flattening, remap grids, raw-data/mmap files).
  - `unit/<area>_helpers.py`: fakes and builders for one area (e.g. `caiman_analysis_helpers.py`).
    Modules that define fixtures are listed in `pytest_plugins` in `conftest.py`, which makes their fixtures
    available everywhere; don't import fixtures into test modules (ruff flags every use as a redefinition).
    Plain helpers and constants are imported as usual.
  - Tests in their own subdirectory (e.g. `unit/remote/`) can share fixtures through a `conftest.py` there instead.
