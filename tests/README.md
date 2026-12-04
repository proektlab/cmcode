# cmcode tests

## Layout

- `unit/` mirrors the package: `unit/util/test_paths.py` tests `cmcode/util/paths.py`, and so on.
  Long modules are split across several files (e.g. `test_image.py` and `test_image_borders.py`).
- `integration/` (to come) is for tests that run several pipeline stages together or need real data.
  Mark these with `@pytest.mark.integration`.
- `conftest.py` has shared fixtures. Importing cmcode applies `cmcode/private/local_environment.py`,
  so tests that depend on the root data dir, root mappings or network hosts should use the fixtures
  there (`root_data_dir`, `no_root_mappings`, `network`, ...) instead of whatever the machine has configured.
