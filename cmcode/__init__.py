"""General setup for Ethan's Proekt Lab code"""
# for some reason, we need to import QtWidgets before cellpose
# and maybe other Qt imports to avoid lots of scary warnings
try:
    from qtpy import Qt, QtWidgets  # noqa: F401  # ty: ignore[missing-module-member]
except Exception:  # ruff: ignore[blind-except, try-except-pass]
    pass

import logging
import os
from typing import Union

import nest_asyncio

from cmcode.util.environment import ComputingEnvironment
from cmcode.util.paths import set_root_data_dir

try:
    from cmcode.private.local_environment import computing_environment
except ImportError:
    # try to set root data dir using environment variable (must exist)
    if (root_dir := os.environ.get('CMCODE_ROOT_DATA_DIR')) is not None:
        set_root_data_dir(root_dir)
else:
    assert isinstance(computing_environment, ComputingEnvironment), \
        'computing_environment should be an instance of ComputingEnvironment'
    computing_environment.apply()

def setup_logging(log_level: Union[int, str], force: bool = True):
    """
    Enable basic logging to console
    If force is true (default), overrides any previous call to basicConfig
    log_level can be DEBUG, INFO, WARNING, ERROR, or CRITICAL
    """
    if isinstance(log_level, str):
        log_level = getattr(logging, log_level)

    logging.basicConfig(
        format="{asctime} - {levelname} - [{filename} {funcName}() {lineno}] - pid {process} - {message}",
        filename=None, force=force,
        level=log_level, style="{")
    
    # add specific filter for noisy motion correction log messages
    def filter_mc_logs(record: logging.LogRecord):
        return not (record.funcName == 'tile_and_correct' and record.getMessage() in ['Extracting patches', 'extracting shifts for each patch'])

    caiman_logger = logging.getLogger('caiman')
    caiman_logger.setLevel(log_level)
    caiman_logger.addFilter(filter_mc_logs)
    
    # override asyncssh logging level - maybe todo do this more idiomatically
    ssh_logger = logging.getLogger('asyncssh')
    ssh_logger.setLevel(max(log_level, logging.WARNING))

setup_logging('INFO')

def in_jupyter():
    """
    Determine whether the user is executing in a Jupyter Notebook / Lab.
    Copied from wgpu (don't want to import because it will try to use Qt)
    """
    try:
        ip = get_ipython()  # type: ignore
        return ip.has_trait("kernel")
    except NameError:
        return False

if in_jupyter():
    # allow asyncio.run() to work in notebooks
    nest_asyncio.apply()
