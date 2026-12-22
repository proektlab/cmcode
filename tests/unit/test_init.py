"""
Tests for the package-level helpers in cmcode/__init__.py: setup_logging and in_jupyter.

setup_logging changes global logging state (root handlers and levels, the 'caiman' and 'asyncssh' loggers),
so every test here restores that state afterwards.
"""
import builtins
import logging

import pytest

import cmcode


@pytest.fixture(autouse=True)
def restore_logging():
    root = logging.getLogger()
    named = [logging.getLogger(name) for name in ('caiman', 'asyncssh')]
    root_handlers, root_level = root.handlers[:], root.level
    named_state = [(lg.level, lg.filters[:]) for lg in named]
    yield
    for handler in root.handlers:
        if handler not in root_handlers:
            handler.close()
    root.handlers[:] = root_handlers
    root.setLevel(root_level)
    for lg, (level, filters) in zip(named, named_state):
        lg.setLevel(level)
        lg.filters[:] = filters


def make_record(func_name: str, msg: str) -> logging.LogRecord:
    return logging.makeLogRecord({'name': 'caiman', 'levelno': logging.DEBUG, 'levelname': 'DEBUG',
                                  'funcName': func_name, 'msg': msg})


class TestSetupLogging:
    @pytest.mark.parametrize(('level', 'expected'), [
        ('DEBUG', logging.DEBUG), (logging.INFO, logging.INFO), ('ERROR', logging.ERROR)])
    def test_levels(self, level, expected):
        cmcode.setup_logging(level)
        assert logging.getLogger().level == expected
        assert logging.getLogger('caiman').level == expected
        # asyncssh is never more verbose than WARNING
        assert logging.getLogger('asyncssh').level == max(expected, logging.WARNING)

    def test_force_replaces_root_handlers(self):
        old_handler = logging.NullHandler()
        logging.getLogger().addHandler(old_handler)
        cmcode.setup_logging('INFO')
        handlers = logging.getLogger().handlers
        assert old_handler not in handlers
        [handler] = handlers
        assert isinstance(handler, logging.StreamHandler)
        assert handler.formatter is not None and '{message}' in str(handler.formatter._fmt)

    def test_without_force_keeps_existing_handlers(self):
        old_handler = logging.NullHandler()
        logging.getLogger().addHandler(old_handler)
        cmcode.setup_logging('DEBUG', force=False)
        assert old_handler in logging.getLogger().handlers
        assert logging.getLogger('caiman').level == logging.DEBUG

    def test_filters_noisy_motion_correction_messages(self):
        cmcode.setup_logging('DEBUG')
        caiman_logger = logging.getLogger('caiman')
        assert not caiman_logger.filter(make_record('tile_and_correct', 'Extracting patches'))
        assert not caiman_logger.filter(make_record('tile_and_correct', 'extracting shifts for each patch'))
        assert caiman_logger.filter(make_record('tile_and_correct', 'something else'))
        assert caiman_logger.filter(make_record('other_function', 'Extracting patches'))

    def test_repeated_calls_do_not_accumulate_filters(self):
        cmcode.setup_logging('INFO')
        n_filters = len(logging.getLogger('caiman').filters)
        cmcode.setup_logging('DEBUG')
        cmcode.setup_logging('INFO')
        assert len(logging.getLogger('caiman').filters) == n_filters


class FakeIPython:
    def __init__(self, has_kernel: bool):
        self.has_kernel = has_kernel

    def has_trait(self, name: str) -> bool:
        return name == 'kernel' and self.has_kernel


class TestInJupyter:
    def test_false_outside_ipython(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delattr(builtins, 'get_ipython', raising=False)
        assert cmcode.in_jupyter() is False

    @pytest.mark.parametrize('has_kernel', [True, False], ids=['notebook', 'terminal_ipython'])
    def test_true_only_with_kernel(self, monkeypatch: pytest.MonkeyPatch, has_kernel: bool):
        monkeypatch.setattr(builtins, 'get_ipython', lambda: FakeIPython(has_kernel), raising=False)
        assert cmcode.in_jupyter() is has_kernel
