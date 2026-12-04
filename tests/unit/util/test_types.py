"""Tests for cmcode.util.types (custom exceptions and numeric type unions)"""
import numpy as np
import pytest

from cmcode.util import types


class TestExceptions:
    def test_unknown_host_is_key_error_with_message(self):
        err = types.UnknownHostError('somehost')
        assert isinstance(err, KeyError)
        assert 'somehost' in str(err)

    def test_unknown_partition_is_key_error_with_message(self):
        err = types.UnknownPartitionError('somehost', 'gpu')
        assert isinstance(err, KeyError)
        assert 'somehost' in str(err) and 'gpu' in str(err)

    def test_no_multisession_results_default_and_custom_message(self):
        assert str(types.NoMultisessionResults()) == 'No saved multisession results found'
        assert str(types.NoMultisessionResults('custom')) == 'custom'
        assert isinstance(types.NoMultisessionResults(), RuntimeError)

    def test_no_batch_file_error(self):
        err = types.NoBatchFileError()
        assert isinstance(err, RuntimeError)
        assert 'Batch file' in str(err)

    @pytest.mark.parametrize('cls', [types.NoMatchingResultError, types.BadFitError])
    def test_runtime_error_subclasses(self, cls):
        assert issubclass(cls, RuntimeError)


class TestNumericUnions:
    """Integral and Real are used with isinstance() at runtime (e.g. in BorderSpec), so check that works"""
    @pytest.mark.parametrize('val', [1, np.int8(1), np.uint64(1), np.int64(-3)])
    def test_integral(self, val):
        assert isinstance(val, types.Integral)
        assert isinstance(val, types.Real)

    @pytest.mark.parametrize('val', [1.5, np.float32(1.5), np.float64(1.5)])
    def test_real_not_integral(self, val):
        assert isinstance(val, types.Real)
        assert not isinstance(val, types.Integral)

    @pytest.mark.parametrize('val', ['1', None, 1j, np.array([1.0])])
    def test_non_numbers(self, val):
        assert not isinstance(val, types.Real)
