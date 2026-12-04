"""Tests for cmcode.util.environment.ComputingEnvironment"""
import os
from pathlib import PureWindowsPath

import pytest

from cmcode.remote import host_info
from cmcode.remote.host_info import NetworkInfo
from cmcode.util import paths
from cmcode.util.environment import ComputingEnvironment


@pytest.fixture
def isolated_globals(monkeypatch: pytest.MonkeyPatch):
    """Protect every global that apply() can modify, and record calls to set_root_data_dir"""
    monkeypatch.setattr(host_info, '_network_hosts', NetworkInfo())
    monkeypatch.setattr(paths, '_root_mappings', ())
    monkeypatch.setattr(paths, '_ipyprofile_dir', 'unchanged')
    monkeypatch.setattr(paths, '_root_data_dir', None)
    # register CAIMAN_DATA so monkeypatch restores it even though apply() edits os.environ directly
    monkeypatch.setenv('CAIMAN_DATA', 'placeholder')

    root_dir_calls = []
    monkeypatch.setattr(paths, 'set_root_data_dir', root_dir_calls.append)
    return root_dir_calls


class TestDefaults:
    def test_caiman_data_dir_read_from_environment(self, monkeypatch):
        monkeypatch.setenv('CAIMAN_DATA', '/some/caiman_data')
        assert ComputingEnvironment().caiman_data_dir == '/some/caiman_data'

    def test_caiman_data_dir_none_when_unset(self, monkeypatch):
        monkeypatch.delenv('CAIMAN_DATA', raising=False)
        assert ComputingEnvironment().caiman_data_dir is None

    def test_other_defaults(self):
        env = ComputingEnvironment()
        assert env.root_data_dir is None
        assert env.ipyprofile_dir is None
        assert list(env.root_mappings) == []

    def test_network_hosts_default_not_shared(self):
        assert ComputingEnvironment().network_hosts is not ComputingEnvironment().network_hosts


class TestApply:
    def test_sets_all_globals(self, isolated_globals, tmp_path):
        network = NetworkInfo()
        mappings = [paths.EquivalentPathsByPlatform(windows_paths=['Y:\\'], posix_paths=['/mnt/data'])]
        env = ComputingEnvironment(
            caiman_data_dir=tmp_path / 'caiman_data', network_hosts=network, root_mappings=mappings,
            root_data_dir=tmp_path / 'root', ipyprofile_dir=tmp_path / 'ipy')
        env.apply()

        assert os.environ['CAIMAN_DATA'] == str(tmp_path / 'caiman_data')
        assert host_info.get_network_hosts() is network
        assert paths.get_root_mappings() is mappings
        assert paths.get_ipyprofile_dir() == str(tmp_path / 'ipy')
        assert isolated_globals == [tmp_path / 'root']

    def test_root_data_dir_none_is_not_applied(self, isolated_globals):
        ComputingEnvironment(caiman_data_dir=None).apply()
        assert isolated_globals == []

    def test_none_caiman_data_dir_unsets_variable(self, isolated_globals):
        ComputingEnvironment(caiman_data_dir=None).apply()
        assert 'CAIMAN_DATA' not in os.environ

    def test_none_ipyprofile_dir_becomes_empty_string(self, isolated_globals):
        ComputingEnvironment().apply()
        assert paths.get_ipyprofile_dir() == ''

    def test_mappings_usable_after_apply(self, isolated_globals):
        mapping = paths.EquivalentPathsByPlatform(windows_paths=['Y:\\'], posix_paths=['/mnt/data'])
        ComputingEnvironment(root_mappings=[mapping]).apply()
        (applied,) = paths.get_root_mappings()
        assert isinstance(applied, paths.EquivalentPathsByPlatform)
        assert applied.try_map_path_to_platform('/mnt/data/a/b', 'windows') == PureWindowsPath('Y:/a/b')
