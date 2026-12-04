"""Tests for cmcode.util.paths"""
from datetime import datetime
import logging
import os
from pathlib import Path, PurePosixPath, PureWindowsPath, PurePath
import sys
from typing import assert_type

import numpy as np
import pytest

from cmcode.util import paths
from cmcode.util.paths import EquivalentPathsByPlatform

IS_WINDOWS = sys.platform == 'win32'


# ------ global getters/setters ------ #

class TestRootDataDir:
    def test_get_unset_raises(self, no_root_data_dir):
        with pytest.raises(RuntimeError):
            paths.get_root_data_dir()

    def test_set_relative_raises(self, no_root_data_dir):
        with pytest.raises(ValueError):
            paths.set_root_data_dir('processed/subdir')

    def test_set_updates_mesmerize_once(self, monkeypatch, no_root_data_dir, tmp_path):
        calls = []
        monkeypatch.setattr(paths.mc, 'set_parent_raw_data_path', calls.append)

        paths.set_root_data_dir(str(tmp_path))
        assert paths.get_root_data_dir() == tmp_path
        assert calls == [tmp_path / 'processed']

        # setting to the same path again is a no-op
        paths.set_root_data_dir(tmp_path)
        assert calls == [tmp_path / 'processed']


class TestCaimanDataDir:
    def test_set(self, monkeypatch, tmp_path):
        monkeypatch.delenv('CAIMAN_DATA', raising=False)
        paths.set_caiman_data_dir(tmp_path)
        assert os.environ['CAIMAN_DATA'] == str(tmp_path)

    def test_none_unsets(self, monkeypatch):
        monkeypatch.setenv('CAIMAN_DATA', '/old/value')
        paths.set_caiman_data_dir(None)
        assert 'CAIMAN_DATA' not in os.environ

    def test_none_when_already_unset(self, monkeypatch):
        monkeypatch.delenv('CAIMAN_DATA', raising=False)
        paths.set_caiman_data_dir(None)  # should not raise
        assert 'CAIMAN_DATA' not in os.environ


def test_ipyprofile_dir(monkeypatch):
    monkeypatch.setattr(paths, '_ipyprofile_dir', '')
    paths.set_ipyprofile_dir(Path('some') / 'dir')
    assert paths.get_ipyprofile_dir() == str(Path('some') / 'dir')
    paths.set_ipyprofile_dir(None)
    assert paths.get_ipyprofile_dir() == ''


def test_root_mappings(monkeypatch):
    monkeypatch.setattr(paths, '_root_mappings', ())
    mappings = [EquivalentPathsByPlatform(posix_paths=['/a'])]
    paths.set_root_mappings(mappings)
    assert paths.get_root_mappings() is mappings


# ------ EquivalentPaths ------ #

@pytest.fixture
def mapping() -> EquivalentPathsByPlatform:
    """Same layout as a typical local_environment: several Windows aliases and one POSIX mount"""
    return EquivalentPathsByPlatform(
        windows_paths=['Y:\\', '\\\\server.lab\\LabData2\\', '\\\\server\\LabData2\\'],
        posix_paths=['/mnt/bigdata'])


class TestEquivalentPaths:
    @pytest.mark.parametrize('kwargs', [{'windows_paths': ['relative\\dir']}, {'posix_paths': ['relative/dir']}])
    def test_rejects_relative(self, kwargs):
        with pytest.raises(ValueError):
            EquivalentPathsByPlatform(**kwargs)

    def test_rejects_posix_style_path_as_windows(self):
        # '/mnt/x' has no drive, so it is not absolute as a Windows path
        with pytest.raises(ValueError):
            EquivalentPathsByPlatform(windows_paths=['/mnt/x'])

    def test_paths_order_and_repr(self, mapping):
        assert mapping.paths == [PureWindowsPath('Y:/'), PureWindowsPath('//server.lab/LabData2/'),
                                 PureWindowsPath('//server/LabData2/'), PurePosixPath('/mnt/bigdata')]
        assert repr(mapping).startswith('EquivalentPathsByPlatform(')

    @pytest.mark.parametrize('path, expected_root, expected_rel', [
        ('Y:\\processed\\x.tif', PureWindowsPath('Y:/'), PurePosixPath('processed/x.tif')),
        ('Y:/processed/x.tif', PureWindowsPath('Y:/'), PurePosixPath('processed/x.tif')),
        ('\\\\server\\LabData2\\a\\b', PureWindowsPath('//server/LabData2/'), PurePosixPath('a/b')),
        ('/mnt/bigdata/a/b', PurePosixPath('/mnt/bigdata'), PurePosixPath('a/b')),
        (PurePosixPath('/mnt/bigdata/a'), PurePosixPath('/mnt/bigdata'), PurePosixPath('a')),
        (PureWindowsPath('Y:/a'), PureWindowsPath('Y:/'), PurePosixPath('a')),
        ('/mnt/bigdata', PurePosixPath('/mnt/bigdata'), PurePosixPath('.')),
    ])
    def test_try_split_matches(self, mapping, path, expected_root, expected_rel):
        assert mapping.try_split(path) == (expected_root, expected_rel)

    def test_try_split_windows_is_case_insensitive(self, mapping):
        res = mapping.try_split('y:\\Processed\\X.tif')
        assert res is not None
        assert res[0] == PureWindowsPath('Y:/')
        assert str(res[1]).lower() == 'processed/x.tif'

    @pytest.mark.parametrize('path', [
        'Z:\\processed',                       # different drive
        '/mnt/bigdata2/a',                     # string prefix but not a parent path
        '/mnt/other',
        'relative/path',
        PurePosixPath('/mnt'),                 # parent of the root, not under it
        PureWindowsPath('//server/LabData/a'), # different share
    ])
    def test_try_split_no_match(self, mapping, path):
        assert mapping.try_split(path) is None

    def test_try_split_keeps_flavor_when_requested(self, mapping):
        root, rel = mapping.try_split('Y:\\a\\b', posix_relpath=False)
        assert isinstance(rel, PureWindowsPath)
        assert rel == PureWindowsPath('a/b')

    def test_posix_path_object_not_compared_to_windows_roots(self):
        mapping = EquivalentPathsByPlatform(windows_paths=['Y:\\'])
        assert mapping.try_split(PurePosixPath('/Y:/a')) is None


class TestEquivalentPathsByPlatform:
    def test_canonical_paths_are_first(self, mapping):
        assert mapping.get_path_for_platform('windows') == PureWindowsPath('Y:/')
        assert mapping.get_path_for_platform('posix') == PurePosixPath('/mnt/bigdata')

    def test_missing_platform_raises(self):
        with pytest.raises(RuntimeError):
            EquivalentPathsByPlatform(posix_paths=['/a']).get_path_for_platform('windows')
        with pytest.raises(RuntimeError):
            EquivalentPathsByPlatform(windows_paths=['C:\\']).get_path_for_platform('posix')

    def test_invalid_platform_raises(self, mapping: EquivalentPathsByPlatform):
        with pytest.raises(ValueError):
            mapping.get_path_for_platform('mac')  # type: ignore

    def test_get_path_for_host(self, mapping, windows_host, posix_host):
        assert mapping.get_path_for_host(windows_host) == PureWindowsPath('Y:/')
        assert mapping.get_path_for_host(posix_host) == PurePosixPath('/mnt/bigdata')

    @pytest.mark.parametrize('path, platform, expected', [
        ('/mnt/bigdata/a/b.txt', 'windows', PureWindowsPath('Y:/a/b.txt')),
        ('Y:\\a\\b.txt', 'posix', PurePosixPath('/mnt/bigdata/a/b.txt')),
        ('\\\\server.lab\\LabData2\\a', 'windows', PureWindowsPath('Y:/a')),  # alias -> canonical
        ('\\\\server\\LabData2\\a\\b', 'posix', PurePosixPath('/mnt/bigdata/a/b')),
    ])
    def test_try_map_path_to_platform(self, mapping, path, platform, expected):
        mapped = mapping.try_map_path_to_platform(path, platform)
        assert mapped == expected
        assert type(mapped) is type(expected)

    def test_try_map_path_to_platform_no_match(self, mapping):
        assert mapping.try_map_path_to_platform('/other/a', 'windows') is None

    def test_try_map_path_to_host(self, mapping, windows_host, posix_host):
        assert mapping.try_map_path_to_host('/mnt/bigdata/a', windows_host) == PureWindowsPath('Y:/a')
        assert mapping.try_map_path_to_host('Y:\\a', posix_host) == PurePosixPath('/mnt/bigdata/a')

    def test_try_map_path_to_localhost(self, mapping, network):
        mapped = mapping.try_map_path_to_host('Y:\\a\\b')
        expected = Path('Y:/a/b') if IS_WINDOWS else Path('/mnt/bigdata/a/b')
        assert mapped == expected

    def test_get_local_path(self, mapping, network):
        assert mapping.get_local_path() == (Path('Y:/') if IS_WINDOWS else Path('/mnt/bigdata'))


# ------ path mapper functions ------ #

class TestAcceptAnyPathMappable:
    @pytest.fixture
    def add_suffix(self) -> paths.PathMapper:
        @paths.accept_any_path_mappable
        def add_suffix(path: PurePath | str, suffix='_x'):
            return PurePosixPath(str(path) + suffix)
        return add_suffix

    def test_none(self, add_suffix: paths.PathMapper):
        assert add_suffix(None) is None

    def test_str_returns_str(self, add_suffix: paths.PathMapper):
        assert add_suffix('a') == 'a_x'

    def test_bytes_decoded_to_str(self, add_suffix: paths.PathMapper):
        assert add_suffix(np.bytes_(b'a')) == 'a_x'

    def test_purepath_returns_path(self, add_suffix: paths.PathMapper):
        assert add_suffix(PurePosixPath('a')) == PurePosixPath('a_x')

    def test_nested_lists(self, add_suffix: paths.PathMapper):
        my_list: list[paths.PathMappable] = ['a', None, ['b', PurePosixPath('c')]]
        assert add_suffix(my_list) == ['a_x', None, ['b_x', PurePosixPath('c_x')]]

    def test_extra_args_forwarded(self, add_suffix: paths.PathMapper):
        assert add_suffix(['a'], suffix='_y') == ['a_y']

    def test_custom_mappable_delegates(self, add_suffix: paths.PathMapper):
        class Holder:
            def __init__(self, path):
                self.path = path

            def apply_path_mapper(self, path_mapper, *args, **kwargs):
                return Holder(path_mapper(self.path, *args, **kwargs))

        assert isinstance(Holder('a'), paths.CustomPathMappable)
        res = add_suffix(Holder('a'), suffix='_z')
        assert isinstance(res, Holder) and res.path == 'a_z'


@pytest.fixture
def mapped_root(monkeypatch, mapping, network):
    """Root mappings installed and the root data dir set to a path inside the mapping, for the local platform"""
    monkeypatch.setattr(paths, '_root_mappings', [mapping])
    root = Path('Y:/root') if IS_WINDOWS else Path('/mnt/bigdata/root')
    monkeypatch.setattr(paths, '_root_data_dir', root)
    return root


class TestNormalizePath:
    def test_relative_branches_from_root(self, root_data_dir, no_root_mappings):
        assert paths.normalize_path('processed/x.tif') == str(root_data_dir / 'processed' / 'x.tif')
        assert paths.normalize_path(PurePosixPath('processed/x.tif')) == root_data_dir / 'processed' / 'x.tif'

    def test_unmapped_absolute_unchanged(self, root_data_dir, no_root_mappings, tmp_path):
        other = tmp_path / 'elsewhere' / 'x.tif'
        assert paths.normalize_path(str(other)) == str(other)
        assert paths.normalize_path(other) == other

    def test_none_and_list(self, root_data_dir, no_root_mappings):
        assert paths.normalize_path(None) is None
        assert paths.normalize_path(['a', None]) == [str(root_data_dir / 'a'), None]

    @pytest.mark.parametrize('path', ['/mnt/bigdata/proc/x.tif', 'Y:\\proc\\x.tif', '\\\\server\\LabData2\\proc\\x.tif'])
    def test_mapped_to_explicit_host(self, mapped_root, path, windows_host, posix_host):
        assert paths.normalize_path(path, for_host=windows_host) == str(PureWindowsPath('Y:/proc/x.tif'))
        assert paths.normalize_path(path, for_host=posix_host) == '/mnt/bigdata/proc/x.tif'

    @pytest.mark.parametrize('path', ['/mnt/bigdata/proc/x.tif', 'Y:\\proc\\x.tif'])
    def test_mapped_to_localhost(self, mapped_root, path):
        expected = 'Y:\\proc\\x.tif' if IS_WINDOWS else '/mnt/bigdata/proc/x.tif'
        assert paths.normalize_path(path) == expected

    def test_relative_for_same_platform_host(self, mapped_root, windows_host, posix_host):
        host = windows_host if IS_WINDOWS else posix_host
        assert paths.normalize_path('processed/x.tif', for_host=host) == str(mapped_root / 'processed' / 'x.tif')

    def test_relative_for_other_platform_host(self, mapped_root, windows_host, posix_host):
        if IS_WINDOWS:
            assert paths.normalize_path('processed/x.tif', for_host=posix_host) == '/mnt/bigdata/root/processed/x.tif'
        else:
            assert paths.normalize_path('processed/x.tif', for_host=windows_host) == 'Y:\\root\\processed\\x.tif'


class TestRelativizePath:
    def test_absolute_under_root(self, root_data_dir):
        assert paths.relativize_path(str(root_data_dir / 'processed' / 'x.tif')) == 'processed/x.tif'
        assert paths.relativize_path(root_data_dir / 'processed' / 'x.tif') == PurePosixPath('processed/x.tif')

    def test_relative_converted_to_posix(self, root_data_dir):
        assert paths.relativize_path(str(Path('processed') / 'x.tif')) == 'processed/x.tif'

    def test_absolute_outside_root_kept_with_warning(self, root_data_dir, tmp_path, caplog):
        other = tmp_path / 'elsewhere' / 'x.tif'
        with caplog.at_level(logging.WARNING):
            assert paths.relativize_path(str(other)) == str(other)
        assert 'Cannot relativize' in caplog.text

    def test_round_trip_with_normalize(self, root_data_dir, no_root_mappings):
        original = str(root_data_dir / 'processed' / 'a' / 'b.mmap')
        assert paths.normalize_path(paths.relativize_path(original)) == original


# ------ data directory helpers ------ #

def test_get_raw_dir(root_data_dir):
    assert paths.get_raw_dir(123, 'my_rec') == str(root_data_dir / 'raw' / 'my_rec' / '123')
    assert paths.get_raw_dir('m1') == str(root_data_dir / 'raw' / 'learning_ppc' / 'm1')


def test_get_processed_dir(root_data_dir):
    expected = root_data_dir / 'processed' / 'my_rec' / '123'
    assert paths.get_processed_dir(123, 'my_rec') == str(expected)
    assert not expected.exists()
    assert paths.get_processed_dir(123, 'my_rec', create_if_not_found=True) == str(expected)
    assert expected.is_dir()


@pytest.mark.parametrize('result, expected', [
    (os.path.join('dir', 'x.mmap'), os.path.join('dir', 'x_params.json')),
    ('x', 'x_params.json'),
    (Path('dir') / 'x.y.hdf5', os.path.join('dir', 'x.y_params.json')),
])
def test_params_file_for_result(result, expected):
    assert paths.params_file_for_result(result) == expected


# ------ timestamped files ------ #

FIXED_NOW = datetime(2025, 7, 18, 17, 14, 0)
FIXED_STAMP = '2025-07-18_17-14-00'

@pytest.fixture
def frozen_now(monkeypatch):
    class FrozenDatetime:
        @staticmethod
        def now():
            return FIXED_NOW
    monkeypatch.setattr(paths, 'datetime', FrozenDatetime)


class TestTimestamps:
    @pytest.mark.parametrize('pattern', ['example_file_%dt.npy', 'example_file_%{dt}.npy'])
    def test_make_timestamped_filename(self, frozen_now, pattern):
        # example from the docstring
        assert paths.make_timestamped_filename(pattern) == f'example_file_{FIXED_STAMP}.npy'

    def test_underscore_after_slot(self, frozen_now):
        # identifiers can't contain underscores, so text right after %dt is not part of the name
        assert paths.make_timestamped_filename('a_%dt_b.txt') == f'a_{FIXED_STAMP}_b.txt'

    def test_add_timestamp_to_path(self, frozen_now, tmp_path):
        assert paths.add_timestamp_to_path(str(tmp_path / 'movie.tif')) == str(tmp_path / f'movie_{FIXED_STAMP}.tif')

    @pytest.fixture
    def stamped_dir(self, tmp_path):
        names = [
            'res_2025-01-01_00-00-00.npy',
            'res_2025-06-01_12-00-00.npy',
            'res_2024-12-31_23-59-59.npy',
            # non-matching:
            'res_latest.npy',
            'res_2025-01-01_00-00-00.npy.bak',
            'xres_2025-02-01_00-00-00.npy',
            'res_2025-1-01_00-00-00.npy',
            'other_2025-03-01_00-00-00.npy',
        ]
        for name in names:
            (tmp_path / name).touch()
        return tmp_path

    @pytest.mark.parametrize('as_str', [True, False])
    def test_get_all_sorted_newest_first(self, stamped_dir, as_str):
        parent = str(stamped_dir) if as_str else stamped_dir
        assert paths.get_all_timestamped_files(parent, 'res_%dt.npy') == [
            os.path.join(parent, 'res_2025-06-01_12-00-00.npy'),
            os.path.join(parent, 'res_2025-01-01_00-00-00.npy'),
            os.path.join(parent, 'res_2024-12-31_23-59-59.npy'),
        ]

    def test_get_latest(self, stamped_dir):
        assert paths.get_latest_timestamped_file(stamped_dir, 'res_%dt.npy') == \
            os.path.join(stamped_dir, 'res_2025-06-01_12-00-00.npy')

    def test_get_latest_none_found(self, stamped_dir):
        assert paths.get_latest_timestamped_file(stamped_dir, 'nothing_%dt.npy') is None

    def test_missing_dir(self, tmp_path):
        assert paths.get_all_timestamped_files(tmp_path / 'nope', 'res_%dt.npy') == []

    def test_regex_special_chars_are_literal(self, tmp_path):
        (tmp_path / 'res(1)+_2025-01-01_00-00-00.npy').touch()
        (tmp_path / 'res11_2025-01-01_00-00-00.npy').touch()
        assert paths.get_all_timestamped_files(tmp_path, 'res(1)+_%dt.npy') == [
            os.path.join(tmp_path, 'res(1)+_2025-01-01_00-00-00.npy')]

    def test_round_trip_with_make(self, frozen_now, tmp_path):
        name = paths.make_timestamped_filename('out_%dt.json')
        (tmp_path / name).touch()
        assert paths.get_latest_timestamped_file(tmp_path, 'out_%dt.json') == os.path.join(tmp_path, name)

    def test_get_all_braced_placeholder(self, stamped_dir):
        assert len(paths.get_all_timestamped_files(stamped_dir, 'res_%{dt}.npy')) == 3


class TestLinkedTimestampedPath:
    @pytest.fixture
    def source(self, tmp_path):
        src = tmp_path / 'movie.tif'
        src.write_bytes(b'data')
        return src

    def test_link_exists_inside_and_removed_after(self, frozen_now, source):
        with paths.linked_timestamped_path(str(source)) as link:
            assert link == str(source.parent / f'movie_{FIXED_STAMP}.tif')
            assert os.path.samefile(link, source)
            assert Path(link).read_bytes() == b'data'
        assert not os.path.exists(link)
        assert source.exists()

    def test_link_removed_on_exception(self, frozen_now, source):
        link_path = source.parent / f'movie_{FIXED_STAMP}.tif'
        with pytest.raises(RuntimeError):
            with paths.linked_timestamped_path(str(source)):
                raise RuntimeError('fail inside')
        assert not link_path.exists()
