"""Tests for cmcode.util.naming (session name formatting/parsing)"""
import numpy as np
import pytest

from cmcode.util import naming


class TestMakeSessName:
    @pytest.mark.parametrize('sess_id, tag, underscore, zero_padded, expected', [
        (5, None, True, False, '5'),
        (5, 'ds2', True, False, '5_ds2'),
        (5, 'ds2', False, False, '5ds2'),
        (5, 'ds2', True, True, '005_ds2'),
        (5, None, True, True, '005'),
        (1234, 'x', False, True, '1234x'),  # zero padding never truncates
    ])
    def test_formats(self, sess_id, tag, underscore, zero_padded, expected):
        assert naming.make_sess_name(sess_id, tag, underscore=underscore, zero_padded=zero_padded) == expected

    def test_empty_tag_is_no_tag(self):
        assert naming.make_sess_name(7, '') == '7'

    def test_numpy_integer(self):
        assert naming.make_sess_name(np.int64(12), 'a', zero_padded=True) == '012_a'


class TestMakeSessNames:
    def test_ints_without_tags(self):
        assert naming.make_sess_names([1, np.int32(2)]) == ['1', '2']

    def test_ints_with_tags(self):
        assert naming.make_sess_names([1, 2], tags=['a', None], zero_padded=True) == ['001_a', '002']

    def test_strings_passed_through(self):
        assert naming.make_sess_names(['3_foo', 4]) == ['3_foo', '4']

    def test_string_with_tag_raises(self):
        with pytest.raises(ValueError):
            naming.make_sess_names(['3_foo'], tags=['bar'])

    def test_string_with_none_tag_ok(self):
        assert naming.make_sess_names(['3_foo'], tags=[None]) == ['3_foo']


class TestSplitSessName:
    @pytest.mark.parametrize('name, expected', [
        ('5', (5, None)),
        ('5_ds2', (5, 'ds2')),
        ('5ds2', (5, 'ds2')),
        ('005_ds2', (5, 'ds2')),
        ('12_ds2_extra', (12, 'ds2_extra')),  # underscores later in the tag are fine
    ])
    def test_valid(self, name, expected):
        assert naming.split_sess_name(name) == expected

    @pytest.mark.parametrize('name', ['abc', '', '_5'])
    def test_no_leading_digits_raises(self, name):
        with pytest.raises(ValueError):
            naming.split_sess_name(name)

    @pytest.mark.parametrize('name', ['5_2', '5__foo'])
    def test_invalid_tag_raises(self, name):
        with pytest.raises(ValueError):
            naming.split_sess_name(name)

    @pytest.mark.parametrize('sess_id, tag', [(1, None), (3, 'ds2'), (100, 'abc_def')])
    @pytest.mark.parametrize('underscore', [True, False])
    @pytest.mark.parametrize('zero_padded', [True, False])
    def test_round_trip(self, sess_id, tag, underscore, zero_padded):
        name = naming.make_sess_name(sess_id, tag, underscore=underscore, zero_padded=zero_padded)
        assert naming.split_sess_name(name) == (sess_id, tag)


def test_split_sess_names_mixed():
    assert naming.split_sess_names([3, '4_x', '010']) == ([3, 4, 10], [None, 'x', None])


@pytest.mark.parametrize('name, underscore, zero_padded, expected', [
    ('5_ds2', False, True, '005ds2'),
    ('005', True, False, '5'),
    ('7abc', True, False, '7_abc'),
])
def test_format_sess_name(name, underscore, zero_padded, expected):
    assert naming.format_sess_name(name, underscore=underscore, zero_padded=zero_padded) == expected
