"""Tests for cmcode.util.scaled (pandas extension types for pixel/um offsets)"""
import numpy as np
import pandas as pd
import pytest

from cmcode.util.scaled import (ScaledOffsetDtype, ScaledPixels, ScaledUm, ScaledSeries, ScaledDataFrame,
                                make_scaled_df, make_pixel_df, make_um_df)


def pixel_series(values, umpp: float | None = 0.5, dtype=None, **kwargs) -> ScaledSeries:
    values = np.asarray(values, dtype=dtype)
    return ScaledSeries(values, dtype=ScaledPixels(umpp, dtype=values.dtype), **kwargs)


def um_series(values, umpp: float | None = 0.5, dtype=None, **kwargs) -> ScaledSeries:
    values = np.asarray(values, dtype=dtype)
    return ScaledSeries(values, dtype=ScaledUm(umpp, dtype=values.dtype), **kwargs)


class TestDtype:
    def test_helpers_set_unit(self):
        assert ScaledPixels(0.5).unit == 'pixels'
        assert ScaledUm(0.5).unit == 'um'
        assert ScaledPixels(0.5).um_per_pixel == 0.5

    def test_numpy_dtype(self):
        dt = ScaledPixels(0.5, dtype=np.int32)
        assert dt.numpy_dtype == np.dtype(np.int32)
        assert dt.type is np.int32

    @pytest.mark.parametrize('dt, expected', [
        (ScaledOffsetDtype(None, None, np.float64), 'ScaledOffset'),
        (ScaledPixels(0.5, np.float64), 'ScaledPixels(0.5, float64)'),
        (ScaledUm(None, np.int64), 'ScaledUm(None, int64)'),
    ])
    def test_repr(self, dt, expected):
        assert repr(dt) == expected

    def test_common_dtype_same(self):
        dt = ScaledPixels(0.5, np.float64)
        common = dt._get_common_dtype([dt, ScaledPixels(0.5, np.float64)])
        assert isinstance(common, ScaledOffsetDtype)
        assert (common.unit, common.um_per_pixel, common.numpy_dtype) == ('pixels', 0.5, np.dtype(np.float64))

    def test_common_dtype_heterogeneous(self):
        """Different resolutions -> um_per_pixel None; different units -> unit None; numeric type promoted"""
        dt = ScaledPixels(0.5, np.int64)
        common = dt._get_common_dtype([dt, ScaledPixels(2.0, np.float32)])
        assert isinstance(common, ScaledOffsetDtype)
        assert (common.unit, common.um_per_pixel, common.numpy_dtype) == ('pixels', None, np.dtype(np.float64))

        common = dt._get_common_dtype([dt, ScaledUm(0.5, np.int64)])
        assert isinstance(common, ScaledOffsetDtype)
        assert (common.unit, common.um_per_pixel) == (None, 0.5)

    def test_series_has_dtype(self):
        s = pd.Series([1.0, 2.0], dtype=ScaledPixels(0.5))
        assert isinstance(s.dtype, ScaledOffsetDtype)
        assert s.dtype.unit == 'pixels'


class TestScaledSeries:
    def test_properties(self):
        s = pixel_series([1.0, 2.0], umpp=0.25)
        assert s.unit == 'pixels'
        assert s.um_per_pixel == 0.25

    def test_properties_on_plain_series(self):
        s = ScaledSeries([1.0, 2.0])
        assert s.unit is None
        assert s.um_per_pixel is None

    def test_set_um_per_pixel(self):
        s = pixel_series([1.0], umpp=0.25)
        s = s.to_um_per_pixel(2.0)
        assert isinstance(s.dtype, ScaledOffsetDtype)
        assert s.dtype.um_per_pixel == 2.0

    def test_set_um_per_pixel_plain_raises(self):
        s = ScaledSeries([1.0])
        with pytest.raises(RuntimeError):
            s.to_um_per_pixel(2.0)

    def test_to_um(self):
        s = pixel_series([2.0, 4.0], umpp=0.5, index=['a', 'b'], name='x')
        um = s.to_um()
        np.testing.assert_allclose(um.to_numpy(), [1.0, 2.0])
        assert um.unit == 'um' and um.um_per_pixel == 0.5
        assert list(um.index) == ['a', 'b'] and um.name == 'x'
        assert isinstance(um, ScaledSeries)

    def test_to_pixels(self):
        px = um_series([1.0, 2.0], umpp=0.5).to_pixels()
        np.testing.assert_allclose(px.to_numpy(), [2.0, 4.0])
        assert px.unit == 'pixels'

    def test_int_pixels_to_um_becomes_float(self):
        um = pixel_series([1, 3], umpp=0.5).to_um()
        np.testing.assert_allclose(um.to_numpy(), [0.5, 1.5])

    def test_round_trip(self):
        s = pixel_series([1.5, -2.0, 7.25], umpp=0.3)
        np.testing.assert_allclose(s.to_um().to_pixels().to_numpy(), s.to_numpy())

    def test_same_unit_returns_self_unless_copy_requested(self):
        s = pixel_series([1.0, 2.0])
        assert s.to_pixels() is s
        copied = s.to_pixels(always_copy=True)
        assert copied is not s
        assert copied.dtype == s.dtype
        np.testing.assert_array_equal(copied.to_numpy(), s.to_numpy())

    def test_to_unit_errors(self):
        with pytest.raises(TypeError):
            ScaledSeries([1.0]).to_um()
        with pytest.raises(TypeError):
            pixel_series([1.0], umpp=None).to_um()
        with pytest.raises(TypeError):
            ScaledSeries([1.0], dtype=ScaledOffsetDtype(None, 0.5, np.float64)).to_um()

    def test_distance(self):
        assert pixel_series([3.0, 4.0]).distance() == pytest.approx(5.0)

    def test_distance_errors(self):
        with pytest.raises(TypeError):
            ScaledSeries([3.0, 4.0]).distance()
        with pytest.raises(TypeError):
            ScaledSeries([3.0, 4.0], dtype=ScaledOffsetDtype(None, 0.5, np.float64)).distance()


class TestScaledArrayOps:
    def test_add_same_unit(self):
        res = pixel_series([1.0, 2.0]) + pixel_series([3.0, 4.0])
        np.testing.assert_allclose(res.to_numpy(), [4.0, 6.0])
        assert isinstance(res.dtype, ScaledOffsetDtype) and res.dtype.unit == 'pixels'

    def test_add_different_resolution_keeps_unit(self):
        res = pixel_series([1.0], umpp=0.5) + pixel_series([3.0], umpp=2.0)
        assert res.dtype.unit == 'pixels'
        assert res.dtype.um_per_pixel is None

    def test_add_different_units_raises(self):
        with pytest.raises(TypeError):
            pixel_series([1.0]) + um_series([1.0])

    def test_scalar_multiplication_keeps_dtype(self):
        res = pixel_series([1.0, 2.0], umpp=0.5) * 2
        np.testing.assert_allclose(res.to_numpy(), [2.0, 4.0])
        assert res.dtype.unit == 'pixels' and res.dtype.um_per_pixel == 0.5

    def test_compare_same_unit(self):
        res = pixel_series([1.0, 5.0]) > pixel_series([2.0, 2.0])
        np.testing.assert_array_equal(np.asarray(res), [False, True])

    def test_compare_different_units_raises(self):
        with pytest.raises(TypeError):
            pixel_series([1.0]) > um_series([1.0])  # ruff: ignore[useless-comparison]

    def test_abs(self):
        res = abs(pixel_series([-1.5, 2.0]))
        np.testing.assert_allclose(res.to_numpy(), [1.5, 2.0])
        assert isinstance(res.dtype, ScaledOffsetDtype)
        assert res.dtype.unit == 'pixels'

    @pytest.mark.parametrize('dtype', [np.float64, np.int64])
    def test_negation(self, dtype):
        res = -pixel_series([1, -2], dtype=dtype)
        np.testing.assert_array_equal(res.to_numpy(), np.array([-1, 2], dtype=dtype))
        assert isinstance(res.dtype, ScaledOffsetDtype)
        assert res.dtype.unit == 'pixels'


@pytest.fixture
def px_df() -> ScaledDataFrame:
    """2 points, y/x pixel columns with different resolutions"""
    return make_pixel_df(np.array([[1.0, 2.0], [3.0, 4.0]]), dim_names=['y', 'x'], pixel_size=[0.5, 2.0])


class TestScaledDataFrame:
    def test_columns_and_resolution(self, px_df):
        assert list(px_df.columns) == ['y', 'x']
        assert px_df.um_per_pixel == {'y': 0.5, 'x': 2.0}
        assert all(dt.unit == 'pixels' for dt in px_df.dtypes)

    def test_column_access_is_scaled_series(self, px_df):
        assert isinstance(px_df['y'], ScaledSeries)
        assert px_df['y'].um_per_pixel == 0.5

    def test_int_key_selects_row_as_frame(self, px_df):
        row = px_df[1]
        assert isinstance(row, ScaledDataFrame)
        assert row.shape == (1, 2)
        np.testing.assert_allclose(row.to_numpy(), [[3.0, 4.0]])

    def test_iterpoints(self, px_df):
        points = list(px_df.iterpoints())
        assert [ind for ind, _ in points] == [0, 1]
        assert all(isinstance(pt, ScaledDataFrame) and pt.shape == (1, 2) for _, pt in points)

    def test_check_all_scaled_raises_for_plain_column(self, px_df):
        df = px_df.copy()
        df['z'] = [1.0, 2.0]
        with pytest.raises(TypeError):
            df.um_per_pixel  # ruff: ignore[useless-expression]

    def test_to_numpy_promotes(self):
        df = make_pixel_df({'y': np.array([1, 2]), 'x': np.array([0.5, 1.5])}, pixel_size=1.0)
        arr = df.to_numpy()
        assert arr.dtype == np.float64
        np.testing.assert_allclose(arr, [[1, 0.5], [2, 1.5]])

    def test_to_numpy_with_plain_column(self, px_df):
        df = px_df.copy()
        df['plane'] = [0.0, 1.0]
        np.testing.assert_allclose(df.to_numpy(), [[1.0, 2.0, 0.0], [3.0, 4.0, 1.0]])

    def test_to_um_uses_per_column_resolution(self, px_df):
        um = px_df.to_um()
        np.testing.assert_allclose(um.to_numpy(), [[0.5, 4.0], [1.5, 8.0]])
        assert all(dt.unit == 'um' for dt in um.dtypes)
        assert um.um_per_pixel == {'y': 0.5, 'x': 2.0}

    def test_to_unit_does_not_modify_original(self, px_df):
        px_df.to_um()
        np.testing.assert_allclose(px_df.to_numpy(), [[1.0, 2.0], [3.0, 4.0]])
        assert all(dt.unit == 'pixels' for dt in px_df.dtypes)

    def test_to_pixels_round_trip(self, px_df):
        np.testing.assert_allclose(px_df.to_um().to_pixels().to_numpy(), px_df.to_numpy())

    def test_distance_same_unit(self, px_df):
        dist = px_df.distance()
        np.testing.assert_allclose(dist.to_numpy(), [np.hypot(1, 2), np.hypot(3, 4)])
        assert isinstance(dist, ScaledSeries)
        assert dist.unit == 'pixels'
        assert dist.um_per_pixel is None  # resolutions differ between columns
        assert dist.name == 'distance (pixels)'

    def test_distance_converted(self, px_df):
        dist = px_df.distance(unit='um')
        np.testing.assert_allclose(dist.to_numpy(), [np.hypot(0.5, 4.0), np.hypot(1.5, 8.0)])
        assert dist.unit == 'um'

    def test_distance_mixed_units_raises(self):
        df = pd.concat([make_pixel_df({'y': [1.0]}, pixel_size=0.5), make_um_df({'x': [1.0]}, pixel_size=0.5)], axis=1)
        assert isinstance(df, ScaledDataFrame)
        with pytest.raises(ValueError):
            df.distance()
        # but converting first works
        np.testing.assert_allclose(df.distance(unit='um').to_numpy(), [np.hypot(0.5, 1.0)])

    def test_distance_no_columns_raises(self):
        with pytest.raises(ValueError):
            ScaledDataFrame(index=pd.Series([0, 1])).distance()

    def test_to_numpy_int_columns(self):
        df = make_pixel_df(np.array([[1, 2], [3, 4]]), dim_names=['y', 'x'], pixel_size=1.0)
        np.testing.assert_array_equal(df.to_numpy(), [[1, 2], [3, 4]])

    def test_distance_of_int_columns_not_truncated(self):
        df = make_pixel_df(np.array([[1, 1], [3, 4]]), dim_names=['y', 'x'], pixel_size=1.0)
        np.testing.assert_allclose(df.distance().to_numpy(), [np.sqrt(2), 5.0])


class TestMakeScaledDf:
    def test_from_mapping(self):
        df = make_scaled_df({'y': [1, 2], 'x': [3, 4]}, unit='um', pixel_size={'y': 0.5, 'x': 0.25})
        assert list(df.columns) == ['y', 'x']
        assert df.um_per_pixel == {'y': 0.5, 'x': 0.25}
        assert all(dt.unit == 'um' for dt in df.dtypes)

    def test_mapping_with_dim_names_raises(self):
        with pytest.raises(TypeError):
            make_scaled_df({'y': [1]}, unit='um', dim_names=['y'])

    def test_from_dataframe(self):
        df = make_scaled_df(pd.DataFrame({'a': [1.0], 'b': [2.0]}), unit='pixels', pixel_size=[1.0, 2.0])
        assert df.um_per_pixel == {'a': 1.0, 'b': 2.0}

    def test_from_array_with_dim_names(self):
        df = make_scaled_df(np.zeros((3, 2)), unit='pixels', dim_names=['y', 'x'], pixel_size=0.5)
        assert df.shape == (3, 2)
        assert df.um_per_pixel == {'y': 0.5, 'x': 0.5}

    def test_dim_names_inferred_from_pixel_size_mapping(self):
        df = make_scaled_df(np.zeros((1, 2)), unit='pixels', pixel_size={'y': 0.5, 'x': 1.0})
        assert list(df.columns) == ['y', 'x']

    def test_dim_names_inferred_from_pixel_size_series(self):
        df = make_scaled_df(np.zeros((1, 2)), unit='pixels', pixel_size=pd.Series({'y': 0.5, 'x': 1.0}))
        assert df.um_per_pixel == {'y': 0.5, 'x': 1.0}

    def test_dim_names_not_inferrable_raises(self):
        with pytest.raises(RuntimeError):
            make_scaled_df(np.zeros((1, 2)), unit='pixels', pixel_size=[0.5, 1.0])

    def test_1d_array_is_one_point(self):
        df = make_scaled_df(np.array([1.0, 2.0]), unit='pixels', dim_names=['y', 'x'])
        assert df.shape == (1, 2)

    def test_3d_array_raises(self):
        with pytest.raises(TypeError):
            make_scaled_df(np.zeros((1, 2, 3)), unit='pixels', dim_names=['a', 'b'])

    def test_index(self):
        df = make_pixel_df(np.zeros((2, 1)), dim_names=['y'], index=[10, 20])
        assert list(df.index) == [10, 20]

    def test_none_pixel_size(self):
        df = make_pixel_df({'y': [1.0]})
        assert df.um_per_pixel == {'y': None}

    def test_make_um_df(self):
        df = make_um_df({'y': [1.0]}, pixel_size=0.5)
        assert df.dtypes.iloc[0].unit == 'um'
        np.testing.assert_allclose(df.to_pixels().to_numpy(), [[2.0]])
