"""
Tests for the state logic of cmcode.caiman_viz.CNMFVizWideContainer.

The real __init__ needs CNMF results from mesmerize-core and a fastplotlib canvas, so most tests build an instance
with __new__ (see bare_container) and set only the attributes the method under test uses, with fakes for the
fastplotlib subplots/graphics. Base-class (mesmerize-viz CNMFVizContainer) methods are replaced by recorders
where the method under test calls super().
"""
from collections import UserDict
import logging
from types import SimpleNamespace
from typing import Any, cast

import holoviews as hv
from ipywidgets import Button, Checkbox, Dropdown, VBox
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cmcode import caiman_viz as cv
from cmcode.cnmf_ext import MetricInfo
from cmcode.util.image import BorderSpec
from tests.helpers import flat
from tests.unit.caiman_viz_helpers import blob, caiman_style_contour, Recorder, square_ring


def bare_container(**attrs: Any) -> cv.CNMFVizWideContainer:
    """CNMFVizWideContainer created without running __init__, with the given attributes"""
    container = cv.CNMFVizWideContainer.__new__(cv.CNMFVizWideContainer)
    container.__dict__.update(attrs)
    return container


@pytest.fixture
def plain_cnmf_ext(monkeypatch: pytest.MonkeyPatch):
    """Let _cnmf_obj_ext return the (fake) _cnmf_obj instead of asserting it's a CNMFExt"""
    monkeypatch.setattr(cv.CNMFVizWideContainer, '_cnmf_obj_ext', property(lambda self: self._cnmf_obj))


# ------ constructor arguments ------ #

class _StopInit(Exception):
    """Raised by the fake base __init__ to stop construction after the subclass has prepared its arguments"""


class TestInitArguments:
    """Checks what CNMFVizWideContainer.__init__ passes on to the base class constructor"""
    n_images = 2

    @pytest.fixture
    def base_init(self, monkeypatch: pytest.MonkeyPatch) -> Recorder:
        def fake_init(container, dataframe, **kwargs):
            base_init.calls.append(((container, dataframe), kwargs))
            raise _StopInit
        base_init = Recorder()
        monkeypatch.setattr(cv.CNMFVizContainer, '__init__', fake_init)
        return base_init

    def construct(self, base_init: Recorder, **kwargs) -> tuple[cv.CNMFVizWideContainer, dict]:
        """Returns (partially initialized container, image_widget_kwargs passed to base class)"""
        with pytest.raises(_StopInit):
            cv.CNMFVizWideContainer(pd.DataFrame(), image_data_options=['corr', 'mean'], **kwargs)
        (container, _), base_kwargs = base_init.calls[0]
        return container, base_kwargs['image_widget_kwargs']

    def test_defaults_stack_images_vertically(self, base_init: Recorder):
        _, iw_kwargs = self.construct(base_init, n_planes=3)
        assert iw_kwargs['grid_shape'] == (2, 1)
        assert iw_kwargs['grid_plot_kwargs']['size'] == (900, 900)
        assert 'frame_apply' not in iw_kwargs

    def test_separate_planes_get_one_column_each(self, base_init: Recorder):
        _, iw_kwargs = self.construct(base_init, n_planes=3, separate_axes_per_plane=True)
        assert iw_kwargs['grid_shape'] == (2, 3)

    def test_custom_grid_and_size_kept(self, base_init: Recorder):
        _, iw_kwargs = self.construct(base_init, n_planes=2, separate_axes_per_plane=True, image_widget_kwargs={
            'grid_shape': (1, 2), 'grid_plot_kwargs': {'size': (10, 20)}})
        assert iw_kwargs['grid_shape'] == (1, 4)
        assert iw_kwargs['grid_plot_kwargs']['size'] == (10, 20)

    def test_each_subplot_crops_its_plane(self, base_init: Recorder):
        _, iw_kwargs = self.construct(base_init, n_planes=3, separate_axes_per_plane=True)
        frame = np.arange(4 * 6).reshape(4, 6)
        frame_apply = iw_kwargs['frame_apply']
        assert sorted(frame_apply) == list(range(6))
        for i_image in range(2):
            for plane in range(3):
                # subplots are filled row-major, so data index is i_image * n_planes + plane
                np.testing.assert_array_equal(frame_apply[i_image * 3 + plane](frame), frame[:, 2 * plane:2 * plane + 2])

    def test_user_frame_apply_runs_before_cropping(self, base_init: Recorder):
        def flip(f: np.ndarray) -> np.ndarray:
            return f[:, ::-1]

        _, iw_kwargs = self.construct(base_init, n_planes=2, separate_axes_per_plane=True,
                                      image_widget_kwargs={'frame_apply': {1: flip}})
        frame = np.arange(3 * 4).reshape(3, 4)
        frame_apply = iw_kwargs['frame_apply']
        np.testing.assert_array_equal(frame_apply[0](frame), frame[:, :2])  # image 0: no user function
        np.testing.assert_array_equal(frame_apply[2](frame), frame[:, ::-1][:, :2])  # image 1, plane 0

    def test_single_frame_apply_function_applies_to_first_image(self, base_init: Recorder):
        """Same as fastplotlib's ImageWidget, which treats a single callable as {0: callable}"""
        def negate(f: np.ndarray) -> np.ndarray:
            return -f

        _, iw_kwargs = self.construct(base_init, n_planes=2, separate_axes_per_plane=True,
                                      image_widget_kwargs={'frame_apply': negate})
        frame = np.arange(3 * 4).reshape(3, 4)
        np.testing.assert_array_equal(iw_kwargs['frame_apply'][1](frame), -frame[:, 2:])
        np.testing.assert_array_equal(iw_kwargs['frame_apply'][3](frame), frame[:, 2:])

    def test_plane_offsets_normalized(self, base_init: Recorder):
        container, _ = self.construct(base_init, n_planes=2, separate_axes_per_plane=True,
                                      plane_offsets=pd.DataFrame({'y': [1., 2.], 'x': [3., 4.]}))
        np.testing.assert_array_equal(container._plane_offsets, [[3., 1.], [4., 2.]])

    def test_plane_offsets_ignored_without_separate_planes(self, base_init: Recorder, caplog: pytest.LogCaptureFixture):
        with caplog.at_level(logging.WARNING):
            container, _ = self.construct(base_init, n_planes=2, plane_offsets=[[1., 2.], [3., 4.]])
        np.testing.assert_array_equal(container._plane_offsets, np.zeros((2, 2)))
        assert 'plane_offsets is ignored' in caplog.text

    def test_single_plane_is_never_separated(self, base_init: Recorder):
        container, iw_kwargs = self.construct(base_init, n_planes=1, separate_axes_per_plane=True)
        assert not container._separate_planes
        assert iw_kwargs['grid_shape'] == (2, 1)

    def test_callers_kwargs_not_modified(self, base_init: Recorder):
        iw_kwargs_in: dict[str, Any] = {'cmap': 'gray'}
        self.construct(base_init, n_planes=2, separate_axes_per_plane=True, image_widget_kwargs=iw_kwargs_in)
        assert iw_kwargs_in == {'cmap': 'gray'}

    def test_callers_nested_kwargs_not_modified(self, base_init: Recorder):
        grid_plot_kwargs: dict[str, Any] = {}
        self.construct(base_init, n_planes=2, image_widget_kwargs={'grid_plot_kwargs': grid_plot_kwargs})
        assert grid_plot_kwargs == {}


# ------ data preparation ------ #

class TestGetRowData:
    Y, W = 8, 6

    @pytest.fixture
    def base_data(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
        """Replace the base class _get_row_data with one returning 2 images and a 2-plane CNMF object"""
        comp0 = np.concatenate([blob((self.Y, self.W), 3, 2), np.zeros((self.Y, self.W))], axis=1)
        comp1 = np.concatenate([blob((self.Y, self.W), 4, 3), blob((self.Y, self.W), 4, 3)], axis=1)
        A = sparse.csc_matrix(np.column_stack([flat(comp0), flat(comp1)]))
        data = {
            'images': ['image_a', 'image_b'],
            'contours': (['wide_contour0', 'wide_contour1'], ['com0', 'com1']),
            'cnmf_obj': SimpleNamespace(dims=(self.Y, 2 * self.W), estimates=SimpleNamespace(A=A, dims=None)),
        }
        monkeypatch.setattr(cv.CNMFVizContainer, '_get_row_data', lambda self, index: dict(data))
        return data

    def test_single_axes(self, base_data: dict[str, Any]):
        container = bare_container(n_planes=2, _separate_planes=False)
        data = container._get_row_data(0)
        assert data['images'] == ['image_a', 'image_b']
        assert data['contours'] == data['contours_wide'] == base_data['contours']

    def test_separate_planes(self, base_data: dict[str, Any]):
        container = bare_container(n_planes=2, _separate_planes=True)
        data = container._get_row_data(0)
        assert data['images'] == ['image_a', 'image_a', 'image_b', 'image_b']
        assert data['contours_wide'] == base_data['contours']
        per_plane = data['contours_per_plane']
        assert len(per_plane) == 2 and all(len(plane) == 2 for plane in per_plane)
        assert np.all(np.isnan(per_plane[1][0]))  # component 0 is only in plane 0
        assert data['contours'] == (per_plane[0],)
        assert container._plane_width == self.W

    def test_dims_from_estimates(self, base_data: dict[str, Any]):
        cnmf_obj = base_data['cnmf_obj']
        cnmf_obj.estimates.dims, cnmf_obj.dims = cnmf_obj.dims, None
        container = bare_container(n_planes=2, _separate_planes=True)
        assert len(container._get_row_data(0)['contours_per_plane']) == 2

    def test_3d_dims_rejected(self, base_data: dict[str, Any]):
        base_data['cnmf_obj'].dims = (self.Y, self.W, 2)
        container = bare_container(n_planes=2, _separate_planes=True)
        with pytest.raises(RuntimeError):
            container._get_row_data(0)


class TestGetCnmfDataMapping:
    @pytest.fixture
    def series(self, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
        """Fake base mapping and a series with a correlation image containing NaNs"""
        base_mapping = {
            'cnmf_obj': lambda: 'base_cnmf',
            'mean': lambda: np.full((4, 6), 1.),
            'max': lambda: np.full((4, 6), 2.),
        }
        monkeypatch.setattr(cv.CNMFVizContainer, 'get_cnmf_data_mapping',
                            staticmethod(lambda series, input_movie_kwargs, temporal_kwargs: dict(base_mapping)))
        corr = np.array([[0.5, np.nan], [np.nan, 1.]])
        return SimpleNamespace(caiman=SimpleNamespace(get_corr_image=lambda: corr),
                               params={'main': {'patch': {'border_pix': 3}}})

    def test_corr_nans_replaced(self, series: SimpleNamespace):
        mapping = bare_container(structural_tif_path=None, n_planes=2).get_cnmf_data_mapping(series, {}, {})  # type: ignore
        np.testing.assert_array_equal(mapping['corr'](), [[0.5, 0.], [0., 1.]])
        assert 'structural_input' not in mapping

    def test_cnmf_obj_wrapped(self, series: SimpleNamespace, monkeypatch: pytest.MonkeyPatch):
        wrap = Recorder(return_value='wrapped')
        monkeypatch.setattr(cv, 'CNMFExt', wrap)
        mapping = bare_container(structural_tif_path=None, n_planes=2).get_cnmf_data_mapping(series, {}, {})  # type: ignore
        assert mapping['cnmf_obj']() == 'wrapped'
        assert wrap.kwargs == {'copy_from': 'base_cnmf'}

    def test_equalized_projections_use_border_for_each_plane(self, series: SimpleNamespace,
                                                             monkeypatch: pytest.MonkeyPatch):
        preprocess = Recorder(return_value='equalized')
        monkeypatch.setattr(cv, 'preprocess_proj_for_seed', preprocess)
        mapping = bare_container(structural_tif_path=None, n_planes=2).get_cnmf_data_mapping(series, {}, {})  # type: ignore
        assert mapping['max_equalized']() == 'equalized'
        (proj,), kwargs = preprocess.calls[0]
        np.testing.assert_array_equal(proj, 2.)
        assert kwargs == {'borders': [BorderSpec.equal(3)] * 2}

    def test_structural_movie_planes_flattened_along_x(self, series: SimpleNamespace,
                                                       monkeypatch: pytest.MonkeyPatch):
        movie = np.random.default_rng(0).random((5, 4, 3, 2))  # T x Y x X x planes
        load = Recorder(return_value=movie)
        monkeypatch.setattr(cv.caiman, 'load', load)
        container = bare_container(structural_tif_path='structural.tif', n_planes=2)
        mapping = container.get_cnmf_data_mapping(series, {}, {})  # type: ignore
        structural = mapping['structural_input']()
        assert load.args == ('structural.tif',)
        assert structural.shape == (5, 4, 6)
        np.testing.assert_array_equal(structural[..., 3:], movie[..., 1])
        np.testing.assert_allclose(mapping['structural_mean'](), structural.mean(axis=0))


# ------ clicking on and zooming to components ------ #

class TestClickToSelect:
    """_cache_contour_coms and _euclidean map clicks on the image to the nearest piece of a contour"""

    @pytest.fixture
    def contours(self) -> list[np.ndarray]:
        # component 0 has pieces at x=2 and x=30 (mean x=16); component 1 is at x=20
        return [caiman_style_contour(square_ring(2., 5.), square_ring(30., 5.)),
                caiman_style_contour(square_ring(20., 5.)),
                np.full((2, 2), np.nan)]  # component without pixels (as from get_contours_per_plane)

    @staticmethod
    def click(container: cv.CNMFVizWideContainer, x: float, y: float, source_loc: str = 'image') -> int:
        select = Recorder()
        container.set_component_index = select
        event = SimpleNamespace(pick_info={'index': (x, y)})
        container._euclidean(SimpleNamespace(loc=source_loc), None, event, None)
        (selected,) = select.args
        return int(selected)

    @pytest.mark.filterwarnings('ignore:Mean of empty slice:RuntimeWarning')
    def test_click_selects_nearest_piece(self, contours: list[np.ndarray]):
        container = bare_container(_separate_planes=False)
        container._cache_contour_coms(contours)
        assert self.click(container, 28, 5) == 0  # nearer to component 0's second piece than to component 1
        assert self.click(container, 19, 6) == 1
        assert self.click(container, 3, 4) == 0

    @pytest.mark.filterwarnings('ignore:Mean of empty slice:RuntimeWarning')
    def test_click_in_plane_converted_to_wide_coordinates(self, contours: list[np.ndarray]):
        container = bare_container(_separate_planes=True, _plane_width=10, _image_graphic_plane={'plane1': 1})
        container._cache_contour_coms(contours)
        assert self.click(container, 8, 5, source_loc='plane1') == 1  # x = 18 in the wide image
        assert self.click(container, 8, 5, source_loc='plane0') == 0  # unknown graphic -> plane 0, x = 8


class FakeCamera:
    def __init__(self):
        self.show_object = Recorder()


class TestZoomIntoComponent:
    @pytest.fixture
    def container(self) -> cv.CNMFVizWideContainer:
        """2 planes, offset (5, -2) for plane 1. Component 0 is in both planes, component 1 is empty"""
        empty = np.full((2, 2), np.nan)
        contours_per_plane = [
            [caiman_style_contour(square_ring(2., 2.)), empty],
            [caiman_style_contour(square_ring(3., 5.)), empty],
        ]
        subplots = [SimpleNamespace(camera=FakeCamera()) for _ in range(4)]
        return bare_container(
            _separate_planes=True, _contours_per_plane=contours_per_plane,
            _plane_offsets=np.array([[0., 0.], [5., -2.]]), _image_widget=SimpleNamespace(gridplot=subplots),
            zoom_components_scale=SimpleNamespace(value=1.5))

    def test_all_subplots_centered_on_bounding_box_across_planes(self, container: cv.CNMFVizWideContainer):
        container._zoom_into_component(0)
        # plane 0 contour spans x 1-3, y 1-3; plane 1 contour + offset spans x 7-9, y 2-4
        center = (5., 2.5)
        radius = np.linalg.norm([8., 3.]) / 2
        for subplot in container._image_widget.gridplot:
            (sphere,), kwargs = subplot.camera.show_object.calls[0]
            np.testing.assert_allclose(sphere, (*center, 0., radius))
            assert kwargs == {'scale': 1.5}

    def test_component_without_contours_ignored(self, container: cv.CNMFVizWideContainer):
        container._zoom_into_component(1)
        assert all(subplot.camera.show_object.calls == [] for subplot in container._image_widget.gridplot)

    def test_single_axes_uses_base_class(self, monkeypatch: pytest.MonkeyPatch):
        base_zoom = Recorder()
        monkeypatch.setattr(cv.CNMFVizContainer, '_zoom_into_component', base_zoom)
        bare_container(_separate_planes=False)._zoom_into_component(3)
        assert base_zoom.args[-1] == 3


# ------ fake fastplotlib subplots ------ #

class FakeGraphic:
    def __init__(self, loc: str = ''):
        self.loc = loc
        self.position_x = 0.
        self.position_y = 0.


class FakeSubplot(UserDict):
    """Subplot whose graphics are looked up by name"""
    def __init__(self, position: tuple[int, int] = (0, 0), **graphics):
        super().__init__(graphics)
        self.position = position


class FakeGrid:
    def __init__(self, subplots: list, shape: tuple[int, int]):
        self.subplots = subplots
        self.shape = shape

    def __iter__(self):
        return iter(self.subplots)

    def __getitem__(self, pos: tuple[int, int]):
        return self.subplots[pos[0] * self.shape[1] + pos[1]]


def test_apply_plane_offsets():
    subplots = [FakeSubplot(image_widget_managed=FakeGraphic(), contours=FakeGraphic()) for _ in range(3)]
    subplots.append(FakeSubplot(image_widget_managed=FakeGraphic()))  # no contours yet
    container = bare_container(n_planes=2, _plane_offsets=np.array([[1., 2.], [3., 4.]]),
                               _image_widget=SimpleNamespace(gridplot=FakeGrid(subplots, (2, 2))))
    container._apply_plane_offsets()
    for i, subplot in enumerate(subplots):
        expected = [(1., 2.), (3., 4.)][i % 2]
        for graphic in subplot.values():
            assert (graphic.position_x, graphic.position_y) == expected


class FakeImageGraphic(FakeGraphic):
    def __init__(self, loc: str):
        super().__init__(loc)
        self.registered_callbacks = ['old link']
        self.link = Recorder()


class FakeContourSubplot(FakeSubplot):
    def __init__(self, loc: str):
        super().__init__(image_widget_managed=FakeImageGraphic(loc), contours='contours from base class')
        self.deleted: list = []

    def delete_graphic(self, graphic):
        self.deleted.append(graphic)
        del self['contours']

    def add_line_collection(self, data, colors, name):
        self[name] = SimpleNamespace(data=data, colors=colors)
        return self[name]


def test_set_separate_plane_contours():
    """Subplot i shows plane i % n_planes (same layout as the frame_apply crop functions)"""
    subplots = [FakeContourSubplot(f'graphic{i}') for i in range(4)]
    container = bare_container(n_planes=2, _contour_graphics=[], _image_graphic_plane={}, _random_colors='colors',
                               _image_widget=SimpleNamespace(gridplot=FakeGrid(subplots, (2, 2))))
    contours_per_plane: list[list[np.ndarray]] = [['plane0 contours'], ['plane1 contours']]  # type: ignore
    container._set_separate_plane_contours(contours_per_plane)

    assert container._image_graphic_plane == {'graphic0': 0, 'graphic1': 1, 'graphic2': 0, 'graphic3': 1}
    assert container._contours_per_plane is contours_per_plane
    for i, subplot in enumerate(subplots):
        assert container._contour_graphics[i] is subplot['contours']
        image = subplot['image_widget_managed']
        if i % 2 == 0:
            assert subplot['contours'] == 'contours from base class'
            assert image.link.calls == []
        else:
            assert subplot.deleted == ['contours from base class']
            assert subplot['contours'].data == ['plane1 contours']
            assert image.registered_callbacks == []
            (event_type,), kwargs = image.link.calls[0]
            assert event_type == 'click'
            assert kwargs['target'] is subplot['contours']
            assert kwargs['callback'] == container._euclidean


# ------ shared histogram LUTs and column widths in separate planes mode ------ #

class FakeArea:
    """Subplot or dock with a rectangle in a canvas of the given width"""
    def __init__(self, rect: list[float] | None, canvas_width: float):
        self._rect = rect
        self.renderer = SimpleNamespace(logical_size=(canvas_width, 300.))
        self.n_viewport_updates = 0

    def get_rect(self, *_args):
        return None if self._rect is None else list(self._rect)

    def set_viewport_rect(self):
        self.n_viewport_updates += 1


class FakeDock(FakeArea, dict):
    def __init__(self, size: float, rect: list[float] | None, canvas_width: float, **graphics):
        FakeArea.__init__(self, rect, canvas_width)
        dict.__init__(self, graphics)
        self.size = size


class FakeAreaSubplot(FakeArea):
    def __init__(self, col: int, rect: list[float], right_dock: FakeDock, canvas_width: float):
        super().__init__(rect, canvas_width)
        self.position = (0, col)
        self.docks = {'right': right_dock}


def test_equalize_plane_widths():
    """
    1 row with 2 images x 2 planes (4 columns) in a 1000 px canvas, where the last plane of each image has a
    100 px LUT dock. Original columns are 250 px wide; image areas should all become 200 px wide.
    """
    canvas = 1000.
    subplots = []
    for col in range(4):
        x0 = col * 250.
        if col % 2 == 1:  # LUT shown
            dock = FakeDock(100., [x0 + 150., 0., 100., 300.], canvas)
            rect = [x0, 0., 150., 300.]
        else:  # LUT hidden
            dock = FakeDock(0., None, canvas)
            rect = [x0, 0., 250., 300.]
        subplots.append(FakeAreaSubplot(col, rect, dock, canvas))
    container = bare_container(n_planes=2, _image_widget=SimpleNamespace(gridplot=FakeGrid(subplots, (1, 4))))

    container._equalize_plane_widths()

    image_rects = [subplot.get_rect()[[0, 2]].tolist() for subplot in subplots]
    assert image_rects == [[0., 200.], [200., 200.], [500., 200.], [700., 200.]]
    assert subplots[1].docks['right'].get_rect()[[0, 2]].tolist() == [400., 100.]
    assert subplots[3].docks['right'].get_rect()[[0, 2]].tolist() == [900., 100.]
    assert subplots[0].docks['right'].get_rect() is None
    assert all(sp.n_viewport_updates == 1 and sp.docks['right'].n_viewport_updates == 1 for sp in subplots)


class FakeLUT:
    def __init__(self, vmin: float, vmax: float):
        self.vmin = vmin
        self.vmax = vmax
        self.linear_region = SimpleNamespace(selection=SimpleNamespace(add_event_handler=Recorder()))


def test_setup_shared_luts():
    """Only the last plane of each image keeps a visible LUT, and the other planes follow its vmin/vmax"""
    luts = [FakeLUT(0., 1.), FakeLUT(2., 3.), FakeLUT(4., 5.)]
    subplots = [SimpleNamespace(docks={'right': FakeDock(50., None, 1000., histogram_lut=lut)}) for lut in luts]
    # second image has no histogram widget
    subplots += [SimpleNamespace(docks={'right': FakeDock(0., None, 1000.)}) for _ in range(3)]
    container = bare_container(n_planes=3, _image_data_options=['a', 'b'], _lut_sync_groups=[],
                               _image_widget=SimpleNamespace(gridplot=subplots))
    equalize = Recorder()
    container._equalize_plane_widths = equalize

    container._setup_shared_luts()

    assert container._lut_sync_groups == [(luts[2], [luts[0], luts[1]])]
    assert [sp.docks['right'].size for sp in subplots[:3]] == [0, 0, 50.]
    assert [(lut.vmin, lut.vmax) for lut in luts] == [(4., 5.)] * 3
    assert len(equalize.calls) == 1

    # dragging the shown LUT updates the hidden ones
    (handler,), _ = luts[2].linear_region.selection.add_event_handler.calls[0]
    luts[2].vmin, luts[2].vmax = -1., 0.5
    handler('event')
    assert [(lut.vmin, lut.vmax) for lut in luts[:2]] == [(-1., 0.5)] * 2


# ------ contour colors and visibility ------ #

class FakeContours:
    """Stands in for a fastplotlib LineCollection: contours[idx].colors[:, -1] = alpha sets the alpha of those lines"""
    def __init__(self, n: int):
        self.rgba = np.zeros((n, 4))

    def __len__(self) -> int:
        return len(self.rgba)

    def __getitem__(self, idx):
        rgba = self.rgba

        class Colors:
            def __setitem__(self, key, value):
                selected = rgba[idx]
                selected[key] = value
                rgba[idx] = selected

        return SimpleNamespace(colors=Colors())

    @property
    def alpha(self) -> np.ndarray:
        return self.rgba[:, -1]


class TestMetricRangeVisibility:
    @pytest.fixture
    def cnmf_obj(self) -> SimpleNamespace:
        return SimpleNamespace(estimates=SimpleNamespace(
            snr=MetricInfo('SNR', np.array([0.5, 1., 6., 5., np.nan]), 'min_SNR', 'SNR_lowest'),
            spatial_corr=MetricInfo('r', np.array([0.9, 0.9, 0.9, 0.1, 0.9]), 'rval_thr', 'rval_lowest'),
            cnn_score=MetricInfo('CNN', None, 'min_cnn_thr', 'cnn_lowest')))

    @staticmethod
    def container_with(*criteria: cv.VisibleRangeCriterion, visible='metric range') -> cv.CNMFVizWideContainer:
        return bare_container(_radio_visible_components=SimpleNamespace(value=visible),
                              _spinbox_alpha_invisible_contours=SimpleNamespace(value=0.2),
                              _visible_range_criteria=list(criteria))

    def test_all_criteria_must_hold(self, cnmf_obj: SimpleNamespace):
        container = self.container_with(cv.VisibleRangeCriterion('snr', 1., 5.),
                                        cv.VisibleRangeCriterion('spatial_corr', 0.5, 1.))
        contours = FakeContours(5)
        container._set_component_visibility(contours, cnmf_obj)  # type: ignore
        # bounds are inclusive; NaN is out of range
        np.testing.assert_array_equal(contours.alpha, [0.2, 1., 0.2, 0.2, 0.2])

    def test_metric_without_values_ignored(self, cnmf_obj: SimpleNamespace):
        container = self.container_with(cv.VisibleRangeCriterion('cnn_score', 0.5, 1.))
        contours = FakeContours(5)
        container._set_component_visibility(contours, cnmf_obj)  # type: ignore
        np.testing.assert_array_equal(contours.alpha, 1.)

    def test_no_criteria_shows_all(self, cnmf_obj: SimpleNamespace):
        contours = FakeContours(5)
        self.container_with()._set_component_visibility(contours, cnmf_obj)  # type: ignore
        np.testing.assert_array_equal(contours.alpha, 1.)

    def test_other_modes_use_base_class(self, cnmf_obj: SimpleNamespace, monkeypatch: pytest.MonkeyPatch):
        base = Recorder()
        monkeypatch.setattr(cv.CNMFVizContainer, '_set_component_visibility', base)
        contours = FakeContours(5)
        self.container_with(visible='accepted')._set_component_visibility(contours, cnmf_obj)  # type: ignore
        assert base.args[-2:] == (contours, cnmf_obj)

    def test_add_and_remove_criteria(self):
        update = Recorder()
        add_button = Button()
        container = bare_container(_visible_range_criteria=[], _criteria_list=VBox(), _add_criterion_button=add_button,
                                   _set_component_visibility_allplots=update)
        container.add_visible_range_criterion('spatial_corr', 0.1, 0.9)
        container.add_visible_range_criterion()
        first, second = container._visible_range_criteria
        assert (first.metric, first.lower, first.upper) == ('spatial_corr', 0.1, 0.9)
        assert (second.metric, second.lower, second.upper) == ('snr', 0., 1.)
        rows = container._criteria_list.children
        assert len(rows) == 3 and rows[-1] is add_button
        assert rows[0].children[0] is first.metric_wgt
        n_updates = len(update.calls)

        first.lower_wgt.value = 0.3  # changing a criterion updates visibility
        assert len(update.calls) == n_updates + 1

        first.remove_button.click()
        assert container._visible_range_criteria == [second]
        assert len(container._criteria_list.children) == 2
        assert len(update.calls) == n_updates + 2

    def test_visibility_widgets_bypass_color_update(self, monkeypatch: pytest.MonkeyPatch):
        base = Recorder()
        monkeypatch.setattr(cv.CNMFVizContainer, '_ipywidget_set_component_colors', base)
        visibility = Recorder()
        radio, spinbox, other = object(), object(), object()
        container = bare_container(_radio_visible_components=radio, _spinbox_alpha_invisible_contours=spinbox,
                                   _set_component_visibility_allplots=visibility)
        container._ipywidget_set_component_colors({'owner': radio})
        container._ipywidget_set_component_colors({'owner': spinbox})
        assert base.calls == []
        assert len(visibility.calls) == 2
        container._ipywidget_set_component_colors({'owner': other})
        assert len(base.calls) == 1


class FakeLineCollection:
    """Records the colormap settings of a fastplotlib LineCollection"""
    def __init__(self, n: int):
        self.n = n
        self.cmap = None
        self.cmap_values = None

    def __len__(self) -> int:
        return self.n


class TestSetComponentColors:
    @pytest.fixture
    def base_colors(self, monkeypatch: pytest.MonkeyPatch) -> Recorder:
        rec = Recorder()
        monkeypatch.setattr(cv.CNMFVizContainer, 'set_component_colors', rec)
        return rec

    @pytest.mark.parametrize('metric, attr', [('snr_comps', 'SNR_comp'), ('r_values', 'r_values'),
                                              ('cnn_preds', 'cnn_preds')])
    def test_nonfinite_values_replaced(self, base_colors: Recorder, metric: str, attr: str):
        values = np.array([1., np.nan, np.inf, 3., -np.inf])
        container = bare_container(_cnmf_obj=SimpleNamespace(estimates=SimpleNamespace(**{attr: values})))
        container.set_component_colors(metric, 'viridis')
        classifier, cmap = base_colors.args
        np.testing.assert_array_equal(classifier, [1., 1., 3., 3., 1.])
        assert cmap == 'viridis'
        assert np.isnan(values[1])  # estimates not modified

    def test_log_snr(self, base_colors: Recorder):
        snr = np.array([0.1, 10., np.inf, 0., -1., np.nan])
        container = bare_container(_cnmf_obj=SimpleNamespace(estimates=SimpleNamespace(SNR_comp=snr)))
        container.set_component_colors('snr_comps_log')
        # inf -> max finite (10), NaN -> min finite (-1), then values <= 0 -> min positive (0.1)
        np.testing.assert_allclose(base_colors.args[0], [-1., 1., 1., -1., -1., -1.])

    def test_other_options_passed_through(self, base_colors: Recorder):
        bare_container().set_component_colors('random', 'jet')
        assert base_colors.args == ('random', 'jet')

    def test_auto_manual_classes(self, plain_cnmf_ext):
        """Paired colormap indices: 0 = auto accept, 4 = auto reject, 1 = manual accept, 5 = manual reject"""
        est = SimpleNamespace(idx_components_bad_eval=np.array([1, 3, 4]), accepted_list=np.array([3]),
                              rejected_list=np.array([0]))
        subplots = [FakeSubplot(contours=FakeLineCollection(6)) for _ in range(2)]
        visibility = Recorder()
        container = bare_container(_cnmf_obj=SimpleNamespace(estimates=est), _set_component_visibility=visibility,
                                   _image_widget=SimpleNamespace(gridplot=FakeGrid(subplots, (2, 1))))
        container.set_component_colors('auto_manual')
        for subplot in subplots:
            np.testing.assert_array_equal(subplot['contours'].cmap_values, [5, 4, 0, 1, 4, 0])
            assert subplot['contours'].cmap == 'Paired'
        assert [call[0][0] for call in visibility.calls] == [sp['contours'] for sp in subplots]


# ------ responding to new data and component selection ------ #

class TestSetData:
    @pytest.fixture
    def container(self, monkeypatch: pytest.MonkeyPatch, plain_cnmf_ext) -> cv.CNMFVizWideContainer:
        monkeypatch.setattr(cv.CNMFVizContainer, '_set_data', lambda self, data_arrays: None)
        return bare_container(
            _separate_planes=False,
            _eval_controller=SimpleNamespace(use_cnn_checkbox=Checkbox(disabled=True)),
            _manual_curation_controller=SimpleNamespace(set_data_from_cnmf=Recorder()),
            _dropdown_contour_colors=Dropdown(options=('auto_manual', 'random', 'snr_comps')))

    @staticmethod
    def set_cnmf(container: cv.CNMFVizWideContainer, snr: list[float], marked) -> dict:
        container._cnmf_obj = SimpleNamespace(estimates=SimpleNamespace(  # type: ignore  # fake CNMF
            idx_components_marked=marked, SNR_comp=np.array(snr)))
        data = {'contours_wide': ([square_ring(2., 2.), square_ring(10., 2.)], [])}
        container._set_data(data)
        return data

    def test_options_depend_on_data(self, container: cv.CNMFVizWideContainer):
        self.set_cnmf(container, snr=[0.5, 3.], marked=np.array([1]))
        assert container._dropdown_contour_colors.options == (
            'auto_manual', 'random', 'snr_comps', 'marked', 'snr_comps_log')

        self.set_cnmf(container, snr=[-0.5, 3.], marked=None)
        assert container._dropdown_contour_colors.options == ('auto_manual', 'random', 'snr_comps')

    def test_updates_controls_and_click_targets(self, container: cv.CNMFVizWideContainer):
        self.set_cnmf(container, snr=[0.5, 3.], marked=None)
        assert not container._eval_controller.use_cnn_checkbox.disabled
        assert cast(Recorder, container._manual_curation_controller.set_data_from_cnmf).args == (container._cnmf_obj,)
        assert container._contour_rois.tolist() == [0, 1]


class TestComponentSelection:
    @pytest.fixture
    def container(self, monkeypatch: pytest.MonkeyPatch) -> cv.CNMFVizWideContainer:
        monkeypatch.setattr(cv.CNMFVizContainer, 'set_component_index', Recorder())
        return bare_container(_metric_stream=cv.MetricStream())

    def test_index_sent_to_histograms(self, container: cv.CNMFVizWideContainer):
        container.set_component_index(np.int64(3))
        assert container._metric_stream.cell_id == 3

    def test_heatmap_selection(self, container: cv.CNMFVizWideContainer):
        container.set_component_index(SimpleNamespace(pick_info={'pygfx_event': 'click', 'selected_index': 4}))
        assert container._metric_stream.cell_id == 4

    def test_heatmap_moved_by_other_event_ignored(self, container: cv.CNMFVizWideContainer):
        container.set_component_index(SimpleNamespace(pick_info={'pygfx_event': None, 'selected_index': 4}))
        assert container._metric_stream.cell_id == 0

    @pytest.mark.parametrize('key, expected', [('a', [True]), ('r', [False]), ('x', [])])
    def test_keyboard_shortcuts_use_manual_curation(self, key: str, expected: list[bool]):
        add_cell = Recorder()
        container = bare_container(_manual_curation_controller=SimpleNamespace(_add_cell=add_cell))
        container._manual_toggle_component(SimpleNamespace(key=key))
        container._manual_toggle_component(SimpleNamespace())  # event without a key
        assert [kwargs['b_accept'] for _, kwargs in add_cell.calls] == expected


class TestDffPlot:
    @pytest.fixture
    def make_plot(self, plain_cnmf_ext):
        def make(F_dff, F_dff_denoised) -> hv.Overlay:
            container = bare_container(
                _metric_stream=cv.MetricStream(),
                _cnmf_obj=SimpleNamespace(estimates=SimpleNamespace(F_dff=F_dff, F_dff_denoised=F_dff_denoised)))
            dmap = container.make_dff_plot()
            return dmap.callback.callable(cell_id=1)
        return make

    def test_raw_and_denoised_traces_of_current_cell(self, make_plot):
        F_dff = np.arange(12.).reshape(3, 4)
        overlay = make_plot(F_dff, -F_dff)
        raw, denoised = overlay
        np.testing.assert_array_equal(raw.dimension_values(1), F_dff[1])
        np.testing.assert_array_equal(denoised.dimension_values(1), -F_dff[1])
        assert (raw.label, denoised.label) == ('raw', 'denoised')

    def test_only_raw(self, make_plot):
        (raw,) = make_plot(np.ones((3, 4)), None)
        assert isinstance(raw, hv.Curve)

    def test_no_dff(self, make_plot):
        (text,) = make_plot(None, None)
        assert isinstance(text, hv.Text)
