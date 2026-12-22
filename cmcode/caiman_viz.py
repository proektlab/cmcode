from functools import partial
import logging
import math
import os
import sys
import time
from typing import Optional, Union, cast, Literal, Any
from collections.abc import Callable, Sequence, Mapping
from copy import deepcopy

from bokeh.document import Document
from bokeh.layouts import column
from bokeh.models import Model, Plot, Column, Row
from bokeh.themes import built_in_themes

import fastplotlib as fpl
from fastplotlib.layouts._frame._jupyter_output import JupyterOutputContext
import holoviews as hv
from holoviews.operation import Operation
from holoviews.operation.datashader import rasterize
from holoviews.streams import Stream, param
from IPython.display import display
from ipywidgets import (HBox, VBox, IntSlider, Label, Layout, Button, Image as ImageWidget, 
                        Output, SelectMultiple, HTML, CallbackDispatcher, FloatText, Dropdown)
import jupyter_bokeh as jbk
from matplotlib.axes import Axes
import matplotlib.style as mplstyle
import matplotlib.pyplot as plt
import numpy as np
import optype.numpy as onp
import pandas as pd
from pandas._libs.missing import NAType
import panel as pn
from pathlib import Path
from PIL import Image
from scipy import sparse
from sidecar import Sidecar

import caiman
from caiman.utils import sbx_utils
from caiman.utils.visualization import get_contours as caiman_get_contours
from caiman.source_extraction.cnmf import CNMF
from mesmerize_core import MCorrExtensions, CaimanSeriesExtensions  # noqa: F401
from mesmerize_viz._cnmf import CNMFVizContainer, CNMFDataFrameVizExtension, EvalController

import cmcode
from cmcode import caiman_analysis as cma, alignment, mcorr
from cmcode.cnmf_ext import CNMFExt, MetricInfo, clear_cnmf_cache
from cmcode.cmcustom import my_get_contours, my_plot_contours, compute_matching_performance
from cmcode.util.footprints import binarize_and_collapse_to_xy, map_footprints
from cmcode.util.image import remap_image, shift_image_location, make_merge, BorderSpec, preprocess_proj_for_seed
from cmcode.util.paths import get_processed_dir
from cmcode.util.sbx_data import average_raw_frames, find_sess_sbx_files
from cmcode.util.types import MaybeSparse, Array4D, Integral
from cmcode.util.scaled import ScaledDataFrame

pn.extension(theme='dark')
hv.extension('bokeh')

BokehPalette = Callable[[int], Sequence[str]]
preferred_bokeh_tools = ['pan', 'box_zoom', 'reset', 'save']


class ButtonWithFeedback(HBox):
    """a button that shows a loading indicator and check/X emoji to give feedback on progress of the callback"""
    loading_gif_path = Path(next(iter(cmcode.__path__))).parent / 'assets' / 'loading.gif'

    def __init__(self, button_text: str):
        self.button = Button(description=button_text)
        self.feedback = Output()
        super().__init__([self.button, self.feedback])

        with open(self.loading_gif_path, 'rb') as loading_gif:
            loading_gif_data = loading_gif.read()
        self.loading = ImageWidget(value=loading_gif_data, format='gif', layout=Layout(width='28px'))
        self.done = Label(value='\u2714', style={'color': 'green', 'font-size': '28px'})
        self.failed = HBox([
            Label(value='\u2716', style={'color': 'red', 'font-size': '28px'}),
            Label(value='See console for details')
        ])

        self.click_handlers = CallbackDispatcher()
        self.button.on_click(self.button_cb)

    def on_click(self, callback: Callable[[Any], None], remove=False):
        self.click_handlers.register_callback(callback, remove=remove)

    def button_cb(self, obj: Any) -> None:
        self.feedback.clear_output()
        with self.feedback:
            display(self.loading)

        for callback in self.click_handlers.callbacks:
            try:
                callback(obj)
            except Exception as e:
                # show X and directions to look at console
                print(e, file=sys.stderr)
                self.feedback.clear_output()
                with self.feedback:
                    display(self.failed)
                    break
        else:  # (if no break/error)
            self.feedback.clear_output()
            with self.feedback:
                display(self.done)
            time.sleep(5)  # wait long enough to be seen, then disappear so next press also gets feedback
            self.feedback.clear_output()


class ManualCurationController:
    def __init__(self):
        self._viz_container: Optional[CNMFVizContainer] = None

        self.accept_list: set[Integral] = set()
        self.reject_list: set[Integral] = set()

        self._add_accept = Button(description='Add')
        self._add_accept.on_click(lambda _: self._add_cell(True))
        self._remove_accept = Button(description='Remove')
        self._remove_accept.on_click(lambda _: self._remove_cell(True))
        self._add_reject = Button(description='Add')
        self._add_reject.on_click(lambda _: self._add_cell(False))
        self._remove_reject = Button(description='Remove')
        self._remove_reject.on_click(lambda _: self._remove_cell(False))

        self._accept_buttons = HBox([self._add_accept, self._remove_accept])
        self._accept_selector = SelectMultiple()
        self._accept_pane = VBox([Label('Accepted cells:'), self._accept_buttons, self._accept_selector])

        self._reject_buttons = HBox([self._add_reject, self._remove_reject])
        self._reject_selector = SelectMultiple()
        self._reject_pane = VBox([Label('Rejected cells:'), self._reject_buttons, self._reject_selector])

        self._save_button = ButtonWithFeedback('Save to disk')
        # add callback initially to say that save_eval callback is not set yet
        def dummy_cb(_):
            raise RuntimeError('Save callback has not been set yet')
        self._save_button.on_click(dummy_cb)

        self.widget = VBox([HBox([self._accept_pane, self._reject_pane]), self._save_button])

        # for callbacks
        self._handlers: list[Callable[[], None]] = [self.update_controls]
        self._block_handlers = True  # wait until set_data is first called to enable

    def set_viz(self, viz: CNMFVizContainer):
        self._viz_container = viz
        # use the same callbacks as the eval save button for the manual curation save button
        self._save_button.click_handlers = viz._eval_controller.button_save_eval._click_handlers

    def set_data_from_cnmf(self, cnmf_obj: CNMFExt):
        """Grap accepted/rejected lists from CNMF object (e.g. after selecting a new run)"""
        self._block_handlers = True
        est = cnmf_obj.estimates
        if est.idx_components_eval is None or est.idx_components_bad_eval is None:
            raise RuntimeError('Eval must have been run')

        self.accept_list = set(est.accepted_list)
        self.reject_list = set(est.rejected_list)
        
        self.update_controls()        
        self._block_handlers = False
    
    def update_controls(self):
        for (cell_list, selector) in zip([self.accept_list, self.reject_list],
                                         [self._accept_selector, self._reject_selector]):
            # unselect any that are no longer in the list
            curr_selected = {int(cell) for cell in selector.value}
            selector.options = [str(cell) for cell in sorted(cell_list)]
            selector.value = [str(cell) for cell in curr_selected & cell_list]

    def apply_to_cnmf(self, cnmf_obj: CNMFExt):
        """Update idx_components and idx_components_bad in CNMF object"""
        est = cnmf_obj.estimates
        est.accepted_list = np.array(list(self.accept_list), dtype=int)
        est.rejected_list = np.array(list(self.reject_list), dtype=int)

    def get_data(self) -> dict[str, set[Integral]]:
        return {'accept': self.accept_list, 'reject': self.reject_list}
    
    def add_handler(self, func: Callable[[], None]):
        """Add a callback function for accept and reject lists changing"""
        self._handlers.append(func)
    
    def remove_handler(self, func: Callable[[], None]):
        self._handlers.remove(func)
    
    def clear_handlers(self):
        self._handlers = [self.update_controls]

    def _add_cell(self, b_accept: bool):
        """Add button callback"""
        if self._viz_container is None:
            raise RuntimeError('Cannot add cell until fully initialized')

        cell_list = self.accept_list if b_accept else self.reject_list
        other_list = self.reject_list if b_accept else self.accept_list
        curr_cell = self._viz_container.component_index
        if curr_cell in cell_list:
            # don't need to do anything
            return
        
        if curr_cell in other_list:
            # cell can only be in one list at a time
            self._remove_cell(not b_accept, {curr_cell})

        cell_list.add(curr_cell)
        self._call_handlers()

    def _remove_cell(self, b_accept: bool, which_cells: Optional[set[int]] = None):
        """Remove button callback"""
        cell_list = self.accept_list if b_accept else self.reject_list
        if which_cells is None:
            selector = self._accept_selector if b_accept else self._reject_selector
            which_cells = {int(cell) for cell in selector.value}
        if not which_cells and self._viz_container is not None:
            # default to currently selected cell
            which_cells = {self._viz_container.component_index}

        cell_list -= which_cells
        self._call_handlers()
    
    def _call_handlers(self):
        if self._block_handlers:
            return

        for handler in self._handlers:
            handler()


class MetricStream(Stream):
    cell_id = param.Integer(default=0, doc='Current cell/component')
    curr_row = param.Integer(default=0, doc='Current CNMF run')
    use_cnn = param.Boolean(default=True, doc='Whether to use the CNN metric')
    min_SNR = param.Number(default=0, doc='Accept threshold for SNR')
    SNR_lowest = param.Number(default=0, doc='Minimum threshold for SNR')
    rval_thr = param.Number(default=0, doc='Accept threshold for spatial correlation')
    rval_lowest = param.Number(default=0, doc='Minimum threshold for spatial correlation')
    min_cnn_thr = param.Number(default=0, doc='Accept threshold for CNN')
    cnn_lowest = param.Number(default=0, doc='Minimum threshold for CNN')


class MetricHistogram:
    """Plots a histogram showing the values of one of the evaluation metrics that updates to show the value at the current cell"""

    def __init__(self, name: str, container: 'CNMFVizWideContainer', n_bins: int = 40):
        self.name = name
        self.container = container
        self.n_bins = n_bins
        self.histcounts: dict[int, tuple[Optional[np.ndarray], Optional[np.ndarray]]] = {}

    def get_histogram(self, stream: MetricStream) -> hv.DynamicMap:
        return hv.DynamicMap(self._build_histogram, streams=[stream]).opts(hv.opts.Histogram(framewise=True))

    def _build_histogram(self, curr_row: int, cell_id: int, use_cnn: bool, **float_metrics: float) -> hv.Overlay:
        """Make histogram. Takes parameters from a MetricStream."""
        is_cnn = self.name == 'cnn_score'
        metric_info: MetricInfo = getattr(self.container._cnmf_obj_ext.estimates, self.name)
        if curr_row not in self.histcounts or (is_cnn and use_cnn and self.histcounts[curr_row][0] is None):
            # add row to histcounts
            if metric_info.vals is None or len(metric_info.vals) == 0:
                self.histcounts[curr_row] = (None, None)
            else:
                self.histcounts[curr_row] = np.histogram(metric_info.vals[np.isfinite(metric_info.vals)], self.n_bins)
            
        # gather information
        min_thresh = float_metrics[metric_info.min_thresh_name]
        accept_thresh = float_metrics[metric_info.accept_thresh_name]
        enabled = not is_cnn or use_cnn
        title = metric_info.name
        freqs, edges = self.histcounts[curr_row]
        if edges is None or freqs is None:
            edges = np.array([min_thresh - 1, accept_thresh + 1])
            freqs = np.array([0])

        # make the histogram
        if enabled:
            fill_color = hv.dim(title).bin(
                bins=[edges[0], min_thresh, accept_thresh, edges[-1]],
                labels=['red', 'yellow', 'green'])
            assert metric_info.vals is not None
            cell_val = metric_info.vals[cell_id]
        else:
            fill_color = 'gray'
            cell_val = 0

        histogram = hv.Histogram((edges, freqs), kdims=[title], vdims=['# of ROIs']).opts(
            title=title, fill_color=fill_color)
        min_line = hv.VLine(min_thresh).opts(color='red' if enabled else 'gray', line_dash='dashed')
        max_line = hv.VLine(accept_thresh).opts(color='green' if enabled else 'gray', line_dash='dashed')
        cell_line = hv.VLine(np.clip(cell_val, edges[0], edges[-1])).opts(color='white', line_width=4)
        return (histogram * min_line * max_line * cell_line).opts(  
                width=300, xlim=(edges[0], edges[-1]), ylim=(0, np.max(freqs) * 1.1 + 1), active_tools=[])


def get_coms_of_disconnected_coords(coords: np.ndarray, dist_thresh=0.) -> list[np.ndarray]:
    """
    Get approximate centers of mass from disconnected components of contour coordinates.
    If dist_thresh > 0, only includes a COM if it is at least that distance (in pixels) from
    all other COMs.
    """
    nonnan_rows = np.flatnonzero(~np.any(np.isnan(coords), axis=1))
    split_inds = nonnan_rows[1:][nonnan_rows[1:] - nonnan_rows[:-1] != 1]  # inds past component boundary
    connected_comps = np.split(coords, split_inds, axis=0)
    coms: list[np.ndarray] = []
    
    for comp in connected_comps:
        com = np.nanmean(comp, axis=0)
        if dist_thresh > 0:
            dists = [np.linalg.norm(com - other) for other in coms]
            if any(d < dist_thresh for d in dists):
                continue
        coms.append(com)
    return coms


def my_set_limits(self: EvalController, cnmf_obj: CNMF):
    """Method to patch EvalController.set_limits, in this case to avoid infinite limits"""
    self._block_handlers = True
    for metric in self._float_metrics:
        metric_array = getattr(cnmf_obj.estimates, self._metric_array_mapping[metric])
        metric_array = np.asarray(metric_array)[np.isfinite(metric_array)]
        if len(metric_array) == 0:  # for example, cnn_preds is an empty array for CNMFE
            for ui_element in ["slider", "spinbox"]:
                self._widgets[metric][ui_element].disabled = True
        else:
            min_val = metric_array.min()
            max_val = metric_array.max()

            for ui_element in ["slider", "spinbox"]:
                widget = self._widgets[metric][ui_element]
                widget.disabled = False
                # allow 100 steps
                widget.step = np.ptp(metric_array) / 100

                # set order depending on current min and max
                if min_val <= widget.max:
                    widget.min = min_val
                    widget.max = max_val
                else:
                    assert max_val >= widget.min, 'should be guaranteed: max_val >= min_val > widget.max >= widget.min'
                    widget.max = max_val
                    widget.min = min_val

                widget.value = cnmf_obj.params.get_group("quality")[metric]

    if len(cnmf_obj.estimates.cnn_preds) == 0:  # type: ignore
        # cnn_preds is not present, force use_cnn = False, disable the UI
        self.use_cnn_checkbox.value = False
        self.use_cnn_checkbox.disabled = True
    else:
        # cnn_preds is a real array, allow it to be settable
        self.use_cnn_checkbox.disabled = False
        self.use_cnn_checkbox.value = cnmf_obj.params.get_group("quality")["use_cnn"]

    self._block_handlers = False


def bokeh_apply_dark_background(root_model: Model, bg_color='#15191c'):
    """
    Walk all Bokeh models and apply dark background to layouts and plots.
    Claude thinks this is the way to do it...
    default color is the background for dark_minimal
    """
    for model in root_model.references():
        # Plot covers HoloViews-generated figures
        if isinstance(model, Plot):
            model.background_fill_color = bg_color
            model.border_fill_color = bg_color
        elif isinstance(model, (Column, Row)):
            if hasattr(model, 'background'):
                model.background = bg_color
            elif hasattr(model, 'styles'):
                model.styles = {**model.styles, 'background-color': bg_color}


def _crop_plane(frame: np.ndarray, plane: int, n_planes: int,
                pre_apply: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> np.ndarray:
    """
    Crop a frame consisting of planes concatenated along X (last axis) to just the given plane.
    If pre_apply is given, it is applied to the full frame before cropping.
    """
    if pre_apply is not None:
        frame = pre_apply(frame)
    width = frame.shape[-1] // n_planes
    return frame[..., plane * width:(plane + 1) * width]


def normalize_plane_offsets(plane_offsets: Union[pd.DataFrame, np.ndarray, Sequence[Sequence[float]], None],
                            n_planes: int) -> np.ndarray:
    """
    Convert plane offsets (shifts to apply to each plane's image, as returned by
    MCResult.get_min_rigid_shifts_to_align) to an (n_planes, 2) array in (x, y) order.
    Accepts a DataFrame with 'y' and 'x' columns, or an array-like of shape (n_planes, 2) in (y, x) order.
    None means no offsets (all zeros).
    """
    if plane_offsets is None:
        return np.zeros((n_planes, 2))

    if isinstance(plane_offsets, pd.DataFrame):
        offsets_yx = plane_offsets.loc[:, ['y', 'x']].to_numpy(dtype=float)
    else:
        offsets_yx = np.asarray(plane_offsets, dtype=float)

    if offsets_yx.shape != (n_planes, 2):
        raise ValueError(f'plane_offsets must have shape ({n_planes}, 2) (planes x [y, x]); got {offsets_yx.shape}')
    return offsets_yx[:, ::-1].copy()


def get_contours_per_plane(A, dims: tuple[int, int], n_planes: int) -> list[list[np.ndarray]]:
    """
    Get contours of each component separately for each plane, for 2D footprints where planes are
    concatenated along X (dims = (Y, n_planes * W), F-order).
    Returns a list (over planes) of lists (over components) of [x, y] coordinate arrays, in plane-local coordinates.
    Components with no pixels in a plane get an all-NaN placeholder, so each plane has one entry per component.
    """
    y_size, x_size_total = dims
    if x_size_total % n_planes != 0:
        raise ValueError(f'Width of image ({x_size_total}) is not divisible by number of planes ({n_planes})')
    plane_width = x_size_total // n_planes
    plane_npix = y_size * plane_width
    A = sparse.csc_matrix(A)

    contours_per_plane: list[list[np.ndarray]] = []
    for plane in range(n_planes):
        # in F-order, each plane is a contiguous block of pixels
        A_plane = A[plane * plane_npix:(plane + 1) * plane_npix, :]
        plane_contours = caiman_get_contours(A_plane, (y_size, plane_width), swap_dim=False)
        plane_coords = []
        for contour in plane_contours:
            coords = np.asarray(contour['coordinates'], dtype=float)
            if coords.ndim != 2 or not np.any(np.isfinite(coords)):
                coords = np.full((2, 2), np.nan)
            plane_coords.append(coords)
        contours_per_plane.append(plane_coords)
    return contours_per_plane


MetricName = Literal['snr', 'spatial_corr', 'cnn_score']

class VisibleRangeCriterion:
    """Entry in the list of visible range criteria"""
    def __init__(self, metric='snr', lower=0., upper=1.):
        self.metric_wgt = Dropdown(
            options=MetricName.__args__, value=metric, description="Metric range:", disabled=False, layout={'width': '200px'})
        self.lower_wgt = FloatText(value=lower, step=0.1, description="from", disabled=False, layout={'width': '200px'})
        self.upper_wgt = FloatText(value=upper, step=0.1, description="to", disabled=False, layout={'width': '200px'})
        self.remove_button = Button(icon='minus', disabled=False, style={'button_color': 'darkred'}, layout={'width': '30px'})

    @property
    def metric(self) -> str:
        return str(self.metric_wgt.value)
    
    @property
    def lower(self) -> float:
        return self.lower_wgt.value
    
    @property
    def upper(self) -> float:
        return self.upper_wgt.value

    @property
    def layout(self) -> HBox:
        return HBox([self.metric_wgt, self.lower_wgt, self.upper_wgt, self.remove_button])


class CNMFVizWideContainer(CNMFVizContainer):
    """
    Drop-in replacement for CNMFVizContainer that works better for wide images
    structural_tif_path: pass a path to structural movie tif to enable the following:
    - Marked/unmarked contour visibility and color modes
    - strucural_input and structural_mean image data options (background images)
    separate_axes_per_plane: if True and n_planes > 1, show each plane in its own subplot rather than
    concatenated along X. The grid shape (m, n) (default (n_images, 1)) becomes (m, n * n_planes), with the
    planes of each image in adjacent columns. Any frame_apply in image_widget_kwargs (keyed by image index)
    is applied to the full frame before cropping to each plane. Centering on a component centers all
    subplots on a box containing the component's contours in all planes.
    plane_offsets: only used with separate_axes_per_plane. Shifts that would be applied to each plane's image to
    align the planes (e.g. from MCResult.get_min_rigid_shifts_to_align): a DataFrame with 'y' and 'x' columns,
    or an array of shape (n_planes, 2) in (y, x) order. Each plane's image and contours are offset by these
    amounts, which is equivalent to shifting that plane's (synchronized) viewport by the negative of the shifts.
    """
    IMAGE_OPTIONS = CNMFVizContainer.IMAGE_OPTIONS + [
        'structural_input',
        'structural_mean',
        'corr',
        'mean_equalized',
        'max_equalized'
        ]
    
    def __init__(
        self,
        dataframe: pd.DataFrame,
        start_index: Optional[int] = None,
        temporal_data_option: Optional[str] = None,
        image_data_options: Optional[list[str]] = None,
        temporal_kwargs: Optional[dict] = None,
        reset_timepoint_on_change: bool = False,
        input_movie_kwargs: Optional[dict] = None,
        image_widget_kwargs: Optional[dict] = None,
        data_grid_kwargs: Optional[dict] = None,
        structural_tif_path: Optional[str] = None,
        n_planes: int = 1,
        hist_nbins: int = 40,
        separate_axes_per_plane: bool = False,
        plane_offsets: Union[pd.DataFrame, np.ndarray, Sequence[Sequence[float]], None] = None
        ):
        # enforce that the image grid is N x 1 (or N x n_planes if separating planes)
        # assumes that 4 images are plotted by default (true in 0.1.0)
        n_images = 4 if image_data_options is None else len(image_data_options)
        self.n_planes = n_planes
        self._separate_planes = separate_axes_per_plane and n_planes > 1

        # (x, y) offset of each plane's graphics, to align planes
        if plane_offsets is not None and not self._separate_planes:
            logging.warning('plane_offsets is ignored unless separate_axes_per_plane is True and n_planes > 1')
            plane_offsets = None
        self._plane_offsets = normalize_plane_offsets(plane_offsets, n_planes)

        # state for separate planes mode (set in _get_row_data/_set_data)
        self._plane_width = 0
        self._contours_per_plane: list[list[np.ndarray]] = []
        self._image_graphic_plane: dict[str, int] = {}  # maps image graphic loc (hex id of real graphic, same via proxy) to plane
        # (shown histogram LUT, hidden LUTs that follow it) for each image type
        self._lut_sync_groups: list[tuple[Any, list[Any]]] = []

        if image_widget_kwargs is None:
            image_widget_kwargs = {}
        else:
            image_widget_kwargs = deepcopy(image_widget_kwargs)  # avoid modifying caller's dict

        if 'grid_shape' not in image_widget_kwargs:  # still allow overriding
            image_widget_kwargs['grid_shape'] = (n_images, 1)

        if self._separate_planes:
            # expand each subplot into n_planes adjacent subplots (one per plane)
            grid_rows, grid_cols = image_widget_kwargs['grid_shape']
            image_widget_kwargs['grid_shape'] = (grid_rows, grid_cols * n_planes)

            # each subplot gets the full (wide) data and crops out its own plane.
            # since gridplot is filled row-major, the planes of image i are at data indices i * n_planes + plane.
            # A frame_apply that was passed in (keyed by image index) is applied before cropping.
            frame_apply_in: Union[Callable[[np.ndarray], np.ndarray], Mapping[int, Callable[[np.ndarray], np.ndarray]], None] = \
                image_widget_kwargs.get('frame_apply')
            user_frame_apply: Mapping[int, Callable[[np.ndarray], np.ndarray]]
            if frame_apply_in is None:
                user_frame_apply = {}
            elif isinstance(frame_apply_in, Mapping):
                user_frame_apply = frame_apply_in
            else:
                # same as ImageWidget's handling of a single callable
                user_frame_apply = {0: frame_apply_in}

            image_widget_kwargs['frame_apply'] = {
                i_image * n_planes + plane: partial(_crop_plane, plane=plane, n_planes=n_planes,
                                                    pre_apply=user_frame_apply.get(i_image))
                for i_image in range(n_images) for plane in range(n_planes)
            }

        if 'grid_plot_kwargs' not in image_widget_kwargs:
            image_widget_kwargs['grid_plot_kwargs'] = {}
            
        if 'size' not in image_widget_kwargs['grid_plot_kwargs']:
            image_widget_kwargs['grid_plot_kwargs']['size'] = (300 * n_planes, 450 * n_images)

        self.structural_tif_path = structural_tif_path

        self._manual_curation_controller = ManualCurationController()  # used in super().__init__ call

        # cache locations of contours in each subplot
        self._contour_coms = np.empty((0, 2))
        self._contour_rois = np.empty(0, dtype=int)

        super().__init__(
            dataframe, start_index=start_index, temporal_data_option=temporal_data_option,  # type: ignore
            image_data_options=image_data_options, temporal_kwargs=temporal_kwargs,  # type: ignore
            reset_timepoint_on_change=reset_timepoint_on_change, input_movie_kwargs=input_movie_kwargs,  # type: ignore
            image_widget_kwargs=image_widget_kwargs, data_grid_kwargs=data_grid_kwargs)  # type: ignore
        
        assert isinstance(self._cnmf_obj, CNMFExt), 'CNMF obj should be wrapped in CNMFExt here'

        self._manual_curation_controller.set_viz(self)

        # add callback to clear my CNMF cache
        self.on_save(lambda _: clear_cnmf_cache())

        # update eval controller to handle non-finite values correctly
        self._eval_controller.set_limits = partial(my_set_limits, self._eval_controller)

        # add manual accept/reject tab
        self._manual_curation_controller.set_data_from_cnmf(self._cnmf_obj)
        self._manual_curation_controller.add_handler(self._set_manual)

        self._tab_contours_eval.children += (self._manual_curation_controller.widget,)
        self._tab_contours_eval.titles = self._tab_contours_eval.titles[:2] + ('manual curation',)

        # reorganize top widget
        self._middle_widget = VBox(self._top_widget.children[1:])
        self._top_widget = self._top_widget.children[0]

        # histograms
        self._metric_stream = MetricStream(curr_row=self.current_row)
        self._eval_controller.add_handler(lambda data: self._metric_stream.event(**data))
        self._eval_controller._call_handlers(None)  # make sure stream is up to date before making histograms
        self._metric_histogram_objs, self._metric_histograms = self.metric_histograms(n_bins=hist_nbins)
        self._dff_plot = self.make_dff_plot()

        # trigger callback on CNN checkbox - I think this was not done originally by mistake
        self._eval_controller.use_cnn_checkbox.observe(self._eval_controller._call_handlers, 'value')

        # add "auto_manual" to contour colors dropdown and make default
        self._dropdown_contour_colors.options = ('auto_manual',) + self._dropdown_contour_colors.options
        self._dropdown_contour_colors.value = 'auto_manual'

        # this fixes the issue with dff plot not updating
        self._plots_doc = Document(theme=built_in_themes['dark_minimal'])
        dff_pane = pn.pane.HoloViews(self._dff_plot)
        hists_pane = pn.pane.HoloViews(self._metric_histograms)
        self._eval_plots = pn.Column(dff_pane, hists_pane).get_root(doc=self._plots_doc)
        # force the dark background on each model being rendered
        bokeh_apply_dark_background(self._eval_plots)

        # add contour visibility option based on a metric
        if "metric range" not in self._radio_visible_components.options:
            self._radio_visible_components.options += ("metric range",)
        
        self._criteria_list = VBox()
        self._add_criterion_button = Button(icon='plus', disabled=False, style={'button_color': 'green'}, layout={'width': '30px'})
        self._add_criterion_button.on_click(lambda _: self.add_visible_range_criterion())
        self._visible_range_criteria: list[VisibleRangeCriterion] = []

        self.add_visible_range_criterion()

        self._box_contour_controls.children = [
            self._dropdown_contour_colors, HBox([
                self._radio_visible_components, VBox([self._spinbox_alpha_invisible_contours, self._criteria_list])
            ])
        ]


    def add_visible_range_criterion(self, metric='snr', lower=0., upper=1.):
        """Add a new entry in the list of visible range criteria, for the "metric range" option"""
        crit = VisibleRangeCriterion(metric=metric, lower=lower, upper=upper)
        crit.metric_wgt.observe(self._set_component_visibility_allplots, "value")
        crit.lower_wgt.observe(self._set_component_visibility_allplots, "value")
        crit.upper_wgt.observe(self._set_component_visibility_allplots, "value")
        crit.remove_button.on_click(lambda _: self._remove_visible_range_criterion(crit))
        
        self._visible_range_criteria.append(crit)
        self._update_visible_range_criteria()


    def _remove_visible_range_criterion(self, criterion_row: VisibleRangeCriterion):
        """Delete an entry in the list of visible range criteria"""
        try:
            self._visible_range_criteria.remove(criterion_row)
        except ValueError:
            pass
        else:
            self._update_visible_range_criteria()


    def _update_visible_range_criteria(self):
        self._criteria_list.children = [crit.layout for crit in self._visible_range_criteria] + [self._add_criterion_button]
        self._set_component_visibility_allplots()


    @property
    def _cnmf_obj_ext(self) -> CNMFExt:
        # just to help the type checker, identical to _cnmf_obj 
        assert isinstance(self._cnmf_obj, CNMFExt), 'should always be wrapped in CNMFExt when loading'
        return self._cnmf_obj

    def show(self, sidecar: bool = False):
        if self.image_widget.gridplot.canvas.__class__.__name__ == "JupyterWgpuCanvas":
            # change default sizes so it lays out nicely
            self._plot_heatmap._starting_size = (400, 300)
            self._plot_temporal._starting_size = (800, 300)

            # put heatmap and temporal plots in a row at the top
            temporals = HBox([self._plot_heatmap.show(), self._plot_temporal.show()])
            self._widget = VBox([self._top_widget, temporals,
                                 HBox([self._image_widget.widget, jbk.BokehModel(self._eval_plots, combine_events=True)]),
                                 self._middle_widget, self._tab_contours_eval])
            if sidecar:
                self._sidecar = Sidecar()
                with self._sidecar:
                    return display(self._widget)
            else:
                return self._widget
        elif self.image_widget.gridplot.canvas.__class__.__name__ == "QWgpuCanvas":
            self.plot_temporal.show()
            self.plot_heatmap.show()
            self.image_widget.show()

            self._widget = VBox([self._top_widget, self._middle_widget, self._tab_contours_eval])
            return self._widget
        else:
            raise OSError(
                "No available output context. Make sure you're running in jupyterlab or using %gui qt"
            )
            
    def _set_eval(self, eval_params: dict):
        index = self._get_selected_row()
        assert index is not None, 'Invalid/no selected row'

        cnmf_obj = self._cnmf_obj_ext

        cnmf_obj.estimates.filter_components(
            imgs=self._dataframe.iloc[index].caiman.get_input_movie(),
            params=cnmf_obj.params, new_dict=eval_params
        )

        # take accept/reject lists into account
        self._manual_curation_controller.apply_to_cnmf(cnmf_obj)

        # set the colors
        colors = self._dropdown_contour_colors.value
        assert isinstance(colors, str), 'Dropdown value should be a string'
        self.set_component_colors(colors)

        # update sliders in case CNN should be enabled/disabled
        self._eval_controller.set_limits(cnmf_obj)
        self._eval_controller.use_cnn_checkbox.disabled = False

    def on_save(self, callback: Callable[[Any], None], remove=False):
        """Register callback for eval and manual curation save buttons"""
        self._eval_controller.button_save_eval.on_click(callback, remove=remove)

    def _row_changed(self, *args):
        super()._row_changed(*args)
        self._metric_stream.event(curr_row=self.current_row)

    def _get_row_data(self, index: int) -> dict[str, Any]:
        data_arrays: dict[str, Any] = super()._get_row_data(index)
        data_arrays['contours_wide'] = data_arrays['contours']

        if self._separate_planes:
            # repeat each image once per plane (each subplot crops out its plane with frame_apply)
            data_arrays['images'] = [image for image in data_arrays['images'] for _ in range(self.n_planes)]

            # compute contours separately for each plane
            cnmf_obj = data_arrays['cnmf_obj']
            dims = cnmf_obj.dims if cnmf_obj.dims is not None else cnmf_obj.estimates.dims
            if dims is None or len(dims) != 2:
                raise RuntimeError('separate_axes_per_plane requires 2D data with planes concatenated along X')
            contours_per_plane = get_contours_per_plane(cnmf_obj.estimates.A, tuple(dims), self.n_planes)
            data_arrays['contours_per_plane'] = contours_per_plane
            self._plane_width = dims[1] // self.n_planes

            # base class adds these contours to every subplot; replaced for other planes in _set_data
            data_arrays['contours'] = (contours_per_plane[0],)

        return data_arrays

    def _make_separate_planes_image_widget(self, images: list):
        """Create image widget for separate planes mode (same as in base class, but with a name for each subplot)"""
        names = [f'{option} (plane {plane})' for option in self._image_data_options for plane in range(self.n_planes)]
        self._image_widget = fpl.ImageWidget(
            data=images,
            names=names,
            **self.image_widget_kwargs
        )
        self._image_widget.gridplot.renderer.add_event_handler(self._manual_toggle_component, "key_down")
        self._image_widget.show()
        self._setup_shared_luts()

    def _setup_shared_luts(self):
        """
        For separate planes mode: show only one histogram LUT per image type, in the last plane's subplot
        (rightmost), and hide the others. The hidden LUTs follow the vmin/vmax of the shown one.
        All planes' LUTs are computed from the same (full) data, so their histograms are identical.
        """
        self._lut_sync_groups.clear()
        subplots = list(self._image_widget.gridplot)
        n_images = len(self._image_data_options)

        for i_image in range(n_images):
            group = subplots[i_image * self.n_planes:(i_image + 1) * self.n_planes]
            if not all('histogram_lut' in subplot.docks['right'] for subplot in group):
                continue  # histogram widget disabled

            source_lut = group[-1].docks['right']['histogram_lut']
            target_luts = []
            for subplot in group[:-1]:
                subplot.docks['right'].size = 0  # hide
                target_luts.append(subplot.docks['right']['histogram_lut'])

            # fires on user drag and when vmin/vmax are reset by set_data; runs after the LUT's own handler
            source_lut.linear_region.selection.add_event_handler(
                partial(self._sync_lut_group, source_lut, target_luts))
            self._lut_sync_groups.append((source_lut, target_luts))

        self._sync_all_luts()
        self._equalize_plane_widths()

    def _equalize_plane_widths(self):
        """
        For separate planes mode: fastplotlib (0.1.0a17) makes all grid columns equal, so the subplot with the
        histogram LUT would have a narrower image than the other planes. Patch get_rect of each subplot and its
        docks to use column widths such that, within each group of planes, the image areas are the same width
        and the last column additionally has room for the LUT.
        """
        gridplot = self._image_widget.gridplot
        subplots = list(gridplot)
        n_planes = self.n_planes
        ncols = gridplot.shape[1]

        def lut_width() -> float:
            return max((sp.docks['right'].size for sp in subplots if sp.position[1] % n_planes == n_planes - 1),
                       default=0)

        def column_layout(col: int, width_canvas: float) -> tuple[float, float, float]:
            """Returns (uniform column width, new column x position, new column width)"""
            uniform_width = width_canvas / ncols
            group_width = uniform_width * n_planes
            lut_w = lut_width()
            image_width = (group_width - lut_w) / n_planes
            group, plane = divmod(col, n_planes)
            x_pos = group * group_width + plane * image_width
            width = image_width + (lut_w if plane == n_planes - 1 else 0)
            return uniform_width, x_pos, width

        def make_get_rect(area, col: int, anchor_right: bool):
            orig_get_rect = area.get_rect

            def get_rect(*args):
                rect = orig_get_rect(*args)
                if rect is None:  # hidden dock
                    return rect
                rect = np.array(rect, dtype=float)
                uniform_width, x_pos, width = column_layout(col, area.renderer.logical_size[0])
                if anchor_right:
                    # keep same offset from right edge of column
                    rect[0] += (x_pos + width) - (col + 1) * uniform_width
                else:
                    # keep same offset from left edge of column, change width by difference in column width
                    rect[0] += x_pos - col * uniform_width
                    rect[2] += width - uniform_width
                return rect
            return get_rect

        for subplot in subplots:
            col = subplot.position[1]
            subplot.get_rect = make_get_rect(subplot, col, anchor_right=False)
            for dock_position, dock in subplot.docks.items():
                dock.get_rect = make_get_rect(dock, col, anchor_right=dock_position == 'right')

        for subplot in subplots:
            subplot.set_viewport_rect()
            for dock in subplot.docks.values():
                dock.set_viewport_rect()

    @staticmethod
    def _sync_lut_group(source_lut, target_luts: list, *_args):
        """Copy vmin/vmax from source histogram LUT to target LUTs (and therefore their image graphics)"""
        for lut in target_luts:
            lut.vmin = source_lut.vmin
            lut.vmax = source_lut.vmax

    def _sync_all_luts(self):
        for source_lut, target_luts in self._lut_sync_groups:
            self._sync_lut_group(source_lut, target_luts)

    def _set_data(self, data_arrays: dict[str, Any]):
        if self._separate_planes and self._image_widget is None:
            # create here so that each subplot gets a unique name
            # (base class would use self._image_data_options as names, which has the wrong length)
            self._make_separate_planes_image_widget(data_arrays['images'])

        super()._set_data(data_arrays)

        if self._separate_planes:
            self._set_separate_plane_contours(data_arrays['contours_per_plane'])
            # make sure contrast is consistent across planes after new data is set
            self._sync_all_luts()
            # image graphics may have been replaced and contours are new, so (re)apply offsets
            self._apply_plane_offsets()

        # cache locations of coms (in wide coordinates)
        self._cache_contour_coms(data_arrays['contours_wide'][0])

        # this may disable the use_cnn checkbox, but it should not
        self._eval_controller.use_cnn_checkbox.disabled = False

        self._manual_curation_controller.set_data_from_cnmf(self._cnmf_obj_ext)
        # decide whether to show "marked" option
        has_marked = self._cnmf_obj_ext.estimates.idx_components_marked is not None
        curr_options = self._dropdown_contour_colors.options

        if has_marked and 'marked' not in curr_options:
            self._dropdown_contour_colors.options = curr_options + ('marked',)
        elif not has_marked and 'marked' in curr_options:
            marked_ind = curr_options.index('marked')
            self._dropdown_contour_colors.options = curr_options[:marked_ind] + curr_options[marked_ind+1:]

        # deal with negative snr_comps
        curr_options = self._dropdown_contour_colors.options
        can_use_log = self._cnmf_obj_ext.estimates.SNR_comp is not None and np.min(self._cnmf_obj_ext.estimates.SNR_comp) > 0
        if can_use_log and 'snr_comps_log' not in curr_options:
            self._dropdown_contour_colors.options = curr_options + ('snr_comps_log',)
        elif not can_use_log and 'snr_comps_log' in curr_options:
            log_ind = curr_options.index('snr_comps_log')
            self._dropdown_contour_colors.options = curr_options[:log_ind] + curr_options[log_ind+1:]

    def _set_separate_plane_contours(self, contours_per_plane: list[list[np.ndarray]]):
        """
        For separate planes mode: replace contours in subplots for planes other than 0 (which the base class
        filled with plane 0 contours) with the contours for that plane, and re-link click events.
        """
        self._contours_per_plane = contours_per_plane
        self._contour_graphics.clear()
        self._image_graphic_plane.clear()

        for subplot_ind, subplot in enumerate(self._image_widget.gridplot):
            # gridplot is filled row-major, so data index == subplot index
            plane = subplot_ind % self.n_planes
            image_graphic = cast(fpl.ImageGraphic, subplot['image_widget_managed'])
            self._image_graphic_plane[image_graphic.loc] = plane

            if plane == 0:
                contour_graphic = cast(fpl.LineCollection, subplot['contours'])
            else:
                subplot.delete_graphic(subplot['contours'])
                contour_graphic = subplot.add_line_collection(
                    contours_per_plane[plane],
                    colors=self._random_colors,
                    name='contours'
                )
                # remove link to deleted contour graphic
                image_graphic.registered_callbacks.clear()
                image_graphic.link(
                    'click',
                    target=contour_graphic,
                    feature='thickness',
                    new_data=5,
                    callback=self._euclidean
                )
            self._contour_graphics.append(contour_graphic)

    def _apply_plane_offsets(self):
        """
        For separate planes mode: move each plane's image and contours by its plane offset in world coordinates.
        Since the subplots share a camera, this is equivalent to shifting each plane's viewport by the negative offset.
        Click handling is unaffected because image pick indices are in data coordinates.
        """
        for subplot_ind, subplot in enumerate(self._image_widget.gridplot):
            x_offset, y_offset = self._plane_offsets[subplot_ind % self.n_planes]
            for graphic_name in ['image_widget_managed', 'contours']:
                if graphic_name in subplot:
                    graphic = subplot[graphic_name]
                    graphic.position_x = x_offset
                    graphic.position_y = y_offset

    def _cache_contour_coms(self, contours: Sequence[np.ndarray]):
        """
        save centers of mass of contours (list of coordinate arrays) to use in _euclidean later
        override to treat disconnected components of contour separately
        """
        coms: list[np.ndarray] = []
        rois: list[int] = []  # component for each com; can be multiple coms for a single component

        for roi, coords in enumerate(contours):
            this_coms = get_coms_of_disconnected_coords(np.asarray(coords)[:, :2])
            coms.extend(this_coms)
            rois.extend([roi] * len(this_coms))

        coms_xy = np.stack(coms)
        # add z = 0 to match click coordinates
        self._contour_coms = np.column_stack([coms_xy, np.zeros(len(coms_xy))])
        self._contour_rois = np.array(rois)

    def _euclidean(self, source, target, event, new_data):
        """maps click events to contour"""
        # euclidean distance to find closest index of com
        indices = np.array(event.pick_info["index"], dtype=float)
        if self._separate_planes:
            # convert from plane coordinates to wide coordinates
            indices[0] += self._image_graphic_plane.get(source.loc, 0) * self._plane_width
        indices = np.append(indices, [0])

        ix = int(np.nanargmin(np.linalg.norm((self._contour_coms - indices), axis=1)))
        self.set_component_index(self._contour_rois[ix])

    def _zoom_into_component(self, index: int):
        if not self._separate_planes:
            super()._zoom_into_component(index)
            return

        # find bounding box of contours across all planes (in world coordinates, i.e. including plane offsets)
        coords = np.concatenate([
            plane_contours[index][:, :2] + offset
            for plane_contours, offset in zip(self._contours_per_plane, self._plane_offsets)
        ], axis=0)
        coords = coords[np.all(np.isfinite(coords), axis=1)]
        if len(coords) == 0:
            return
        bbox_min = coords.min(axis=0)
        bbox_max = coords.max(axis=0)
        center = (bbox_min + bbox_max) / 2
        radius = float(np.linalg.norm(bbox_max - bbox_min)) / 2

        for subplot in self._image_widget.gridplot:
            # show_object also accepts a bounding sphere (x, y, z, r), though not annotated as such
            subplot.camera.show_object(
                (center[0], center[1], 0., radius),
                scale=self.zoom_components_scale.value
            )
    
    def _set_manual(self):
        self._manual_curation_controller.apply_to_cnmf(self._cnmf_obj_ext)
        
        # set the colors
        colors = self._dropdown_contour_colors.value
        assert isinstance(colors, str), 'Dropdown value should be a string'
        self.set_component_colors(colors)

    def _manual_toggle_component(self, ev):
        """Override a/r keyboard shortcut to use my manual curation controller"""
        if not hasattr(ev, "key"):
            return

        if ev.key == "a":
            self._manual_curation_controller._add_cell(b_accept=True)
        elif ev.key == "r":
            self._manual_curation_controller._add_cell(b_accept=False)


    def get_cnmf_data_mapping(self, series: pd.Series, input_movie_kwargs: dict, temporal_kwargs: dict
                              ) -> dict[str, Callable[[], np.ndarray]]:
        mapping = CNMFVizContainer.get_cnmf_data_mapping(series, input_movie_kwargs, temporal_kwargs)
        
        # use wrapper class for CNMF
        get_base_cnmf_fn = mapping['cnmf_obj']
        mapping['cnmf_obj'] = lambda: CNMFExt(copy_from=get_base_cnmf_fn())

        structural_tif_path = self.structural_tif_path
        if structural_tif_path is not None:
            def get_structural_input():
                Y = caiman.load(structural_tif_path)
                if Y.ndim > 3:
                    # flatten planes along X
                    Y = np.reshape(Y, Y.shape[:2] + (np.prod(Y.shape[2:]),), order='F')
                return Y

            mapping['structural_input'] = get_structural_input
            mapping['structural_mean'] = lambda: mapping['structural_input']().mean(axis=0)

        # add correlation image, not sure why not included to begin with
        def nan2zero(x: np.ndarray):
            return np.where(np.isnan(x), 0, x)
        mapping['corr'] = lambda: nan2zero(series.caiman.get_corr_image())

        # add brightness-equalized images
        border = series.params['main']['patch']['border_pix']
        borders = [BorderSpec.equal(border)] * self.n_planes

        def get_equalized_projection(proj_type: str):
            proj = mapping[proj_type]()
            return preprocess_proj_for_seed(proj, borders=borders)

        for proj_type in ['mean', 'max']:
            mapping[proj_type + '_equalized'] = partial(get_equalized_projection, proj_type)

        return mapping

    def _ipywidget_set_component_colors(self, *args):
        """Override handler to bypass set_component_colors for visibility settings"""
        assert len(args) >= 1
        change: dict = args[0]
        obj = change['owner']
        if obj in (self._spinbox_alpha_invisible_contours, self._radio_visible_components):
            self._set_component_visibility_allplots(change)
        else:
            super()._ipywidget_set_component_colors(*args)

    
    def set_component_colors(self, metric: Union[str, np.ndarray], cmap: Optional[str] = None):

        def remove_nonfinite(classifier) -> np.ndarray:
            cls_array = np.array(classifier)
            arr_finite = cls_array[np.isfinite(cls_array)]
            cls_array[np.isnan(cls_array)] = min(arr_finite)
            cls_array[np.isposinf(cls_array)] = max(arr_finite)
            cls_array[np.isneginf(cls_array)] = min(arr_finite)
            return cls_array

        if metric == 'auto_manual':
            # color bright blue/red if manually accepted/rejected
            # Using "Paired" colormap: 0 = auto accept, 4 = auto reject, 1 = manual accept, 5 = manual reject
            est = self._cnmf_obj_ext.estimates
            n_contours = len(self._image_widget.gridplot[0, 0]["contours"])  
            classifier = np.zeros(n_contours, dtype=int)
            classifier[est.idx_components_bad_eval] = 4
            classifier[est.accepted_list] = 1
            classifier[est.rejected_list] = 5

            for subplot in self._image_widget.gridplot:
                contour_plot = cast(fpl.LineCollection, subplot['contours'])
                # first initialize using a quantitative cmap
                # this ensures that setting cmap_values will work
                contour_plot.cmap = "gray"
                contour_plot.cmap_values = classifier
                contour_plot.cmap = 'Paired'
                self._set_component_visibility(contour_plot, self._cnmf_obj_ext)

        elif metric == 'marked':
            assert self._cnmf_obj_ext.estimates.idx_components_marked is not None, \
                'Marked components should be identifed if "marked" is available'
            marked_inds = self._cnmf_obj_ext.estimates.idx_components_marked
            for subplot in self._image_widget.gridplot:
                contour_plot = cast(fpl.LineCollection, subplot['contours'])
                contour_plot[:].colors = 'g'
                contour_plot[marked_inds].colors = 'r'
                self._set_component_visibility(contour_plot, self._cnmf_obj_ext)
        
        # ensure continuous classifiers are finite
        elif metric == 'snr_comps':
            classifier = self._cnmf_obj.estimates.SNR_comp
            super().set_component_colors(remove_nonfinite(classifier),
                                         cmap)  
        elif metric == 'snr_comps_log':
            classifier = self._cnmf_obj.estimates.SNR_comp
            classifier = remove_nonfinite(classifier)
            classifier[classifier <= 0] = min(classifier[classifier > 0])
            super().set_component_colors(np.log10(classifier),
                                         cmap)  
        elif metric == 'r_values':
            classifier = self._cnmf_obj.estimates.r_values
            super().set_component_colors(remove_nonfinite(classifier),
                                         cmap)  
        elif metric == 'cnn_preds':
            classifier = self._cnmf_obj.estimates.cnn_preds
            super().set_component_colors(remove_nonfinite(classifier),
                                         cmap)  
        else:
            super().set_component_colors(metric, cmap)  

    
    def _set_component_visibility_allplots(self, *_args):
        """Directly set visibility for event handlers"""
        for subplot in self._image_widget.gridplot:
            contour_plot = cast(fpl.LineCollection, subplot['contours'])
            self._set_component_visibility(contour_plot, self._cnmf_obj_ext)


    def _set_component_visibility(self, contours: fpl.LineCollection, cnmf_obj: CNMFExt):
        """Add "metric range" option for visible contours"""
        visible = self._radio_visible_components.value
        alpha_invisible = self._spinbox_alpha_invisible_contours.value

        # initially set all to be visible
        contours[:].colors[:, -1] = 1

        if visible == "metric range":
            visible = np.ones(len(contours), dtype=bool)
            
            for criterion in self._visible_range_criteria:
                metric: Optional[MetricInfo] = getattr(cnmf_obj.estimates, criterion.metric, None)
                assert metric is not None, 'dropdown options should be metric attribute names'
                if metric.vals is None:
                    # skip this filter
                    continue

                visible &= (metric.vals >= criterion.lower) & (metric.vals <= criterion.upper)

            contours[visible].colors[:, -1] = 1
            contours[~visible].colors[:, -1] = alpha_invisible
        else:
            super()._set_component_visibility(contours, cnmf_obj)


    def metric_histograms(self, n_bins: int = 40) -> tuple[list[MetricHistogram], hv.Layout]:
        """make a layout of DynamicMaps for histograms of metrics parameterized by the current cell and thresholds"""
        hist_objs = []
        hists = []
        for metric_name in MetricName.__args__:
            hist_obj = MetricHistogram(metric_name, self, n_bins=n_bins)
            hist_objs.append(hist_obj)
            hists.append(hist_obj.get_histogram(self._metric_stream))
        layout: hv.Layout = hv.Layout(hists).opts(shared_axes=False)  
        return hist_objs, layout


    def make_dff_plot(self) -> hv.DynamicMap:
        def dff_plot(cell_id: int, **_other_params):
            est = self._cnmf_obj_ext.estimates
            dff_str = "\u0394F/F"
            dff_plots = []

            if est.F_dff is not None:
                dff = est.F_dff[cell_id]
                dff_plots.append(hv.Curve(
                    (range(len(dff)), dff), kdims='frame', vdims=dff_str, label='raw')
                    .opts(color='#666', framewise=True))
                if est.F_dff_denoised is not None:
                    dff_dn = est.F_dff_denoised[cell_id]
                    dff_plots.append(hv.Curve(
                        (range(len(dff_dn)), dff_dn), kdims='frame', vdims=dff_str, label='denoised')
                        .opts(color='#0F0', framewise=True))
            else:
                dff_plots.append(hv.Text(0.5, 0.5, dff_str + " is not available").opts(width=900))
            return hv.Overlay(dff_plots).opts(width=900)

        return hv.DynamicMap(dff_plot, streams=[self._metric_stream]) 

    def set_component_index(self, index):
        super().set_component_index(index)
        if hasattr(index, "pick_info"):
            # came from heatmap component selector
            if index.pick_info["pygfx_event"] is None:
                # this means that the selector was not triggered by the user but that it moved due to another event
                # so then we don't set_component_index because then infinite recursion
                return
            index = index.pick_info["selected_index"]
        self._metric_stream.event(cell_id=int(index))


@pd.api.extensions.register_dataframe_accessor("cnmf")
class CNMFDataFrameVizWideExtension(CNMFDataFrameVizExtension):
    """Adds viz_wide to the cnmf DataFrame accessor"""
    def viz_wide(self, *args, **kwargs):
        container = CNMFVizWideContainer(*args, dataframe=self._dataframe, **kwargs)
        return container


class RawDataPreviewContainer:
    """Widget that shows a mean projection of n frames of the raw data and allows bidirectional correction"""

    def __init__(self, sbx_files: list[str], frames: Union[int, slice], *,
                 subinds_spatial: Sequence[sbx_utils.DimSubindices]=(), curr_offset: Optional[int],
                 offset_save_callback: Optional[Callable[[int], None]] = None, channel: Optional[int] = 0,
                 title: Optional[str] = None):
        # check whether bidirectional
        is_bidi = [sbx_utils.sbx_meta_data(f)['scanning_mode'] == 'bidirectional' for f in sbx_files]
        if all(is_bidi):
            self.bidi = True
        elif not any(is_bidi):
            self.bidi = False
        else:
            raise RuntimeError('Cannot preview combination of uni- and birectional files')
        
        self.mean_data_3d = average_raw_frames(sbx_files, frames, channel=channel, crop_dead=self.bidi,
                                               subinds_spatial=subinds_spatial, dview=cma.cluster.dview)
        self.offset_data_3d = np.copy(self.mean_data_3d, order='F')  # pre-allocate
        self.curr_offset = 0 if curr_offset is None else curr_offset

        # keep track of which pixels are odd rows
        if len(subinds_spatial) == 0:  # no subindexing on Y
            self.is_odd_row = np.arange(self.mean_data_3d.shape[0]) % 2 == 1
        else:
            _, _, y, _, _ = sbx_utils.sbx_shape(sbx_files[0])
            row_numbers = np.arange(y)[subinds_spatial[0]]
            self.is_odd_row = row_numbers % 2 == 1

        # initialize ImageWidget
        self.image_widget = fpl.ImageWidget(data=[self.get_corrected_image()],
                                            names=[title] if title else None,  # type: ignore
                                            cmap='viridis', grid_plot_kwargs={'size': (1500, 400)})
        self.use_offset = self.curr_offset != 0 or self.bidi  # whether to show offset interface
        self.widget = None
        if offset_save_callback is not None:
            def save_cb(_obj):
                offset_save_callback(self.curr_offset)
            self.save_button = ButtonWithFeedback('Save offset')
            self.save_button.on_click(save_cb)
        else:
            self.save_button = None

    def show(self):
        if not self.use_offset:
            self.widget = self.image_widget.show()
        else:
            # set up interactive offset adjustment
            self.offset_label = Label('Odd row offset: ')
            self.offset_slider = IntSlider(min=-25, max=25, value=self.curr_offset, step=1)
            self.offset_slider.observe(
                lambda change: self.set_offset(change['new']), 'value'
            )

            rows = [self.image_widget.show(), HBox([self.offset_label, self.offset_slider])]
            if self.save_button is not None:
                rows.append(self.save_button)
            self.widget = VBox(rows)
        return self.widget

    def get_corrected_image(self) -> np.ndarray:
        """
        Get image after correcting for current offset.
        Note that offset is the # that the odd rows *are* shifted
        to the right, so to do the correction, we need to shift by the opposite amount.
        Quick and dirty so just change the odd rows.
        """
        correction = -self.curr_offset
        if correction > 0:
            self.offset_data_3d[self.is_odd_row, correction:] = self.mean_data_3d[self.is_odd_row, :-correction]
            self.offset_data_3d[self.is_odd_row, :correction] = 0
        elif correction < 0:
            self.offset_data_3d[self.is_odd_row, :correction] = self.mean_data_3d[self.is_odd_row, -correction:]
            self.offset_data_3d[self.is_odd_row, correction:] = 0
        else:
            self.offset_data_3d[self.is_odd_row, :] = self.mean_data_3d[self.is_odd_row, :]
        return np.reshape(self.offset_data_3d, (self.offset_data_3d.shape[0], -1), order='F')

    def set_offset(self, new_offset: int):
        """
        Change image to reflect new offset correction.
        """
        if new_offset == self.curr_offset:
            return
        
        self.curr_offset = new_offset
        self.image_widget.set_data(self.get_corrected_image(), reset_vmin_vmax=False, reset_indices=False)


def mcorr_compare_widget(movie_orig: np.ndarray, movie_mcorr: np.ndarray):
    """Make an ImageWidget that shows the original movie above the motion-corrected one"""
    def flatten(arr: np.ndarray):
        if arr.ndim > 3:
            new_shape = (*movie_orig.shape[:2], movie_orig.shape[2] * movie_orig.shape[3])
            return arr.reshape(new_shape, order='F')
        else:
            return arr

    mcorr_iw = fpl.ImageWidget(
        data=[flatten(arr) for arr in [movie_orig, movie_mcorr]],
        names=['Input', 'Motion corrected'],
        dims_order='tyx',
        grid_shape=(2, 1),
        cmap='gray'
    )
    return mcorr_iw.show()


def make_shifts_plot(mc_result: 'mcorr.MCResult'):
    """Make plot that shows shifts in X and Y over time, using rasterize to avoid plotting too much data at once"""
    # make a separate rasterized curve and spread for each dimension & plane
    shifts_data = mc_result.shifts_rig_hv
    shifts_els_data = mc_result.shifts_els_hv

    if shifts_els_data is not None:
        # add min and max piecewise shifts to rigid shift dataset
        min_shifts = cast(hv.Dataset, shifts_els_data.aggregate(['frame', 'dim', 'plane'], function=np.min))
        max_shifts = cast(hv.Dataset, shifts_els_data.aggregate(['frame', 'dim', 'plane'], function=np.max))
        shifts_data = shifts_data.add_dimension(
            'minshift', 0, min_shifts.data['shift'], vdim=True).add_dimension(
            'maxshift', 0, max_shifts.data['shift'], vdim=True)
        shifts_data = shifts_data.transform(
            upper=hv.dim('maxshift') - hv.dim('shift'),
            lower=hv.dim('shift') - hv.dim('minshift')
        )

    panels = []
    dims = shifts_data.dimension_values('dim', expanded=False)
    planes = shifts_data.dimension_values('plane', expanded=False)
    for dim in dims:
        for plane in planes:
            this_shifts = shifts_data.select(dim=dim, plane=plane).reindex(kdims=['frame']) 
            vdims = this_shifts.dimensions('value')

            # compute ylims in advance
            shift_range: tuple[np.floating, np.floating] = this_shifts.range('shift')  
            ymin = shift_range[0]
            ymax = shift_range[1]

            for minmax_vdim in ['minshift', 'maxshift']:
                if minmax_vdim in vdims:
                    minmax_shift_range = this_shifts.range(minmax_vdim)
                    ymin = min(ymin, minmax_shift_range[0])  
                    ymax = max(ymax, minmax_shift_range[1])  
            
            ylim_range = ymax - ymin
            extra = max(ylim_range * 0.1, 0.5)
            ylims = (ymin - extra, ymax + extra)

            shift_plot = rasterize(
                element=this_shifts.to(hv.Curve, 'frame', 'shift').opts(ylim=ylims), line_width=3, pixel_ratio=3
                ).opts(alpha=0.7)  

            if 'lower' in vdims and 'upper' in vdims:
                # overlay with spread showing min and max shift
                range_area = rasterize(
                    element=this_shifts.to(hv.Spread, 'frame', ['shift', 'lower', 'upper']).opts(ylim=ylims)
                ).opts(alpha=0.45)  

                shift_plot = shift_plot * range_area
            
            shift_plot = shift_plot.relabel(f'Plane {plane}, {dim} shift').opts(
                ylim=ylims, height=200, responsive=True, apply_hard_bounds=True)
            panels.append(shift_plot)

    return hv.Layout(panels).cols(len(planes)).opts(sizing_mode='stretch_width', shared_axes=False)


class patch_shift_mag_and_angle(Operation):
    vdim = hv.param.String(default='shift', doc='vdim containing shifts to operate on')

    def _process(self, element: hv.Dataset, key=None) -> hv.Dataset:
        """Make a new dataset containing magnitude and angles of shifts"""
        kdims_to_keep = [d for d in element.dimensions('key') if d != 'dim']
        shifts_x = cast(hv.Dataset, element.select(dim='x')).reindex(kdims=kdims_to_keep)
        shifts_y = cast(hv.Dataset, element.select(dim='y')).reindex(kdims=kdims_to_keep)
        mag = np.sqrt(shifts_x.data[self.p.vdim] ** 2 + shifts_y.data[self.p.vdim] ** 2)
        angle = np.arctan2(shifts_y.data[self.p.vdim], shifts_x.data[self.p.vdim])
        return shifts_x.add_dimension(
            'shift_mag', 0, mag, vdim=True).add_dimension(
            'shift_angle', 0, angle, vdim=True).clone(
            vdims=['shift_mag', 'shift_angle']
            )
    

def make_els_shift_quiver_plot(mc_result: 'mcorr.MCResult', scale=20, mean=False):
    """Make plot that shows nonrigid shifts as arrows, with a slider for time if mean is false"""
    if (shifts_els_data := mc_result.shifts_els_hv) is None:
        raise RuntimeError('Must have nonrigid shifts to make quiver plot')

    if mean:
        # average shifts before taking angle
        shifts_els_data = shifts_els_data.reduce(frame=np.mean)

    shifts_els_mag_and_angle = cast(hv.Dataset, patch_shift_mag_and_angle(shifts_els_data))  

    def make_quiver_plot(data):
        holomap_over_planes = data.reindex().to(hv.VectorField, 
            kdims=['xpatch', 'ypatch'], vdims=['shift_angle', 'shift_mag'],
            group='Piecewise shifts').opts(rescale_lengths=False, magnitude=hv.dim('shift_mag').norm() * scale,
                invert_yaxis=True, data_aspect=1, responsive=True, tools=preferred_bokeh_tools)

        # if we have just 1 plane, the plane dimension will have disappeared and we don't need to layout
        if holomap_over_planes.get_dimension('plane') is not None:
            return holomap_over_planes.layout('plane').opts(sizing_mode='stretch_width')
        return holomap_over_planes

    if mean:
        return make_quiver_plot(shifts_els_mag_and_angle)
    else:
        def quiver(frame: int):
            this_mag_and_angle = cast(hv.Dataset, shifts_els_mag_and_angle.select(frame=frame))
            return make_quiver_plot(this_mag_and_angle)
        return hv.DynamicMap(quiver, kdims=['frame']).redim.values(frame=shifts_els_mag_and_angle.data['frame'])


def check_mcorr_nb(movie_orig: np.ndarray, movie_mcorr: np.ndarray, mc_result: 'mcorr.MCResult', show_quiver_plot=False):
    # make upper figure with histograms of mcorr shifts
    shift_plots = make_shifts_plot(mc_result)
    plots: list[pn.pane.Pane] = [pn.pane.HoloViews(shift_plots)]

    if show_quiver_plot and mc_result.shifts_els is not None:
        quiver_plots = make_els_shift_quiver_plot(mc_result)
        plots.append(pn.pane.HoloViews(quiver_plots, widget_location='bottom'))
    
    plots_col = pn.Column(*plots)
    plots_model = plots_col.get_root(doc=Document(theme=built_in_themes['dark_minimal']))
    bokeh_apply_dark_background(plots_model)

    widget = VBox([
        jbk.BokehModel(plots_model, combine_events=True),
        mcorr_compare_widget(movie_orig, movie_mcorr)])
    return widget


def make_rgb_frame_apply(rgb_image: onp.Array3D) -> tuple[onp.Array2D, Callable[[onp.Array2D], np.ndarray]]:
    """
    Hack to make RGB images work with ImageWidget for fastplotlib <v0.2
    Input should be an image where the last dimension is channels (i.e. of length 3 or 4)
    Outputs are (image_flat, rgb_frame_apply). image_flat should be passed as the image to ImageWidget.
    frame_apply should be used as the frame_apply function for this subplot.
    For example, if the first subplot was grayscale and the second was RGB, you would use
    frame_apply={0: None, 1: rgb_frame_apply}.
    """
    n_chan = rgb_image.shape[-1]
    if n_chan not in (3, 4):
        raise RuntimeError('Number of channels (last dimension) of RGB image must be 3 or 4.')
    
    image_flat = np.reshape(rgb_image, rgb_image.shape[:-2] + (rgb_image.shape[-2] * n_chan,), order='C')
    def rgb_frame_apply(frame: onp.Array2D) -> np.ndarray:
        return np.reshape(frame, frame.shape[:-1] + (frame.shape[-1] // n_chan, n_chan), order='C')
    return image_flat, rgb_frame_apply


def view_plane_mcorr_pcs(tPC: onp.Array2D[np.floating], regPC: Array4D[np.floating], sample_rate=1.):
    """
    Make visualization for principal components of motion-corrected video for each plane.
    Inputs are the same as the outputs of suite2p.registration.metrics.get_pc_metrics.
    """
    top_minus_bottom = regPC[1] - regPC[0]  # now nPC x Y x X
    
    n_pcs = tPC.shape[1]
    time = 1/sample_rate * np.arange(tPC.shape[0])
    n_y = top_minus_bottom.shape[1]
    n_x = top_minus_bottom.shape[2]

    def make_plot(pc: int):
        temporal_plot = hv.Curve(
            {'time': time, 'PC value': tPC[:, pc]}, kdims=['time'], vdims=['PC value']
            ).opts(aspect=1.8, tools=preferred_bokeh_tools)
        
        spatial_plot = hv.Image(
            {'x': range(n_x), 'y': range(n_y), 'top-bottom': top_minus_bottom[pc]},
            kdims=['x', 'y'], vdims=['top-bottom']
            ).opts(
                cmap='bwr', symmetric=True, tools=preferred_bokeh_tools,
                xaxis='bare', yaxis='bare', aspect=1.)

        return temporal_plot + spatial_plot  
    return hv.DynamicMap(make_plot, kdims=['PC']).opts(framewise=True).redim.values(PC=range(n_pcs))


def view_mcorr_pcs(pc_metrics: Sequence[tuple[onp.Array2D[np.floating], Array4D[np.floating]]], sample_rate=1.):
    """Make stack of principal components visualizations for each plane"""
    plots = [
        view_plane_mcorr_pcs(*metrics, sample_rate=sample_rate).opts(title=f'Plane {k_plane}')
        for k_plane, metrics in enumerate(pc_metrics)
    ]
    plot_column = column([hv.render(plot) for plot in plots])
    
    # apply dark theme
    doc = Document(theme=built_in_themes['dark_minimal'])
    doc.add_root(plot_column)

    return jbk.BokehModel(plot_column)


def make_template_registration_gridplot(
        mouse_id: Union[str, int], sess_ids: Sequence[Union[str, int]], 
        registration_info: Union[np.ndarray, Sequence[np.ndarray], ScaledDataFrame, Sequence[ScaledDataFrame], None],
        tags: Union[Sequence[Optional[str]], None] = None, rec_type='learning_ppc',
        projection_params: Optional[Union[str, dict]] = None, from_color='m', to_color='g',
        planewise=False, after_realigning_planes=True, plane: Union[int, Sequence[int], None] = None, n_cols: Optional[int] = None):
    """
    Make a grid of Z-max or planewise merge images after registration between all pairs of given sessions.
    
    registration_info can be:
        * a len(sess_ids) x len(sess_ids)-1 x ... array of nonrigid remappings,
          as returned from load_or_compute_remaps_for_sessions.
          If planewise is True, this can either be one array with the remappings for the concatenated
          projections, or a sequence with one remapping array per plane.
        * a ScaledDataFrame containing rigid relative x/y locations for each session,
          as returned from load_offsets_for_sessions or guess_yx_positions_multiple,
          or a list of ScaledDataFrames (1 for each plane) if planewise is True.
        * None to just plot merge images with no registration.

    If projection_params is not provided, there must be a saved seed projection from a CNMF
    run for each session.
    """
    if tags is None:
        tags = [None] * len(sess_ids)

    if isinstance(registration_info, Sequence):
        planewise = True
    elif isinstance(registration_info, (ScaledDataFrame, type(None))):
        planewise = False

    # validate registration_info
    if isinstance(registration_info, np.ndarray) or (
        isinstance(registration_info, Sequence) and isinstance(registration_info[0], np.ndarray)):

        all_arrs = [registration_info] if not isinstance(registration_info, Sequence) else registration_info
        if not all(arr.shape[:2] == (len(sess_ids), len(sess_ids) - 1) for arr in all_arrs):
            raise ValueError('registration_info has the wrong leading shape (should be (n_sess, n_sess-1))')
        corrected_str = 'nonrigid aligned'

        if planewise and not isinstance(registration_info, Sequence):
            # figure out how to split & correct the remappings to be per-plane
            first_sess = cma.load_latest(mouse_id, sess_ids[0], tag=tags[0], rec_type=rec_type)
            n_planes = first_sess.metadata['num_planes']
            plane_size_x = first_sess.plane_size[1]
            registration_info = [
                plane_remap - np.array([x_offset, 0], dtype=registration_info.dtype)[:, np.newaxis, np.newaxis]
                for plane_remap, x_offset in zip(np.split(registration_info, n_planes, axis=4), plane_size_x * np.arange(n_planes))
            ]

    elif isinstance(registration_info, ScaledDataFrame) or (
        isinstance(registration_info, Sequence) and isinstance(registration_info[0], ScaledDataFrame)):
        corrected_str = 'rigid aligned'
    else:
        if registration_info is not None:
            raise TypeError(f'Unexpected type {type(registration_info)} of registration_info')
        corrected_str = 'not aligned'

    # load all projections
    projections: list[list[np.ndarray]] = []
    for i, (sess_id, tag) in enumerate(zip(sess_ids, tags)):
        sessinfo = cma.load_latest(mouse_id, sess_id, tag=tag, rec_type=rec_type)
        if isinstance(registration_info, Sequence) or plane is not None:
            # get projection for each plane
            if projection_params is None:
                plane_projections = sessinfo.get_plane_projections_used_for_seed(
                    exclude_border=False, realigned_from_mcorr=after_realigning_planes)
            else:
                plane_projections = sessinfo.get_plane_projections(
                    projection_params, exclude_border=False, realigned_from_mcorr=after_realigning_planes)
                
            if plane is None:
                projections.append(plane_projections)
            elif isinstance(plane, Sequence):
                projections.append(plane_projections[plane[i]:plane[i]+1]) 
            else:
                projections.append(plane_projections[plane:plane+1])
        else:
            projections.append([sessinfo.get_zmax_projection(
                projection_params, exclude_border=False, realigned_from_mcorr=after_realigning_planes)])
    
    if plane is not None and isinstance(registration_info, Sequence) and not isinstance(plane, Sequence):
        registration_info = registration_info[plane:plane+1]

    # make each plot
    with mplstyle.context('dark_background'):  
        n_sess = len(sess_ids)
        if n_cols is None:
            fig, axss = plt.subplots(n_sess, n_sess, sharex=True, sharey=True, squeeze=False)
        else:
            fig, axss = plt.subplots((n_sess**2-1)//n_cols+1, n_cols, sharex=True, sharey=True, squeeze=False)
            axss = axss.ravel()[:n_sess**2].reshape((n_sess, n_sess))

        fig.suptitle(f'Mouse {mouse_id}, {rec_type}, {corrected_str}')
        for kFrom, (axs, from_proj) in enumerate(zip(axss, projections)):
            for kTo, (ax, to_proj) in enumerate(zip(axs, projections)):
                if kFrom == kTo:
                    ax = cast(Axes, ax)
                    from_maxproj = np.max(from_proj, axis=0)
                    ax.imshow(from_maxproj, cmap='gray',
                              vmin=float(np.percentile(from_maxproj, 40)),
                              vmax=float(np.percentile(from_maxproj, 99.7)))
                    ax.set_title(f'Session {sess_ids[kFrom]}{tags[kFrom] or ""}')
                else:
                    def map_plane(plane: np.ndarray, reg_info: Union[np.ndarray, ScaledDataFrame, None], kFrom=kFrom, kTo=kTo) -> np.ndarray:
                        if isinstance(reg_info, np.ndarray):
                            x_remap, y_remap = reg_info[kFrom, kTo if kTo < kFrom else kTo-1]
                            return remap_image(plane, x_remap=x_remap, y_remap=y_remap)

                        elif isinstance(reg_info, ScaledDataFrame):
                            # shift by the difference between locations in pixels (to - from)
                            return shift_image_location(plane, start_loc=reg_info[kFrom], end_loc=reg_info[kTo])
                            
                        else:
                            return plane
                    
                    if isinstance(registration_info, Sequence):
                        if isinstance(plane, Sequence):
                            # use just the plane and remap for the plane we want to use
                            from_mapped = map_plane(from_proj[0], registration_info[plane[kFrom]])
                        else:
                            mapped_planes = [map_plane(plane, reg_info) for plane, reg_info in zip(from_proj, registration_info)]
                            from_mapped = np.max(mapped_planes, axis=0)
                    else:
                        from_mapped = map_plane(from_proj[0], registration_info)
                    
                    to_maxproj = np.max(to_proj, axis=0)                    
                    merge = make_merge(from_mapped, to_maxproj, color1=from_color, color2=to_color)
                    ax.imshow(merge)
                    ax.set_title(f'{sess_ids[kFrom]}{tags[kFrom] or ""} ({from_color}) to '
                                 f'{sess_ids[kTo]}{tags[kTo] or ""}')
                ax.set_axis_off()
    fig.tight_layout()
    return fig


def my_check_register_ROIs(matched1: list[int],
                           matched2: list[int],
                           unmatched1: list[int],
                           unmatched2: list[int],
                           performance: dict,
                           A1: MaybeSparse,
                           A2: MaybeSparse,
                           A2_orig: MaybeSparse,
                           x_remap: Union[Optional[np.ndarray], NAType],
                           y_remap: Union[Optional[np.ndarray], NAType],
                           dims: tuple[int, int],
                           background1: np.ndarray,
                           background2: np.ndarray,
                           clims: Optional[tuple[float, float]] = None,
                           cmap='viridis',
                           contour1_name: str = 'first contours',
                           contour2_name: str = 'second contours',
                           contour1_color = 'g',
                           contour2_color = 'r',
                           use_contour_colors_for_top_plot=False, 
                           merge_colors: Optional[Sequence[str]] = None,
                           backend: Literal['mpl', 'fpl'] = 'fpl',
                           xrange: Optional[Union[slice, tuple[slice, slice]]] = None,
                           highlight1: Sequence[int] = (),  # cell ids to highlight
                           highlight2: Sequence[int] = (),
                           show_single_plot_contours=True,
                           plot_labels: Union[bool, onp.Array1D[np.integer]] = True,
                           sharexy=True,
                           switch_columns=False):
    """Plot results from register_ROIs using matplotlib or fastplotlib"""
    pct_1 = performance['recall'] * 100
    pct_2 = performance['precision'] * 100
    titles =[
        f'{contour1_name} ({pct_1:.2f}% matched)',
        f'{contour2_name} ({pct_2:.2f}% matched)',
        'Matched',
        'Unmatched'
    ]

    if isinstance(contour1_color, str):
        titles[0] = titles[0] + f' (color: {contour1_color})'
    
    if isinstance(contour2_color, str):
        titles[1] = titles[1] + f' (color: {contour2_color})'

    if isinstance(xrange, slice):
        xrange = (xrange, xrange)

    if xrange is not None:
        # crop background images
        background1 = background1[:, xrange[0]]
        background2 = background2[:, xrange[1]]

        if isinstance(y_remap, np.ndarray):
            y_remap = y_remap[:, xrange[1]]  # resize for bg2
        if isinstance(x_remap, np.ndarray):
            x_remap = x_remap[:, xrange[1]] - xrange[1].start  # resize & remove offset for bg2

    if not isinstance(x_remap, NAType) and not isinstance(y_remap, NAType):
        # make merge image for bottom 2 plots
        bg2_mapped = remap_image(background2, x_remap=x_remap, y_remap=y_remap)
        if merge_colors is None:
            merge_colors = [contour1_color, contour2_color]
        merge = make_merge(background1, bg2_mapped, color1=merge_colors[0], color2=merge_colors[1])
        if backend == 'fpl':
            merge_flat, rgb_frame_apply = make_rgb_frame_apply(merge)
            images = [background1, background2, merge_flat, merge_flat]
            frame_apply = {n: None if n < 2 else rgb_frame_apply for n in range(4)}
        else:
            images = [background1, background2, merge, merge]
            frame_apply = None
    else:
        # use background 1 for bottom plots
        images = [background1, background2, background1, background1]
        frame_apply = None

    # get contours from masks
    contours1 = my_get_contours(A1, dims)
    contours2 = my_get_contours(A2, dims)
    contours2_orig = my_get_contours(A2_orig, dims)

    coordinates1 = [c['coordinates'] for c in contours1]
    coordinates2 = [c['coordinates'] for c in contours2]
    coordinates2_orig = [c['coordinates'] for c in contours2_orig]

    if xrange is not None:
        # filter to only use coordinates in the given plane(s)
        def is_in_plane(c, xr: slice):
            xpos_all = c['coordinates'][:, 0]
            return np.any((xpos_all >= xr.start) & (xpos_all < xr.stop))

        b_keep_1 = [is_in_plane(c, xrange[0]) for c in contours1]
        b_keep_2 = [is_in_plane(c, xrange[1]) for c in contours2_orig]
        matched1_filtered = [m if b_keep_1[m] else None for m in matched1]
        unmatched1 = [m for m in unmatched1 if b_keep_1[m]]
        matched2_filtered = [m if b_keep_2[m] else None for m in matched2]
        unmatched2 = [m for m in unmatched2 if b_keep_2[m]]
        
        def fix_coords(coord_list: list[np.ndarray], xr: slice) -> list[np.ndarray]:
            return [coords if coords.size == 0 else coords - np.array([xr.start, 0]) for coords in coord_list]

        coordinates1 = fix_coords(coordinates1, xrange[0])
        coordinates2 = fix_coords(coordinates2, xrange[1])
        coordinates2_orig = fix_coords(coordinates2_orig, xrange[1])
    else:
        matched1_filtered = matched1
        matched2_filtered = matched2

    if clims is None:
        # infer vmin/vmax not subsampling or taking absolute minimum into account, to deal with zeros
        def infer_clims_robust(data) -> tuple[float, float]:
            # # old method for fpl:
            # vals = np.unique(data)
            # return (
            #     vals[1] if len(vals) > 1 else vals[0],
            #     vals[-1]
            # )
            pcts = np.percentile(data[~np.isnan(data)], [1, 99.96])
            return float(pcts[0]), float(pcts[1])

        clims1 = infer_clims_robust(background1)
        clims2 = infer_clims_robust(background2)
    else:
        clims1 = clims2 = clims

    if switch_columns:
        # switch 1 and 2
        coords1 = coordinates2
        coords1_orig = coordinates2_orig
        coords2 = coordinates1
        coords2_orig = coordinates1
        matched1_filtered, matched2_filtered = matched2_filtered, matched1_filtered
        unmatched1, unmatched2 = unmatched2, unmatched1
        images[0], images[1] = images[1], images[0]
        titles[0], titles[1] = titles[1], titles[0]
        clims1, clims2 = clims2, clims1
        contour1_color, contour2_color = contour2_color, contour1_color
        highlight1, highlight2 = highlight2, highlight1
    else:
        coords1 = coordinates1
        coords1_orig = coordinates1
        coords2 = coordinates2
        coords2_orig = coordinates2_orig

    plot_fn = make_registration_plot_fpl if backend == 'fpl' else make_registration_plot_mpl
    return plot_fn(images=images,
                   coordinates1_aligned=coords1, coordinates2_aligned=coords2,
                   coordinates1_orig=coords1_orig, coordinates2_orig=coords2_orig,
                   matched1=matched1_filtered, matched2=matched2_filtered, unmatched1=unmatched1, unmatched2=unmatched2,
                   titles=titles, frame_apply=frame_apply, cmap=cmap, clims1=clims1, clims2=clims2,
                   contour1_color=contour1_color, contour2_color=contour2_color,
                   use_contour_colors_for_top_plot=use_contour_colors_for_top_plot,
                   highlight1=highlight1, highlight2=highlight2, show_single_plot_contours=show_single_plot_contours,
                   plot_labels=plot_labels, sharexy=sharexy)
    


def make_registration_plot_fpl(images: list[np.ndarray],
                               coordinates1_aligned: list[np.ndarray], coordinates2_aligned: list[np.ndarray],
                               coordinates1_orig: list[np.ndarray], coordinates2_orig: list[np.ndarray],
                               matched1: Sequence[Optional[int]], matched2: Sequence[Optional[int]],
                               unmatched1: list[int], unmatched2: list[int],
                               titles: list[str], frame_apply: Optional[dict],
                               cmap: str, clims1: tuple[float, float], clims2: tuple[float, float],
                               contour1_color: str, contour2_color: str, use_contour_colors_for_top_plot: bool,
                               highlight1: Sequence[int] = (), highlight2: Sequence[int] = (), show_single_plot_contours=True,
                               plot_labels: Union[bool, onp.Array1D[np.integer]] = True, sharexy=True):
    if not sharexy:
        logging.warning('Ignoring sharexy=False - not implemented for fastplotlib')

    iw = fpl.ImageWidget(data=images, names=titles, grid_shape=(2, 2), cmap=cmap, frame_apply=frame_apply)

    for plotind, ig, clims in zip([(0, 0), (0, 1)], iw.managed_graphics[:2], [clims1, clims2]):
        subplot = iw.gridplot[plotind]
        if 'histogram_lut' not in subplot.docks['right']:
            ig.vmin = clims[0]
            ig.vmax = clims[1]
        else:
            # use histogram and let the handler update image LUT
            # fails if vmin goes past vmax or vice versa, but if 1st call fails 2nd must succeed
            histogram_lut = subplot.docks['right']['histogram_lut']
            histogram_lut.vmin = clims[0]
            histogram_lut.vmax = clims[1]
            histogram_lut.vmin = clims[0]

    def add_contours(plotind: tuple[int, int], coords: list, selection: Sequence[Optional[int]], thickness,
                     color: str = 'w', plot_labels: Union[bool, onp.Array1D[np.integer]] = False):
        sub_selection = [ind for ind in selection if ind is not None and coords[ind].size > 0]
        iw.gridplot[plotind].add_line_collection([coords[ind] for ind in sub_selection],
            colors=color, thickness=list(thickness[sub_selection]))  # type: ignore

        if plot_labels is not False:  # add numeric labels
            labels = range(len(selection)) if plot_labels is True else plot_labels
            for i, ind in zip(labels, selection):  # make sure inds correspond to the original selection
                if ind is None or coords[ind].size <= 0:
                    continue

                # make sure to plot labels on every plane where the component appears
                coms = get_coms_of_disconnected_coords(coords[ind], dist_thresh=50)
                for com in coms:
                    iw.gridplot[plotind].add_text(
                        str(i), tuple(com.astype(int) + (5, 5)) + (0,), face_color=color, anchor='bottom-left')

    
    thicknesses1 = np.full(len(coordinates1_aligned), 1.)
    thicknesses1[highlight1] = 2.
    thicknesses2 = np.full(len(coordinates2_aligned), 1.)
    thicknesses2[highlight2] = 2.

    if show_single_plot_contours:
        add_contours((0, 0), coordinates1_orig, matched1, thicknesses1,
                     contour1_color if use_contour_colors_for_top_plot else 'w', plot_labels=plot_labels)
        add_contours((0, 0), coordinates1_orig, unmatched1, thicknesses1, 'gray')
        add_contours((0, 1), coordinates2_orig, matched2, thicknesses2,
                     contour2_color if use_contour_colors_for_top_plot else 'w', plot_labels=plot_labels)
        add_contours((0, 1), coordinates2_orig, unmatched2, thicknesses2, 'gray')

    add_contours((1, 0), coordinates1_aligned, matched1, thicknesses1, contour1_color, plot_labels=plot_labels)
    add_contours((1, 0), coordinates2_aligned, matched2, thicknesses2, contour2_color, plot_labels=plot_labels)
    add_contours((1, 1), coordinates1_aligned, unmatched1, thicknesses1, contour1_color)
    add_contours((1, 1), coordinates2_aligned, unmatched2, thicknesses2, contour2_color)
    
    return iw.show()


def make_registration_plot_mpl(images: list[np.ndarray], 
                               coordinates1_aligned: list[np.ndarray], coordinates2_aligned: list[np.ndarray], 
                               coordinates1_orig: list[np.ndarray], coordinates2_orig: list[np.ndarray],
                               matched1: Sequence[Optional[int]], matched2: Sequence[Optional[int]],
                               unmatched1: list[int], unmatched2: list[int],
                               titles: list[str], frame_apply: Optional[dict],
                               cmap: str, clims1: tuple[float, float], clims2: tuple[float, float],
                               contour1_color: str, contour2_color: str, use_contour_colors_for_top_plot: bool,
                               highlight1: Sequence[int] = (), highlight2: Sequence[int] = (), show_single_plot_contours=True,
                               plot_labels: Union[bool, onp.Array1D[np.integer]] = True, sharexy=True):
    lws1 = np.full(len(coordinates1_aligned), 1.)
    lws1[highlight1] = 2.
    lws2 = np.full(len(coordinates2_aligned), 1.)
    lws2[highlight2] = 2.

    if plot_labels is False:
        plot_labels = np.full(len(matched1), -1)
    elif plot_labels is True:
        plot_labels = np.arange(len(matched1))

    with mplstyle.context('dark_background'):  
        fig, axs = plt.subplots(2, 2, sharex=sharexy, sharey=sharexy)
        # top plots
        for ax, clims, image, coords, matched, unmatched, contour_color, title, lws in zip(
            axs[0], [clims1, clims2], images[:2], [coordinates1_orig, coordinates2_orig], [matched1, matched2],
            [unmatched1, unmatched2], [contour1_color, contour2_color], titles[:2], [lws1, lws2]
        ):
            ax.imshow(image, interpolation=None, cmap=cmap, vmin=clims[0], vmax=clims[1])
            if show_single_plot_contours:
                for label, cellid in zip(plot_labels, matched):
                    if cellid is None or coords[cellid].size == 0:
                        continue
                    color = contour_color if use_contour_colors_for_top_plot else 'w'
                    ax.plot(*coords[cellid].T, lw=lws[cellid], c=color)
                    if label != -1:
                        # make sure to plot labels on every plane where the component appears
                        coms = get_coms_of_disconnected_coords(coords[cellid], dist_thresh=50)
                        for com in coms:
                            # ax.text(*(com + (5, 5)), str(label), c=color, clip_on=True, size='small')
                            # include session cell ID
                            ax.text(*(com + (5, 5)), f'U{label}\nS{cellid}', c=color, clip_on=True, size='small')
                
                for cellid in unmatched:
                    if coords[cellid].size == 0:
                        continue
                    ax.plot(*coords[cellid].T, lw=lws[cellid], c='gray')
                    
                    # include session cell ID
                    coms = get_coms_of_disconnected_coords(coords[cellid], dist_thresh=50)
                    for com in coms:
                        ax.text(*(com + (5, 5)), f'S{cellid}', c='gray', clip_on=True, size='small')
                    
            
            ax.set_axis_off()
            ax.set_title(title)
        
        # bottom plots
        for ax, image, sess1_inds, sess2_inds, title, b_matched in zip(
            axs[1], images[2:], [matched1, unmatched1], [matched2, unmatched2], titles[2:], [True, False]
        ):
            ax.imshow(image, interpolation=None)
            for coords, lws, color, inds in zip(
                [coordinates1_aligned, coordinates2_aligned], [lws1, lws2], [contour1_color, contour2_color], [sess1_inds, sess2_inds]):
                for i, cellid in enumerate(inds):
                    if cellid is None or coords[cellid].size == 0:
                        continue
                    ax.plot(*coords[cellid].T, lw=lws[cellid], c=color)
                    
                    # make sure to plot labels on every plane where the component appears
                    coms = get_coms_of_disconnected_coords(coords[cellid], dist_thresh=50)
                    for com in coms:
                        if b_matched and plot_labels[i] != -1:
                            ax.text(*(com + (5, 5)), str(plot_labels[i]), c=color, clip_on=True, size='small')
                        else:
                            ax.text(*(com + (5, 5)), str(f'S{cellid}'), c=color, clip_on=True, size='small')
            
            ax.set_axis_off()
            ax.set_title(title)
    fig.tight_layout()
    return fig


def check_session_alignment(align_results: dict, first_session_to_view: Union[int, str],
                            other_session: Union[int, str, None] = None,
                            background_params: Optional[dict] = None, show_accepted_only: Union[bool, Literal['either', 'both']] = 'either',
                            k_plane: Union[int, slice, tuple[Union[int, slice], Union[int, slice]], None] = None,
                            cells_to_highlight: Sequence[int] = (), plot_labels=True, use_zproj=False,
                            **check_register_ROIs_kwargs):
    """
    Make figure to check ROI matching between two sessions after running register_ROIs_multisession
    or register_ROIs_multisession_3D.

    align_results (dict): 
        output from register_ROIs_multisession. Should have at least these fields:
        - mouse_id
        - grouptag
        - rec_type
        - sessions
        - all_cells
        - matchings
        - xy_remappings OR xy_remap_file
        - cell_subset_name

    first_session_to_view (Union[int, str]):
        The name of the session whose ROIs will be mapped when comparing between sessions.
        This can either be a number or a string. If it's a number, that session number must be unique within all_sessions.
        If a string, it should be f'{sess_id}_{tag}' or just str(sess_id) if there is no tag.

    other_session (Union[int, str, None]):
        The name of the session whose ROIs will not be mapped. By default this is the session immediately after
        first_session_to_view in the list of sessions used for alignment. Can only be another session if
        all pairwise mappings were computed and saved, e.g. in register_ROIs_multisession_3D (as implemented at the moment)

    saved_mapping_filename_fmt (str):
        Format string for filename containing saved mappings, if loading from a file
            
    background_params (Optional[dict]):
        params for making backgrounds (projections) for visualization, default is just mean.

    show_accepted_only (bool):
        whether to filter out rejected cells for display and statistics
        False -> show all cells
        True or "either" -> show cells accepted by either of the sessions
        "both" -> show cells accepted by both sessions (same as "either" for unmatched cells)

    k_plane (Union[int, slice, tuple[int | slice, int | slice], None]):
        If not None, only plot this plane. If a tuple (i, j), plot plane i from first session against plane j from other session.
        Cannot be used with use_zproj. Slices are also supported to select multiple planes.

    cells_to_highlight (Sequence[int]):
        plot contours for these cells with a thicker line
    
    plot_labels (bool):
        Whether to label matched cells with union cell IDs
    
    use_zproj (bool):
        Whether to collapse projections and contours in Z rather than showing each plane side by side.
        This can be helpful if the matching ROIs are not all in the same plane.
        Cannot be used if k_plane is non-None.
    """
    if k_plane is not None and use_zproj:
        raise RuntimeError('Cannot set k_plane when use_zproj is true')

    mouse_id: int = align_results['mouse_id']
    rec_type: str = align_results['rec_type']
    sessions: pd.DataFrame = align_results['sessions']
    matchings: pd.DataFrame = align_results['matchings']
    cell_subset_name: str = align_results['cell_subset_name']
    grouptag: str = align_results['grouptag']
    after_realign: bool = align_results.get('after_realigning_planes', False)

    if background_params is None:
        background_params = {'type': 'mean'}
    
    # find index of first session
    # here (and below) "1" refers to the second session chronologically and vice versa
    # this is because we are aligning the earlier session to the later one, while check_register_ROIs expects the opposite
    def get_session_index(name_or_id: Union[str, int]) -> int:
        if isinstance(name_or_id, str):
            inds = np.flatnonzero(sessions.sess_name == name_or_id)
        else:
            inds = np.flatnonzero(sessions.sess_id == name_or_id)
            
        if np.size(inds) == 1:
            return inds.item()
        else:
            raise ValueError(f'Requested session {name_or_id} not found or not unique in list of sessions')
    
    ind2 = get_session_index(first_session_to_view)
    row2 = sessions.iloc[ind2]
    sess2_name = str(row2.at['sess_name'])
    sess2_id = int(row2.at['sess_id'])
    sess2_tag = str(row2.at['tag'])
    sess2_uuid = str(row2.at['cnmf_uuid'])

    if other_session is None:
        ind1 = ind2 + 1
        if ind1 >= sessions.shape[0]:
            raise ValueError('Requested session is the last one; cannot compare to subsequent')
    else:
        ind1 = get_session_index(other_session)
    
    row1 = sessions.iloc[ind1]
    sess1_name = str(row1.at['sess_name'])
    sess1_id = cast(int, row1.at['sess_id'])
    sess1_tag = str(row1.at['tag'])
    sess1_uuid = str(row1.at['cnmf_uuid'])
    
    # find mapping
    xy_mapping = None
    if 'xy_remappings' in align_results and ind1 == ind2 + 1:
        xy_remappings: list[tuple[np.ndarray, np.ndarray]] = align_results['xy_remappings']
        xy_mapping = xy_remappings[ind2]
    elif 'xy_remap_file' in align_results:
        # load directly from known file
        xy_remap_file: str = align_results['xy_remap_file']
        xy_remap_path = os.path.join(get_processed_dir(mouse_id, rec_type=rec_type), 'alignment', xy_remap_file)
        try:
            b_found, xy_mappings = alignment.load_remaps_allpairs(xy_remap_path, [sess2_name, sess1_name])
        except FileNotFoundError:
            logging.warning('Saved X/Y mappings file was not found; looking for other compatible mappings...')
        else:
            if not all(b_found):
                logging.warning('Not all mappings found in saved X/Y mappings file, looking for other compatible mappings...')
            else:
                xy_mapping = tuple(xy_mappings[0, 0])


    if xy_mapping is None:
        planewise = align_results.get('planewise', False)
        try:
            xy_mappings, _ = alignment.load_or_compute_remaps_for_sessions(
                mouse_id, sess_ids=[sess2_id, sess1_id], rec_type=rec_type, tags=[sess2_tag, sess1_tag],
                uuids=[sess2_uuid, sess1_uuid], grouptag=grouptag, use_saved_mappings=True, planewise=planewise,
                after_realigning_planes=after_realign)
        except RuntimeError as e:
            if 'xy_remappings' in align_results:
                raise NotImplementedError('Cannot compare non-consecutive results without saved full grid of mappings') from e
            else:
                raise RuntimeError('xy_remappings not saved in results and not found in a file') from e
        else:
            xy_mapping = tuple(xy_mappings[0, 0])            

    # find indices of each session's cells that are matched/unmatched
    matchings1 = matchings.loc[matchings.sess_name == sess1_name, :].set_index('union_cell_id', drop=False)
    matchings2 = matchings.loc[matchings.sess_name == sess2_name, :].set_index('union_cell_id', drop=False)

    # apply show_accepted_only to each matchings table
    subset_names = [cell_subset_name] if cell_subset_name else []
    if show_accepted_only:
        for sess_matchings, (_, sess) in zip([matchings1, matchings2], sessions.loc[[ind1, ind2], :].iterrows()):
            if 'accepted' not in sess_matchings:
                # populate accepted column manually
                alignment.populate_accepted_column(sess_matchings, sess, rec_type=rec_type)

        if show_accepted_only in [True, 'either']:
            # subsample assignments to cells accepted by either session
            either_accepted = matchings1.accepted.combine(matchings2.accepted, lambda m1, m2: m1 | m2, fill_value=False)
            matchings1 = matchings1.loc[either_accepted, :]  # pandas will align indices
            matchings2 = matchings2.loc[either_accepted, :]
            subset_names.append('accepted by either')
        
        elif show_accepted_only == 'both':
            # subsample matching assignments to cells accepted by both sessions
            matchings1 = matchings1.loc[matchings1.accepted, :]
            matchings2 = matchings2.loc[matchings2.accepted, :]
            subset_names.append('accepted by both')
        else:
            raise ValueError(f'Unexpected value {show_accepted_only} for show_accepted_only')

    if len(subset_names) > 0:
        title_addon = f' ({", ".join(subset_names)})'
    else:
        title_addon = ''

    intersection_ids = cast(onp.Array1D[np.integer], np.intersect1d(matchings1.union_cell_id, matchings2.union_cell_id))

    b_matched1 = matchings1.union_cell_id.isin(intersection_ids)
    b_matched2 = matchings2.union_cell_id.isin(intersection_ids)

    matched1 = matchings1.loc[intersection_ids, 'session_cell_id'].to_numpy(dtype=int)
    matched2 = matchings2.loc[intersection_ids, 'session_cell_id'].to_numpy(dtype=int)
    unmatched1 = matchings1.loc[~b_matched1, 'session_cell_id'].to_numpy(dtype=int)
    unmatched2 = matchings2.loc[~b_matched2, 'session_cell_id'].to_numpy(dtype=int)
    n_matched = len(matched1)
    n1 = n_matched + len(unmatched1)
    n2 = n_matched + len(unmatched2)

    # make performance for just these 2 sessions
    perf = compute_matching_performance(n1, n2, n_matched)

    # get templates and ROIs
    info1 = cma.load_latest(mouse_id, sessions.at[ind1, 'sess_id'], tag=sessions.at[ind1, 'tag'], rec_type=rec_type)
    info1.select_cnmf_run(sessions.at[ind1, 'cnmf_uuid'], quiet=True, save=False)
    plane_height, plane_width = info1.plane_size
    num_planes: int = info1.metadata['num_planes']
    background1 = info1.get_projection_for_seed(realigned_from_mcorr=after_realign, **background_params)[0]
    A1 = sparse.csc_array(info1.get_footprints(realigned_from_mcorr=after_realign))

    info2 = cma.load_latest(mouse_id, sessions.at[ind2, 'sess_id'], tag=sessions.at[ind2, 'tag'], rec_type=rec_type)
    info2.select_cnmf_run(sessions.at[ind2, 'cnmf_uuid'], quiet=True, save=False)
    background2 = info2.get_projection_for_seed(realigned_from_mcorr=after_realign, **background_params)[0]
    A2_orig = sparse.csc_array(info2.get_footprints(realigned_from_mcorr=after_realign))

    xy_mapping_orig = xy_mapping
    if np.all(xy_mapping[0].shape == (plane_height, plane_width)):
        # the mapping is just for X and Y; repeat to make a mapping for the whole image
        plane_offsets = np.arange(num_planes, dtype=np.float32) * plane_width
        x_mapping, y_mapping = xy_mapping
        xy_mapping = (
            (plane_offsets + x_mapping[:, :, np.newaxis]).reshape((x_mapping.shape[0], -1), order='F'),
            np.tile(y_mapping, (1, num_planes))
        )
    A2 = map_footprints(A2_orig, xy_mapping)

    # plane handling
    def make_xrange(kplane: Union[int, slice]) -> slice:
        if isinstance(kplane, int):
            if kplane < 0: 
                kplane = num_planes + kplane
            return slice(plane_width * kplane, plane_width * (kplane + 1))
        elif isinstance(kplane, slice):
            if kplane.step is not None and kplane.step != 1:
                raise NotImplementedError('k_plane range with gaps not supported')
            start = kplane.start or 0
            if start < 0:
                start = num_planes + start
            stop = kplane.stop or num_planes
            if stop < 0:
                stop = num_planes + stop
            return slice(plane_width * start, plane_width * stop)
        else:
            raise ValueError('Unsupported type for k_plane')

    if k_plane is not None:
        if not isinstance(k_plane, (tuple, list)):
            k_plane = (k_plane, k_plane)

        # reverse order for same reason as sess1/sess2 above
        xrange = (make_xrange(k_plane[1]), make_xrange(k_plane[0]))
    else:
        xrange = None

    if use_zproj:
        if np.all(xy_mapping_orig[0].shape == (plane_height, plane_width)):
            # if the mapping was originally for the projection, just use that
            xy_mapping = xy_mapping_orig
        else:
            # if the mapping wasn't originally for the z-projection,
            # do mapping on background2 now before taking projection
            background2 = remap_image(background2, *xy_mapping)
            xy_mapping = (None, None)

        # take max-projections of backgrounds and collapse A matrices
        # (binarizing first to undo weird effects of jointly normalizing across planes)
        background1 = np.max(np.split(background1, num_planes, axis=1), axis=0)
        background2 = np.max(np.split(background2, num_planes, axis=1), axis=0)
        A1 = binarize_and_collapse_to_xy(A1, dims=(plane_height, plane_width), n_planes=num_planes)
        A2 = binarize_and_collapse_to_xy(A2, dims=(plane_height, plane_width), n_planes=num_planes)
        A2_orig = binarize_and_collapse_to_xy(A2_orig, dims=(plane_height, plane_width), n_planes=num_planes)

    # convert cells_to_highlight to session indices
    def get_highlight_sess_ids(matchings: pd.DataFrame) -> list[int]:
        b_take = np.isin(matchings.index, cells_to_highlight)
        if sum(b_take) < len(cells_to_highlight):
            logging.warning('Not all highlighted cells found in session')
        return list(matchings.loc[b_take, 'session_cell_id'])

    highlight1 = get_highlight_sess_ids(matchings1)
    highlight2 = get_highlight_sess_ids(matchings2)

    # show comparison figure
    check_register_ROIs_defaults = {
        'cmap': 'viridis',
        'contour1_color': 'g',
        'contour2_color': 'm',
        'use_contour_colors_for_top_plot': True,
    }
    check_register_ROIs_kwargs = {**check_register_ROIs_defaults, **check_register_ROIs_kwargs}

    return my_check_register_ROIs(
        matched1=list(matched1), matched2=list(matched2),
        unmatched1=list(unmatched1), unmatched2=list(unmatched2), performance=perf,
        A1=A1, A2=A2, A2_orig=A2_orig, dims=(background1.shape[0], background1.shape[1]),
        background1=background1, background2=background2,
        contour1_name=f'Session {sess1_name}' + title_addon,
        contour2_name=f'Session {sess2_name}' + title_addon,
        x_remap=xy_mapping[0], y_remap=xy_mapping[1], xrange=xrange,
        highlight1=highlight1, highlight2=highlight2, plot_labels=intersection_ids if plot_labels else False,
        switch_columns=True, **check_register_ROIs_kwargs)


def plot_mean_in_square_region(sessinfo: 'cma.SessionAnalysis', center: tuple[int, int], radius=7, show_accepted=True,
                               bg_img: Optional[np.ndarray] = None, **plot_options):
    """
    Make a figure with a square region highlighted within a contour plot on the left
    and average raw signal within that region on the right
    center: (y, x) pixel to center on (integers)
    radius: use a square with side length 2*radius
    show_accepted: If true, shows blue and red contours for accepted/rejected cells and box in white.
                   If false, shows contours in white and box in red.
    bg_img: background image to plot; if None uses the mean projection
    plot_options: passed on to my_plot_contours (e.g. can override accept/reject colors, vmin, vmax)
    """
    if sessinfo.mmap_file_transposed is None:
        raise RuntimeError('Motion correction or transpose not run')

    if sessinfo.cnmf_fit is None:
        raise RuntimeError('CNMF not run or not selected')

    Yr, dims, T = caiman.load_memmap(sessinfo.mmap_file_transposed)
    Yr_3d = np.reshape(Yr, dims + (T,), order='F')
    if bg_img is None:
        bg_img = sessinfo.get_projection('mean')

    fig, axs = plt.subplots(1, 2, figsize=(15, 5), width_ratios=(1, 2))
    # plot area being focused on
    # override default accepted cell color
    if 'accept_color' not in plot_options:
        plot_options['accept_color'] = 'b'
    my_plot_contours(sessinfo.cnmf_fit.estimates, img=bg_img, display_numbers=True,
                     idx=(sessinfo.cnmf_fit.estimates.idx_components if show_accepted else None),
                     ax=axs[0], **plot_options)

    axs[0].set_ylim([center[0]+radius*7, center[0]-radius*7])
    axs[0].set_xlim([center[1]-radius*7, center[1]+radius*7])
    axs[0].vlines([center[1]-radius, center[1]+radius], center[0]-radius, center[0]+radius, 'w' if show_accepted else 'r')
    axs[0].hlines([center[0]-radius, center[0]+radius], center[1]-radius, center[1]+radius, 'w' if show_accepted else 'r')
    axs[0].set_title('Region of interest')

    mean_activity = np.mean(Yr_3d[center[0]-radius:center[0]+radius, center[1]-radius:center[1]+radius], axis=(0, 1))
    axs[1].plot(mean_activity)
    axs[1].set_xlabel('samples')
    axs[1].set_ylabel('calcium signal')
    axs[1].set_title('Mean raw activity')

    fig.tight_layout()


# for mosaics of mean images
def make_alignment_plot(mouse_id, rec_type, channel, sessions, n_cols=7):
    images = []
    names = []
    for sess_id in sessions:
        sbx_files = find_sess_sbx_files(mouse_id, sess_id, rec_type=rec_type, remove_ext=True)[0]
        if len(sbx_files) == 0:
            continue
        mean_image = average_raw_frames(sbx_files, channel=channel, frames=slice(0, 30), dview=cma.cluster.dview)
        for kplane in range(mean_image.shape[2]):
            while len(images) <= kplane:
                images.append([])
            images[kplane].append(mean_image[:, :, kplane])
        names.append(f'Session {sess_id}')

    n_sessions = len(names)
    n_rows = math.ceil(n_sessions / n_cols)

    widgets = []
    for k_plane, plane_images in enumerate(images):
        widgets.append(HTML(f'<h1>Plane {k_plane}</h1>'))
        grid = fpl.GridPlot((n_rows, n_cols), size=(320 * n_cols, 255 * n_rows), controller_ids='sync')  
        for image, subplot, name in zip(plane_images, grid, names):
            subplot.name = name
            subplot.add_image(image, cmap='viridis')
        grid_output = grid.show()
        widgets.append(grid_output)
    return VBox(widgets)

def save_plane_image(alignment_plot: VBox, plane: int, name: str, timeout: int = 60):
    """Save a snapshot of one of the plane plots to a .png file"""
    t0 = time.time()
    frame = None
    while frame is None and time.time() < t0 + timeout:
        frame = alignment_plot.children[plane*2 + 1].frame.canvas.get_frame()
        time.sleep(1)
    if frame is None:
        raise TimeoutError(f'Could not capture frame in {timeout} seconds')

    frame_im = Image.fromarray(frame)
    filename = name if '.png' in name else name + '.png'
    frame_im.save(filename)

def make_plots_taller(plots: VBox, new_max_height = 3000):
    """Fix the max_height of each child that is a JupyterOutputContext"""
    max_height = f'{new_max_height}px'
    for child in plots.children:
        if isinstance(child, JupyterOutputContext):
            child.frame.canvas.layout.max_height = max_height


def plot_background_components(f: np.ndarray, b: np.ndarray, dims: tuple[int, int]):
    n_comps = len(f)

    with mplstyle.context('dark_background'):  
        fig = plt.figure(figsize=(20, 4.5 * n_comps))
        gs = fig.add_gridspec(n_comps, 2)
        first_im_ax = None
        first_t_ax = None

        for i, (comp_s, comp_t) in enumerate(zip(b.T, f)):  
            im_ax = fig.add_subplot(gs[i, 0], sharex=first_im_ax, sharey=first_im_ax)
            if first_im_ax is None:
                first_im_ax = im_ax
            im_ax.imshow(
                comp_s.reshape(dims, order='F'), cmap='gray',
                vmin=np.percentile(comp_s, 10), vmax=np.percentile(comp_s, 99.5))
            im_ax.set_title(f'Component {i+1}')
            im_ax.set_frame_on(False)

            t_ax = fig.add_subplot(gs[i, 1], sharex=first_t_ax)
            if first_t_ax is None:
                first_t_ax = t_ax
            t_ax.plot(comp_t, lw=1)
            t_ax.set_xticks([])
            t_ax.set_xlabel('Time')
            t_ax.set_frame_on(False)

        fig.suptitle('Background components')
        fig.tight_layout()
    return fig