from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, asdict, InitVar
from datetime import date
from functools import partial
from itertools import pairwise, chain
import logging
import math
import os
import pickle
from typing import Optional, Literal, Union, cast, Any, TypedDict, Self

import caiman as cm
from caiman.base.rois import com, find_matches
from caiman.motion_correction import (
    MotionCorrect, register_translation_3d, tile_and_correct, get_patch_centers, interpolate_shifts)
from caiman.paths import fn_relocated
from caiman.utils import sbx_utils
import cv2
from kap._assignment import k_assignment
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import DTypeLike
import optype.numpy as onp
import pandas as pd
from pandas._libs.missing import NAType
from scipy import sparse, signal, optimize, stats, interpolate

from cmcode import caiman_analysis as cma, caiman_params as cmp
from cmcode.cmcustom import compute_matching_performance, my_com, distance_masks_per_plane
from cmcode.util import footprints as footprint_utils
from cmcode.util.cluster import DViewType
from cmcode.util.sbx_data import average_raw_frames, find_sess_sbx_files
from cmcode.util.image import (BorderSpec, remap_points_from_df,
                               remap_image, shift_image, calc_weighted_median)
from cmcode.util.naming import make_sess_name, make_sess_names, split_sess_names, format_sess_name
from cmcode.util.paths import (get_root_data_dir, get_processed_dir, make_timestamped_filename,
                               get_latest_timestamped_file, get_all_timestamped_files)
from cmcode.util.scaled import ScaledDataFrame, ScaledSeries, make_um_df, make_pixel_df
from cmcode.util.types import NoMultisessionResults, MaybeSparse, BadFitError, Array5D

# TODO can move to util.sbx_data if needed in other files
@dataclass
class SbxShape:
    n_chan: int
    n_x: int
    n_y: int
    n_planes: int
    n_frames: int

    @classmethod
    def from_file(cls, filename: str, info: Optional[dict] = None):
        """Get shape from a sbx file directly"""
        return cls(*sbx_utils.sbx_shape(filename, info))
    

def is_bidi(sbx_filename: Optional[str] = None, info: Optional[dict] = None) -> bool:
    """Simple helper to determine whether a recording is bidirectional"""
    if info is None:
        if sbx_filename is None:
            raise RuntimeError('Must provide either filename or info object')
        file, ext = os.path.splitext(sbx_filename)
        if ext == '.sbx':
            sbx_filename = file
        
        if ext != '.mat':
            sbx_filename = sbx_filename + '.mat'
        
        info = sbx_utils.loadmat_sbx(sbx_filename)
    return info['scanmode'] == 0
    

def get_stack_file(mouse_id: Union[int, str], sess_id: int, run_id: Optional[int] = None, stack_rec_type: str = 'dlx_calibration') -> str:
    """Find sbx file with stack (defaulting to last run/trial)"""
    if run_id is not None:
        found_files = find_sess_sbx_files(
            mouse_id=mouse_id, sess_id=sess_id, trials_to_include=[run_id], rec_type=stack_rec_type, remove_ext=True)[0]
    else:
        # find all files and take the one with highest trial number
        all_files, _, trial_numbers = find_sess_sbx_files(mouse_id=mouse_id, sess_id=sess_id, rec_type=stack_rec_type, remove_ext=True)
        all_files_sorted = [f for _, f in sorted(zip(trial_numbers, all_files))]
        found_files = all_files_sorted[-1:]
    
    if len(found_files) == 0:
        raise RuntimeError('Stack file not found')
    found_file = found_files[0]
    return found_file


def load_zstack(filename: str, plane: Union[int, slice, None] = None, channel=1, average=True, skip_odd=False, knobby_frames_to_discard=2,
                info: Optional[dict] = None, shape: Optional[SbxShape] = None, odd_row_offset=0, crop_dead=True, dtype: Optional[DTypeLike] = np.float64
                ) -> tuple[np.ndarray, dict[str, float], np.ndarray]:
        """
        Returns the data for a single plane along with um per pixel in x, y, and z and relative z-positions
        Shape of result is [T x ]Y x X [x Z_planes] x Z, where z is defined by the z-stack rather than etl planes.
        
        Args:
            filename (str):
                file to load, without .sbx suffix
            plane (int | slice | None):
                which plane(s) to load, or load all planes along 2nd-to-last dimension if None
            channel (int):
                which channel to use (0-based)
            average (bool):
                whether to average over time (otherwise time is first dimension)
            skip_odd (bool):
                whether to only use even rows (in Y) - um_per_pixel is adjusted accordingly
            knobby_frames_to_discard (int):
                how many frames after each knobby movement to discard due to delay/ringing
            info (dict | None):
                can be passed in to save time, but will be inferred from the file metadata if not.
            shape (SbxShape | None):
                can be passed in to save time, but will be inferred from the file metadata if not.
            odd_row_offset (int):
                how many pixels odd rows are shifted relative to even rows (if correction is needed)
            crop_dead (bool):
                whether to crop out dead pixels in odd rows (for bidirectional recordings). only takes
                effect if skip_odd is false.
        """
        if info is None:
            info = sbx_utils.loadmat_sbx(filename + '.mat')
        
        if shape is None:
            shape = SbxShape.from_file(filename, info)

        # figure out z-stack indices
        knobby_table = info['config']['knobby']['schedule']
        z_diff = knobby_table[:, 2]
        if not all(z_diff[1:] == z_diff[1]):
            raise RuntimeError(f'File {filename} seems to contain a non-uniform stack')
        z_pos = np.cumsum(z_diff)
        
        discard_per_plane = math.ceil(knobby_frames_to_discard / shape.n_planes)
        step_starts = list(knobby_table[:, 4] // shape.n_planes + discard_per_plane)
        step_ends = list(knobby_table[1:, 4] // shape.n_planes) + [shape.n_frames]

        if any(end_past_nframes := [end > shape.n_frames for end in step_ends]):
            first_step_to_discard = np.flatnonzero(end_past_nframes)[0]
            logging.warning(f'Number of frames does not match knobby table; using only first {first_step_to_discard} steps')
            step_starts = step_starts[:first_step_to_discard]
            step_ends = step_ends[:first_step_to_discard]
            z_pos = z_pos[:first_step_to_discard]

        if skip_odd:
            subinds_y = slice(0, None, 2) 
            crop_dead = False  # no point in cropping if we're skipping odd rows anyway
        else:
            subinds_y = slice(None)  

        subinds_z = slice(None)
        if plane is not None and not isinstance(plane, int):
            # put plane selection into subindices instead
            subinds_z = plane
            plane = None

        subinds_spatial = (subinds_y, slice(None), subinds_z)
        um_per_pixel = {'x': info['dxcal'], 'y': info['dycal'] * 2 if skip_odd else info['dycal'], 'z': float(abs(z_diff[1]))}

        if average:
            stack_planes = [
                average_raw_frames([filename], frames=slice(start, end), channel=channel, subinds_spatial=subinds_spatial,
                                   crop_dead=crop_dead, plane=plane, dtype=dtype, quiet=True, odd_row_offset=odd_row_offset)
                for start, end in zip(step_starts, step_ends)
            ]
        else:
            stack_planes = [
                sbx_utils.sbxread(filename, subindices=(slice(start, end),) + subinds_spatial, channel=channel,
                                  plane=plane, odd_row_ndead=0, odd_row_offset=odd_row_offset, interp=False,
                                  dview=cma.cluster.dview, quiet=True, dtype=dtype)
                for start, end in zip(step_starts, step_ends)
            ]
        stack = np.stack(stack_planes, axis=-1)
        return stack, um_per_pixel, z_pos


def load_n_zstacks(stack_files: Sequence[str], planes: Union[int, Sequence[int]], channel=1, average=True, skip_odd=False,
                   knobby_frames_to_discard=2, center_and_norm=False, infos: Optional[Sequence[Optional[dict]]] = None,
                   shapes: Optional[Sequence[Optional[SbxShape]]] = None, dtype: Optional[DTypeLike] = np.float64
                   ) -> tuple[list[np.ndarray], dict[str, float], np.ndarray]:
    """
    Load each z-stack in the list stack_files (optionally averaging across time).
    Shapes may be truncated in the X and Z dimensions in order to ensure all outputs are the same shape
    (except possibly different numbers of frames if average is false). 
    If different numbers of z positions were captured, the expected z-offsets of each stack to the first one
    (if stacks are otherwise aligned) are given in the last output (otherwise this is typically all zeros).

    See load_plane_zstack for inputs.

    Outputs: 
        - list of loaded stacks, each [T x ]Y x X x Z
        - pixel size, which should be the same for each stack
        - array of accounted-for z offsets (see above) 
    """
    if isinstance(planes, int):
        planes = [planes] * len(stack_files)
    elif len(planes) != len(stack_files):
        raise ValueError('Number of given planes does not match number of files')

    if infos is None:
        infos = [None] * len(stack_files)
    
    if shapes is None:
        shapes = [None] * len(stack_files)

    # first load all the stacks without truncating
    zstack_infos = [
        load_zstack(file, plane=plane, channel=channel, average=average, skip_odd=skip_odd,
                    knobby_frames_to_discard=knobby_frames_to_discard, info=info, shape=shape, dtype=dtype)
        for file, plane, info, shape in zip(stack_files, planes, infos, shapes)
    ]

    zstacks = [info[0] for info in zstack_infos]
    pixel_sizes = [info[1] for info in zstack_infos]
    z_positions = [info[2] for info in zstack_infos]

    if not all(eq := [sz == pixel_sizes[0] for sz in pixel_sizes[1:]]):
        raise RuntimeError('Cannot compare stacks from the following files due to mismatched pixel size:\n' + 
                           '  - ' + stack_files[0] + '\n  - ' + stack_files[eq.index(False) + 1])
    pixel_size = pixel_sizes[0]
    
    # trim stacks if necessary
    if not average:
        # shift time dimension to end temporarily
        zstacks = [zstack.transpose(*range(1, zstack.ndim), 0) for zstack in zstacks]
    n_planes_to_use = min(len(zpos) for zpos in z_positions)
    n_x_to_use = min(zstack.shape[1] for zstack in zstacks)  # in case different numbers of dead pixels were removed
    # remove extra planes from bottom b/c a mismatch is probably due to not capturing enough frames
    zstacks = [zstack[:, -n_x_to_use:, :n_planes_to_use] for zstack in zstacks]
    z_positions = np.stack([pos[:n_planes_to_use] for pos in z_positions])
    accounted_for_z_offset = z_positions[:, 0] - z_positions[0, 0]  # just find offset from top plane

    if not average:
        # shift time dimension back to front
        zstacks = [zstack.transpose(-1, *range(zstack.ndim-1)) for zstack in zstacks]
    
    if center_and_norm:
        zstacks = [zstack - np.min(zstack) for zstack in zstacks]
        zstacks = [zstack / np.max(zstack) for zstack in zstacks]
    
    return zstacks, pixel_size, accounted_for_z_offset


def fix_offset(offset: ScaledDataFrame, skip_odd_y: bool, accounted_for_z_offset: Union[float, np.ndarray]) -> ScaledDataFrame:
    """
    Correct an inferred session-to-session offset to take two things into account:
    - whether odd rows were skipped due to bidirectional scanning
    - z offset that is already accounted for due to comparing planes at different relative depths within the stacks
      (i.e. that is not reflected in the actual functional recordings)
    pixel_size should be what is returned from load_plane_zstack (i.e. with 2x value for y if skip_odd_y is true)
    """
    offset = offset.copy(deep=True)

    if np.any(accounted_for_z_offset != 0):
        z_orig = cast(ScaledSeries, offset.z)
        z_unit = z_orig.unit
        if z_unit is None:
            raise RuntimeError('Z has heterogneous units - cannot correct')

        offset.z = (z_orig.to_um() - accounted_for_z_offset).to_unit(z_unit)

    if skip_odd_y:
        # in original movie pixel density is 2x along y axis
        y_orig = cast(ScaledSeries, offset.y)
        if (umpp_orig := y_orig.um_per_pixel) is None or y_orig.unit is None:
            raise RuntimeError('Cannot correct y pixel size - no pixel size provided')

        y_um = y_orig.to_um().to_um_per_pixel(umpp_orig / 2)
        offset.y = y_um.to_unit(y_orig.unit)
    return offset


def stack_3d_mcorr(mouse_id: int, sessions: list[int], plane: int, stack_rec_type='dlx_calibration', channel=1,
                   runs: Optional[Sequence[Optional[int]]] = None, max_shift_xy=30, unit: Literal['um', 'pixels'] = 'um'
                   ) -> tuple[MotionCorrect, list[int], ScaledDataFrame]:
    """
    Use CaImAn's 3D motion correction to infer offsets between stacks from different sessions.
    Returns mcorr, frames_per_session, offsets:
    - mcorr is the MotionCorrection object to potentially use for further inspection
    - frames_per_session = number of frames in each session's stack
    - offsets is a ScaledDataFrame of average offsets for each session (should be centered around 0).
    """
    if runs is None:
        runs = [None] * len(sessions)

    stack_files = [get_stack_file(mouse_id, sess, run, stack_rec_type) for sess, run in zip(sessions, runs)]

    # skip odd rows if any of them are bidirectional
    infos = [sbx_utils.loadmat_sbx(stack_file + '.mat') for stack_file in stack_files]
    skip_odd = any(info['scanmode'] == 0 for info in infos)

    # load the stack from each session, without averaging
    zstacks, pixel_size, accounted_for_z_offset = load_n_zstacks(
        stack_files, planes=plane, channel=channel, average=False, skip_odd=skip_odd, infos=infos
    )

    # record the frames we have from each session, then concatenate in time
    frames_per_session = [len(zstack) for zstack in zstacks]
    zstack_cat = np.concatenate(zstacks, axis=0)
    # hacky workaround so that file will save correctly
    zstack_cat = cm.movie(zstack_cat, file_name=fn_relocated('tmp_mov_mot_corr.hdf5'))

    # do 3D motion correction
    n_planes = zstack_cat.shape[3]
    max_shifts = (max_shift_xy, max_shift_xy, n_planes // 2 + 1)
    mcorr = MotionCorrect(zstack_cat, max_shifts=max_shifts, pw_rigid=False, is3D=True,
                          indices=(slice(None), slice(None), slice(None)))
    mcorr.motion_correct(save_movie=False)

    # get average offsets for each session
    shifts = mcorr.shifts_rig  # frames x dims
    offsets = make_pixel_df(np.zeros((len(sessions), 3)), dim_names=['y', 'x', 'z'], pixel_size=pixel_size, index=sessions)
    frames_read = 0

    for sess_id, sess_frames in zip(sessions, frames_per_session):
        session_shifts = shifts[frames_read:frames_read+sess_frames]
        frames_read += sess_frames
        mean_session_shifts = np.mean(session_shifts, axis=0)
        
        # update 11/30, the shifts are actually in Y, X, Z order
        offsets.loc[sess_id, ['y', 'x', 'z']] = -mean_session_shifts

    # fix offsets for skip_odd and accounted_for_z_offset
    offsets_fixed = fix_offset(offsets, skip_odd_y = skip_odd, accounted_for_z_offset=accounted_for_z_offset)
    offsets_unit = offsets_fixed.to_unit(unit)
    return mcorr, frames_per_session, offsets_unit


def align_sessions_from_stacks(mouse_id: int, sess_base: int, sess_align: int, stack_rec_type='dlx_calibration',
                               channel=1, run_base: Optional[int] = None, run_align: Optional[int] = None,
                               planes: Optional[Sequence[Union[int, tuple[int, int]]]] = None, unit: Literal['um', 'pixels'] = 'um',
                               knobby_frames_to_discard=2, max_shift_xy=30) -> ScaledDataFrame:
    """
    Find the offsets of planes from one recording session from those of another recording session based
    on stack recordings (by default the recordings with the highest run (trial) numbers under the "dlx_calibration" folder).
    The output is a ScaledDataFrame where each row has the (x,y,z) offset for the corresponding planes.
    By default, the recordings are assumed to have the same number of planes and they are
    matched 1-to-1, but this can be changed by supplying a different sequence of (base, align) plane indices
    to use in the planes argument.
    """
    # Step 1: find files    
    stack_file_base = get_stack_file(mouse_id, sess_base, run_base, stack_rec_type)
    stack_file_align = get_stack_file(mouse_id, sess_align, run_align, stack_rec_type)

    # Step 2: get metadata and figure out what planes to align
    info_base = sbx_utils.loadmat_sbx(stack_file_base + '.mat')
    info_align = sbx_utils.loadmat_sbx(stack_file_align + '.mat')
    # if either file is bidirectional, skip odd lines
    skip_odd = any(is_bidi(info=info) for info in (info_base, info_align))

    shape_base = SbxShape.from_file(stack_file_base, info_base)
    shape_align = SbxShape.from_file(stack_file_align, info_align)

    if planes is None:
        if shape_base.n_planes != shape_align.n_planes:
            raise RuntimeError('Stacks have different number of planes; cannot match automatically - provide "planes" argument')
        planes = [(p, p) for p in range(shape_base.n_planes)]
    else:
        planes = [(p, p) if isinstance(p, int) else p for p in planes]
        for plane_base, plane_align in planes:
            if plane_base >= shape_base.n_planes:
                raise RuntimeError(f'Plane {plane_base} does not exist in base stack with {shape_base.n_planes} planes')
            if plane_align >= shape_align.n_planes:
                raise RuntimeError(f'Plane {plane_align} does not exist in stack to align with {shape_align.n_planes} planes')

    # Step 3: load and separate z-stacks
    plane_offsets: list[ScaledDataFrame] = []
    for plane_pair in planes:
        z_stacks, um_per_pixel, z_offsets = load_n_zstacks(
            [stack_file_base, stack_file_align], plane_pair, average=True,
            channel=channel, skip_odd=skip_odd, knobby_frames_to_discard=knobby_frames_to_discard,
            center_and_norm=True, infos=[info_base, info_align], shapes=[shape_base, shape_align]
        ) 
        n_planes = z_stacks[0].shape[2]
        accounted_for_z_offset = z_offsets[1]

        # OK now finally do the registration
        # reverse inputs for this function so we get the aligned stack relative to the reference
        # update 11/30/24: confirmed this order is correct
        shifts = register_translation_3d(z_stacks[1], z_stacks[0], upsample_factor=10,
                                         max_shifts=(max_shift_xy, max_shift_xy, n_planes // 2 + 1))[0]

        shifts_pix = make_pixel_df(shifts, dim_names=['y', 'x', 'z'], pixel_size=um_per_pixel)
        shifts = fix_offset(shifts_pix, skip_odd_y=skip_odd, accounted_for_z_offset=accounted_for_z_offset).to_unit(unit)
        plane_offsets.append(shifts)

    offset_df = cast(ScaledDataFrame, pd.concat(plane_offsets, axis=0))
    offset_df.index = pd.MultiIndex.from_tuples(planes) # can index by (p0, p1) tuples
    return offset_df


def get_offset_of_stack_from_ref(
    mouse_id: Union[int, str], ref_sess: int, stack_sess: int, ref_trial=0, stack_trial: Optional[int] = None,
    ref_rec_type='learning_ppc_dlx', stack_rec_type='dlx_calibration', top_n_planes: Optional[int] = None,
    knobby_frames_to_discard=2,  plot=False, bad_fit_behavior: Literal['warning', 'error'] = 'warning',
    allow_stack_as_backup=True, max_shift=100  # in pixels
    ) -> ScaledDataFrame:
    """
    Estimate X/Y/Z offset in um of the center of a Dlx stack recording from a reference Dlx recording
    (i.e., returns the inverse of the MATLAB function align_stack_to_ref, also not adjusted for Knobby 90deg rotation).
    If bad_fit_behavior is 'error', raises a BadFitError instead of warning and returning the best guess when goodness of fit is bad.
    """
    # Load the data
    stack_file = get_stack_file(mouse_id=mouse_id, sess_id=stack_sess, run_id=stack_trial, stack_rec_type=stack_rec_type)
    info_stack = sbx_utils.loadmat_sbx(stack_file)

    # get Y x X x planes reference
    ref_files = find_sess_sbx_files(
        mouse_id=mouse_id, sess_id=ref_sess, trials_to_include=[ref_trial], rec_type=ref_rec_type, remove_ext=True)[0]

    if len(ref_files) == 1:
        ref_file = ref_files[0]
        skip_odd = is_bidi(sbx_filename=ref_file) or is_bidi(info=info_stack)
        subinds_y = slice(0, None, 2) if skip_odd else slice(None)
        ref = average_raw_frames(
            [ref_file], frames=slice(None), channel=1, subinds_spatial=(subinds_y, slice(None), slice(0, top_n_planes)),
            crop_dead=False, dtype=np.float64, quiet=True)

    elif not allow_stack_as_backup:
        raise RuntimeError('Reference file not found')
    else:
        # try to use stack instead
        logging.warning('Reference file not found; using stack at z = 0 instead')
        if ref_sess == stack_sess:
            # just return zeroes
            _, um_per_pixel, _ = load_zstack(stack_file, skip_odd=False, crop_dead=False, plane=0, average=True,
                                             info=info_stack)
            return make_um_df({'x': 0., 'y': 0., 'z': 0.}, pixel_size=um_per_pixel)
        
        ref_file = get_stack_file(mouse_id=mouse_id, sess_id=ref_sess, stack_rec_type=stack_rec_type)
        skip_odd = is_bidi(sbx_filename=ref_file) or is_bidi(info=info_stack)
        # Y x X x planes x Z stack
        stack_ref, _, z_pos_ref = load_zstack(
            ref_file, skip_odd=skip_odd, crop_dead=False, knobby_frames_to_discard=knobby_frames_to_discard,
            plane=slice(0, top_n_planes), average=True)
        at_0 = z_pos_ref == 0
        if not np.any(at_0):
            raise RuntimeError('Could not use z stack because there is no step at 0!')
        zero_ind = np.flatnonzero(at_0)[0]
        ref = stack_ref[:, :, :, zero_ind]

    # get Y x X x planes x Z stack
    stack, um_per_pixel, z_pos = load_zstack(
        stack_file, skip_odd=skip_odd, crop_dead=False, knobby_frames_to_discard=knobby_frames_to_discard,
        plane=slice(0, top_n_planes), average=True, info=info_stack)
    

    def norm2d(img: np.ndarray) -> np.ndarray:
        img_centered = img - np.mean(img, axis=(0, 1), keepdims=True, dtype=np.float64) # numpy's mean in float32 is inaccurate
        # use biased std for correlation so we can just take mean later rather than dividing by N-1
        return img_centered / np.std(img_centered, axis=(0, 1), keepdims=True)

    # Step 1: X/Y offset estimation
    max_shift_y = max_shift // 2 if skip_odd else max_shift
    # cross-correlate top planes of stack and reference
    ref_topplane = norm2d(ref[:, :, [0]])  # keep 3D
    stack_topplane = norm2d(stack[:, :, 0])
    xcorr = signal.correlate(ref_topplane, stack_topplane)
    # normalize by # of points included
    n_pts = signal.correlate(np.ones(ref_topplane.shape), np.ones(ref_topplane.shape))
    xcorr /= n_pts
    # because the index in Z is how much the stack should be *shifted* to get this result,
    # e.g. the first page is the result for correlating after shifting up maximally,
    # i.e. with the bottom plane, so the result must be flipped in Z.
    xcorr = xcorr[:, :, ::-1]

    # enforce max_shift
    y_shifts = signal.correlation_lags(ref_topplane.shape[0], stack_topplane.shape[0])
    x_shifts = signal.correlation_lags(ref_topplane.shape[1], stack_topplane.shape[1])
    xcorr[np.abs(y_shifts) > max_shift_y, :, :] = -np.inf
    xcorr[:, np.abs(x_shifts) > max_shift, :] = -np.inf

    # get indices of peak correlation
    max_y, max_x, max_z = np.unravel_index(np.argmax(xcorr), xcorr.shape)
    y_shift = y_shifts[max_y]
    x_shift = x_shifts[max_x]
    xcorr_best = xcorr[np.ix_(np.abs(y_shifts) <= max_shift_y, np.abs(x_shifts) <= max_shift, [max_z])]
    
    # shift matrices 
    if x_shift >= 0:
        stack = stack[:, :stack.shape[1]-x_shift]  # avoid ":-0"
        ref = ref[:, x_shift:]
    else:
        stack = stack[:, -x_shift:]
        ref = ref[:, :x_shift]
    
    if y_shift >= 0:
        stack = stack[:stack.shape[0]-y_shift]  # avoid ":-0"
        ref = ref[y_shift:]
    else:
        stack = stack[-y_shift:]
        ref = ref[:y_shift]

    # Step 2: Z offset estimation
    # do correlation broadcasting across Z axis, using all planes
    ref_norm = norm2d(ref)
    stack_norm = norm2d(stack)
    # this is actually a mean of 2D correlations for each plane
    corr = np.mean(ref_norm[..., np.newaxis] * stack_norm, axis=(0, 1, 2))

    # fit linear-offset gaussian to correlation across Z
    def gauss_offset_lin(z, loga, center, logsigma, m, b):
        gauss = np.exp(loga - ((z - center) / np.exp(logsigma)) ** 2)
        lin = m * z + b
        return gauss + lin
    
    try:
        popt, _, info = optimize.curve_fit(gauss_offset_lin, xdata=z_pos, ydata=corr, p0=(12, 0, 3, 0, 0),
                                        full_output=True)[:3]
        # compute R^2 as goodness-of-fit measure
        tss = np.sum((corr - np.mean(corr)) ** 2)
        rss = np.sum((info['fvec'] - np.mean(info['fvec'])) ** 2)
        r2 = 1 - rss / tss
        if r2 < 0.7:
            popt = None
    except RuntimeError:
        if bad_fit_behavior == 'warning':
            popt = None  # don't care if optimization failed, assume the fit is maximally bad
        else:
            raise BadFitError('Optimization failed')

    if popt is not None:
        z_shift_um = popt[1]
    else:
        if bad_fit_behavior == 'warning':
            logging.warning('Low goodness of fit; taking best tested point instead of using fit')
            z_shift_um = z_pos[np.argmax(corr)]
        else:
            raise BadFitError('Low goodness of fit')
    
    # convert to um
    # here we reverse x, y, and z shift since we're getting the offset of the stack, not
    # the amount we need to shift the stack. Also no Knobby weirdness.
    x_um = -x_shift * um_per_pixel['x']
    y_um = -y_shift * um_per_pixel['y']

    # get max shift for plot taking potential skipping odd rows into account
    x_extent = (max_shift + 0.5) * um_per_pixel['x']
    y_extent = (max_shift_y + 0.5) * um_per_pixel['y']

    if skip_odd:
        # change um_per_pixel to be accurate for the original movie
        um_per_pixel['y'] /= 2

    offset = make_um_df({'x': x_um, 'y': y_um, 'z': -z_shift_um}, pixel_size=um_per_pixel) 

    if plot:
        fig = plt.figure()
        if xcorr_best is not None:  # plot X/Y cross-correlation in top subplot
            gs = fig.add_gridspec(2, 1)
            xy_ax = fig.add_subplot(gs[0, 0])
            z_ax = fig.add_subplot(gs[1, 0])
            im = xy_ax.imshow(xcorr_best, extent=(-x_extent, x_extent, y_extent, -y_extent))
            xy_ax.plot(-x_um, -y_um, 'r.')
            xy_ax.set_title('Cross-correlation of best plane')
            xy_ax.set_xlabel('X shift (um)')
            xy_ax.set_ylabel('Y shift (um)')
            fig.colorbar(im)
        else:
            z_ax = fig.add_subplot()
        
        zaxis = np.arange(z_pos[-1], z_pos[0], 0.1)
        z_ax.plot(z_pos, corr, 'b.', label='data')
        if popt is not None:
            z_ax.plot(zaxis, gauss_offset_lin(zaxis, *popt), 'r', label='fitted curve')
        z_ax.legend()
        z_ax.set_xlabel('Z offset (um)')
        z_ax.set_ylabel('Correlation to reference')
        if top_n_planes is None:
            z_ax.set_title('Corr. of Dlx image to ref as function of z')
        else:
            z_ax.set_title(f'Corr. of top {top_n_planes} to ref as function of z')

        fig.tight_layout()
        plt.show()
    
    return offset


def get_daily_offsets_robust(mouse_id: Union[int, str], sess_ids: Union[Sequence[int], onp.Array1D[np.intp]],
                             method: Literal['direct', 'indirect'] = 'indirect', key_session: Optional[Union[int, date]] = None,
                             n_prev_to_match=5, verbose=False, allow_gaps=True, plot=True) -> ScaledDataFrame:
    """
    For a sequence of sessions (should be consecutive or at least monotonic in time), estimate the
    micron offset from each recording to the first through multiple applications of get_offset_of_stack_from_ref.
    
    Direct method:
     - offset-to-stack offset of the key session is computed. By default, this is the first session.
       (key_session has no effect if method != 'direct')
     - Each session's reference (which should be at the same position as the GCaMP recording) is matched to the key
       session's stack.

    Indirect method:
     - The offset of each session's stack from its reference recording is stored
     - Also, each session's reference is matched to N (up to n_prev_to_match) previous sessions' stacks.
       (n_prev_to_match has no effect if method != 'indirect')
     - The previous sessions' ref-to-stack offsets and the previously computed first-ref-to-other-ref offsets
       are used to obtain N first-ref-to-this-ref offset estimates.
     - This session's offset from the first is taken as the median of these estimates, and the cycle continues.

    Note: after a bug fix in the "direct" method, both methods should give comparable results.
    
    Using verbose=True is encouraged; this prints all N estimates for each session and the median, so that
    you can check that it is a reasonable median and increase n_prev_to_match (or otherwise correct) as necessary.
    Alternatively, use plot=True to see these estimates in a box plot.

    The output will have the recording dates as the index. If allow_gaps is true, no error will be raised if some
    sess_ids have no reference recording. This way, all references from a range of recording sessions can be 
    processed without worrying about days with multiple GCaMP recordings and session IDs but just one reference.
    """
    sess_dates: dict[int, date] = {} # collect dates for each reference recording so they can be used as the index
    # (assumes only one reference recording per day which should be true for us)

    for sess in sess_ids:
        for rec_type in ['learning_ppc_dlx', 'dlx_calibration']:  # use stack as backup for ref
            try:
                sessinfo = cma.SessionAnalysis(mouse_id, sess_id=int(sess), rec_type=rec_type)
            except RuntimeError as e:
                if e.args[0] == 'No .sbx files found':
                    if allow_gaps or rec_type == 'learning_ppc_dlx':
                        continue
                    else:
                        raise RuntimeError(f'No reference or stack for session {sess} and allow_gaps is False') from e
                else:
                    raise

            scan_day = sessinfo.scan_day
            if scan_day is None:
                raise RuntimeError(f'Could not determine scan day for session {sess}')
            sess_dates[int(sess)] = scan_day
            break
    
    sess_ids = list(sess_dates.keys())

    if method == 'direct':
        if key_session is None:
            key_session = sess_ids[0]
        
        if isinstance(key_session, date):
            key_sess_date = key_session
            key_session = None
            for sess, rec_date in sess_dates.items():
                if rec_date == key_sess_date:
                    key_session = sess
            if key_session is None:
                raise RuntimeError(f'None of the requested sessions match key session date {key_sess_date}')
        else:
            key_sess_date = sess_dates[key_session]
    else:
        key_session = sess_ids[0]
        key_sess_date = sess_dates[key_session]

    # Initialize ref-to-stack and ref-to-ref dataframes
    ref_to_stack_offset_key = get_offset_of_stack_from_ref(mouse_id, ref_sess=key_session, stack_sess=key_session)
    ref_to_stack_offset = make_um_df(np.empty((len(sess_ids), 3)), pixel_size=ref_to_stack_offset_key.um_per_pixel,
                                     index=list(sess_dates.values()))  # pre-allocate dataframe for all sessions
    ref_to_stack_offset.loc[key_sess_date, :] = ref_to_stack_offset_key.loc[0]

    refkey_to_ref_offset = ref_to_stack_offset - ref_to_stack_offset  # initialize as first to first = 0

    # for plotting box-and-whisker:
    all_refkey_to_ref: list[dict] = [
        {'date': key_sess_date, 'aligned_to': key_sess_date, 'x': 0.0, 'y': 0.0, 'z': 0.0}
    ]

    for i, (sess, rec_date) in enumerate(sess_dates.items()):
        if sess == key_session:
            continue

        if method == 'indirect':
            # compare to up to n_prev_to_match previous sessions
            all_prev_sessions = sess_ids[:i]
            prev_sessions = all_prev_sessions[-n_prev_to_match:]
            prev_dates = [sess_dates[other_sess] for other_sess in prev_sessions]

            these_ref0_to_refs = make_um_df(
                np.full((len(prev_sessions), 3), np.nan), pixel_size=refkey_to_ref_offset.um_per_pixel, index=prev_dates)

            # count number actually added to the dataframe, in case we have to skip some
            n_added = 0
            for other_sess in reversed(all_prev_sessions):
                if n_added >= n_prev_to_match:
                    break
                other_date = sess_dates[other_sess]

                # compute cross-session ref-to-stack offset
                try:
                    ref_to_stackprev = get_offset_of_stack_from_ref(
                        mouse_id, ref_sess=sess, stack_sess=other_sess, bad_fit_behavior='error')
                except BadFitError:
                    if verbose:
                        logging.warning(f'Bad fit between session {sess} and {other_sess}; skipping')
                    continue

                ref_to_stackprev.index = pd.Index([other_date])
                refprev_to_ref = ref_to_stack_offset.loc[[other_date], :] - ref_to_stackprev  # this ref from other session ref
                ref0_to_ref = refkey_to_ref_offset.loc[[other_date], :] + refprev_to_ref  # this ref from first session ref
                these_ref0_to_refs.loc[other_date, :] = ref0_to_ref.iloc[0]
                n_added += 1

                if plot:  # also save so we can plot all estimated offsets in the end
                    all_refkey_to_ref.append({
                        'date': rec_date, 'aligned_to': other_date,
                        'x': ref0_to_ref.x.item(), 'y': ref0_to_ref.y.item(), 'z': ref0_to_ref.z.item()
                    })

            # take median of offsets from ref 0
            med_ref0_to_ref = these_ref0_to_refs.median()

            if verbose:
                print(f'Offsets of session {sess} from session {key_session} based on previous {n_added} session(s):')
                print(these_ref0_to_refs)
                print('Median:')
                print(med_ref0_to_ref)

            refkey_to_ref_offset.loc[rec_date, :] = med_ref0_to_ref

            # compute offset of current stack from ref for use in future sessions
            stack_offset = get_offset_of_stack_from_ref(mouse_id, ref_sess=sess, stack_sess=sess)
            ref_to_stack_offset.loc[rec_date, :] = stack_offset.loc[0]
        
        elif method == 'direct':
            # match to key session
            ref_to_stackkey = get_offset_of_stack_from_ref(mouse_id, ref_sess=sess, stack_sess=key_session)
            refkey_to_ref = ref_to_stack_offset.loc[key_sess_date, :] - ref_to_stackkey.loc[0]  # this ref from key ref
            refkey_to_ref_offset.loc[rec_date, :] = refkey_to_ref
            if plot:
                all_refkey_to_ref.append({
                    'date': rec_date, 'aligned_to': key_sess_date,
                    'x': refkey_to_ref.x.item(), 'y': refkey_to_ref.y.item(), 'z': refkey_to_ref.z.item()
                })

        else:
            assert False, f'Unrecognized method {method}'
        
    # make relative to first session 
    if key_session != sess_ids[0]:
        ref0_to_ref_offset = refkey_to_ref_offset - refkey_to_ref_offset.loc[sess_dates[sess_ids[0]], :]
    else:
        ref0_to_ref_offset = refkey_to_ref_offset
    
    if plot:
        all_offsets_df = pd.DataFrame(all_refkey_to_ref)
        pd.plotting.boxplot(all_offsets_df, column=['x', 'y', 'z'], by='date', layout=(3, 1))
        
        fig = plt.gcf()
        for label in fig.axes[-1].get_xticklabels(which='major'):
            label.set(rotation=-60, rotation_mode='anchor', horizontalalignment='left', verticalalignment='center')

        for ax in fig.axes:
            ax.set_ylabel('Offset (um)')

        fig.suptitle(f'{mouse_id}: Estimated offsets from {sess_dates[key_session]}')
        plt.show()

    return ref0_to_ref_offset


def save_daily_offsets(mouse_id: Union[int, str], offsets: pd.DataFrame,
                       filename_fmt='{}_daily_offsets.csv', allow_overwrite=False):
    """
    Saves session offsets (e.g., those returned from get_daily_offsets_robust)
    to a csv file under <root data dir>/daily_offsets, where they fan be further edited by hand if necessary.
    filename_fmt is a format string for the filename under daily_offsets
        that takes mouse_id as the first argument.
    """
    offsets_dir = get_root_data_dir() / 'daily_offsets'
    offsets_dir.mkdir(exist_ok=True)
    csv_file = offsets_dir / filename_fmt.format(mouse_id)
    mode = 'w' if allow_overwrite else 'x'
    offsets.to_csv(csv_file, mode=mode)


def load_daily_offsets(mouse_id: Union[int, str], filename_fmt='{}_daily_offsets.csv') -> pd.DataFrame:
    """
    loads the .csv  that has the x, y and z offsets of each session
    returns a dataframe indexed by recording date with x/y/z offsets in um
    filename_fmt is a format string for the filename under daily_offsets
        that takes mouse_id as the first argument.
    """
    offsets_dir = get_root_data_dir() / 'daily_offsets' 
    csv_file = offsets_dir / filename_fmt.format(mouse_id)
    offset_df = pd.read_csv(csv_file, index_col=0, parse_dates=True, comment='#', usecols=lambda c: c != 'end')
    return offset_df


def load_offsets_for_sessions(
        mouse_id: Union[int, str], sess_ids: Sequence[Union[str, int]], rec_type='learning_ppc',
        tags: Union[Sequence[Optional[str]], None] = None, filename_fmt='{}_daily_offsets.csv', zero_first=True) -> ScaledDataFrame:
    """
    Load um offsets from a file, select entries corresponding to the given sessions of the given rec_type, and
    convert to a ScaledDataFrame that has the pixel size. Each recording must have the same X/Y pixel size.
    Returned DataFrame has the session names as indices and is in the same order as the sess_ids/[tags].
    """
    sess_names = make_sess_names(sess_ids, tags)

    # load offsets file here to fail early
    offsets_um_df = load_daily_offsets(mouse_id, filename_fmt)

    # load each SessionAnalysis to figure out how to index the offsets and convert from um to pixels
    rec_dates: list[date] = []
    um_per_pixel = None
    for sess_name in sess_names:
        sessinfo = cma.load_latest(mouse_id, sess_name, rec_type=rec_type, quiet=True)
        this_um_per_pixel = {
            'x': sessinfo.metadata['um_per_pixel_x'],
            'y': sessinfo.metadata['um_per_pixel_y'],
            'z': None}
        if um_per_pixel is None:
            um_per_pixel = this_um_per_pixel
        elif um_per_pixel != this_um_per_pixel:
            raise RuntimeError(f'Pixel resolution mismatch between first session and session {sess_name}')
        
        rec_date = sessinfo.scan_day
        if rec_date is None:
            raise RuntimeError(f'Could not determine scan day for session {sess_name}')
        rec_dates.append(rec_date)
    
    daily_offsets_um = make_um_df(offsets_um_df.loc[rec_dates, :].astype(float), pixel_size=um_per_pixel, index=sess_names)
    
    if zero_first:
        # ensure it is relative to the first requested session
        daily_offsets_um -= daily_offsets_um.iloc[0, :]

    return daily_offsets_um



# ----------- Main alignment / ROI registration functions ---------- #
# - align_templates: just align 2 recordings based on provided template images
# - register_ROIs: optionally align and then match ROIs between 2 recordings
# - align_templates_multiple: like align_templates but for N >= 2 recordings
# - register_ROIs_multiple: like register_ROIs but for N >= 2 recordings
# - align_templates_multisession: like align_templates_multisession but loading from SessionAnalysis objects
# - register_ROIs_multisession: like register_ROIs_multiple but loading from SessionAnalysis objects


class AlignOptions(TypedDict, total=False):
    """Arguments to tile_and_correct (not comprehensive)"""
    strides: tuple[int, ...]
    overlaps: tuple[int, ...]
    max_shifts: tuple[int, ...]
    shifts_opencv: bool
    upsample_factor_grid: int
    shifts_interpolate: bool
    max_deviation_rigid: int


def align_templates(
    template1: Union[onp.Array2D, Mapping[float, onp.Array2D]], 
    template2: Union[onp.Array2D, Mapping[float, onp.Array2D]], use_opt_flow=False,
    align_options: Optional[AlignOptions] = None, n_planes=1, border: Union[int, BorderSpec, Sequence[BorderSpec]] = 0,
    template2_shift_guess: tuple[Union[float, onp.Array1D[np.floating]], Union[float, onp.Array1D[np.floating]]] = (0., 0.)
    ) -> tuple[np.ndarray, np.ndarray]:
    """
    Do just the template alignment step of registerROIs. This is just a single iteration of the
    motion-correction algorithm (or optical flow, if use_opt_flow is True) with some defaults
    that help align images that are not highly similar. Does not require CNMF results.
    The direction is template2 is aligned to fit template1. Return values are x_remap, y_remap
    to be fed into cv2.remap in order to warp session 2 images or ROIs to fit session 1.
    n_planes (positive int): If != 1, separate planes along x axis before aligning.
    border: border to exclude when doing alignment
    template2_shift_guess: (Y, X) amount to shift each plane of template 2 before attempting alignment.
        The resulting remaps will include this shift.
        They can also be provided as 1-D arrays of length n_planes for individual-plane shifts.
    
    template1 and template2 can also be provided as mappings from plane positions in um to plane projections.
        If both are mappings, interpolation is used to adjust template1 to compute a
        mapping for each plane in template2. In this case, n_planes is ignored.

    Ouptput: (x_remap, y_remap) to be used in remap_image, etc.
    """
    if isinstance(template2, Mapping):
        n_planes = len(template2)
        plane_dims = next(iter(template2.values())).shape
        planes2 = template2.values()

        if isinstance(template1, Mapping):
            logging.debug('Interpolating planes from session 1 to create mapping for session 2')
            zs1 = sorted(template1.keys())
            zs_ext = [zs1[0] - 1] + zs1 + [zs1[-1] + 1]  # extend so that we don't extrapolate
            planes1_in = np.stack([template1[z] for z in [zs1[0]] + zs1 + [zs1[-1]]])
            plane_interpolator = interpolate.make_interp_spline(zs_ext, planes1_in, k=1)

            planes1 = [plane_interpolator(z) for z in template2]
        
        else:
            dims = (plane_dims[0], plane_dims[1] * n_planes)
            if template1.shape != dims:
                raise ValueError('Templates must have matching dimensions')

            planes1 = np.split(template1, n_planes, axis=1)
    else:
        dims = template2.shape

        if isinstance(template1, Mapping):
            n_planes = len(template1)
        
        if dims[1] % n_planes != 0:
            raise ValueError('Template width is not a multiple of the # of planes')
        
        planes2 = np.split(template2, n_planes, axis=1)

        if isinstance(template1, Mapping):
            planes1 = template1.values()
        else:  # both not mappings
            if template1.shape != dims:
                raise ValueError('Templates must have matching dimensions')

            planes1 = np.split(template1, n_planes, axis=1)
    
    if isinstance(border, int):
        border = BorderSpec.equal(border)

    if isinstance(border, BorderSpec):
        border = [border] * n_planes
    
    x_plane_remaps = []
    y_plane_remaps = []

    guess_y, guess_x = template2_shift_guess
    guesses_y = list(guess_y) if isinstance(guess_y, (np.ndarray, Sequence)) else [guess_y] * n_planes
    guesses_x = list(guess_x) if isinstance(guess_x, (np.ndarray, Sequence)) else [guess_x] * n_planes
    if len(guesses_x) != n_planes or len(guesses_y) != n_planes:
        raise ValueError('If provided as arrays, template2_shift_guess in x and y have length matching the # of planes')

    for k_plane, (plane1, plane2, plane_border, plane_guess_y, plane_guess_x) in enumerate(
        zip(planes1, planes2, border, guesses_y, guesses_x, strict=True)):
        plane_dims = plane1.shape
        plane_inds = tuple(np.arange(0., dim).astype(np.float32) for dim in plane_dims)

        if plane_guess_y != 0 or plane_guess_x != 0:
            # shift plane2 based on shift guess and adjust borders
            plane2 = shift_image(plane2, x_shift=float(plane_guess_x), y_shift=float(plane_guess_y))
            plane_border = plane_border.shifted(x_shift=plane_guess_x, y_shift=plane_guess_y)

        # get just non-blacked out center to compute transform
        center_slices = plane_border.slices(plane_dims)
        center1 = plane1[center_slices].copy()  # necessary to avoid mutating original array
        center2 = plane2[center_slices].copy()
        center_dims = center1.shape

        # scale center to range from 0 to 1
        center1 -= center1.min()
        center1 /= center1.max()
        center2 -= center2.min()
        center2 /= center2.max()

        if use_opt_flow:
            # don't think this is necessary
            # center1_norm = np.uint8(center1 * (center1 > 0) * 255)
            # center2_norm = np.uint8(center2 * (center2 > 0) * 255)
            flow = np.empty(center1.shape + (2,), dtype=np.float32)
            cv2.calcOpticalFlowFarneback(center1, center2, flow, 0.5, 3, 128, 3, 7, 1.5, 0)
            shifts_x_center = flow[:, :, 0]
            shifts_y_center = flow[:, :, 1]

            # repeat edge values to fill in border
            # we use the border of the shifted image...within the shifted image,
            # this tells us where to look in the original image to get the right values
            # (amount of shifts is corrected below)
            shifts_x_full = np.pad(shifts_x_center, plane_border.pad_widths(), 'edge')
            shifts_y_full = np.pad(shifts_y_center, plane_border.pad_widths(), 'edge')
        else:
            align_defaults: AlignOptions = {
                "strides": (16, 16),
                "overlaps": (16, 16),
                "max_shifts": (10, 10),
                "shifts_opencv": True,
                "upsample_factor_grid": 4,
                "shifts_interpolate": True,
                "max_deviation_rigid": 2
                # any other argument to tile_and_correct can also be used in align_options
            }

            if align_options is not None:
                # override defaults with input options
                align_defaults.update(align_options)
            align_options = align_defaults

            shifts = tile_and_correct(center2, center1, **align_options)[1]

            if align_options["max_deviation_rigid"] == 0:
                # repeat rigid shifts to size of the image
                assert isinstance(shifts, tuple)
                shifts_x_full = np.full(plane_dims, -shifts[1])
                shifts_y_full = np.full(plane_dims, -shifts[0])
            else:
                # piecewise - interpolate from patches to get shifts per pixel
                patch_centers = get_patch_centers(
                    center_dims, overlaps=align_options["overlaps"], strides=align_options["strides"],
                    shifts_opencv=align_options["shifts_opencv"],
                    upsample_factor_grid=align_options["upsample_factor_grid"])
                
                # account for border (again, these are centers within the shifted image)
                patch_centers = (np.array(patch_centers[0]) + plane_border.top,
                                 np.array(patch_centers[1]) + plane_border.left)
                patch_grid = tuple(len(centers) for centers in patch_centers)
                _sh_ = np.stack(shifts, axis=0)

                # reshape each shift vector to (Y, X) shape
                shifts_x = np.reshape(_sh_[:, 1], patch_grid, order='C').astype(np.float32)
                shifts_y = np.reshape(_sh_[:, 0], patch_grid, order='C').astype(np.float32)

                # interpolate, also filling in edge values
                shifts_x_full = interpolate_shifts(-shifts_x, patch_centers, plane_inds)
                shifts_y_full = interpolate_shifts(-shifts_y, patch_centers, plane_inds)

        y_grid, x_grid = np.meshgrid(*plane_inds, indexing='ij')
        x_grid += k_plane * plane_dims[1]  # account for the fact that we're on the nth plane
        # correct the amount of shifts based on the guess
        x_remap = (shifts_x_full + x_grid - plane_guess_x).astype(np.float32)
        y_remap = (shifts_y_full + y_grid - plane_guess_y).astype(np.float32)
        
        x_plane_remaps.append(x_remap)
        y_plane_remaps.append(y_remap)
    
    x_remap = np.concatenate(x_plane_remaps, axis=1)
    y_remap = np.concatenate(y_plane_remaps, axis=1)
    return x_remap, y_remap


def _get_common_border(
    template1: onp.Array2D | Mapping[float, onp.Array2D], template2: onp.Array2D | Mapping[float, onp.Array2D],
    border1: Sequence[BorderSpec] | BorderSpec | int, border2: Sequence[BorderSpec] | BorderSpec | int
    ) -> Sequence[BorderSpec] | BorderSpec:
    """
    Get the border(s) to use (possbily separate borders for each plane) when aligning template2 to template1"""
    if isinstance(template1, Mapping) and isinstance(template2, Mapping) and isinstance(border1, Sequence):
        # if both templates are mappings, interpolation will be used on template 1; 
        #   replace template 1 borders with scalar maximum
        border1 = BorderSpec.max(*border1)
    
    # now, if either border is a sequence, broadcast and take max
    if isinstance(border1, Sequence):
        if isinstance(border2, Sequence):
            if len(border1) != len(border2):
                raise ValueError(
                    f'Borders given for different # of planes ({len(border1)} vs. {len(border2)})')
            return [BorderSpec.max(b1, b2) for b1, b2 in zip(border1, border2)]
        else:
            return [BorderSpec.max(b1, border2) for b1 in border1]
    elif isinstance(border2, Sequence):
        return [BorderSpec.max(border1, b2) for b2 in border2]
    else:
        # if both are scalars, *keep* as scalar so it scales to the inferred # of planes
        return BorderSpec.max(border1, border2)


def align_templates_multiple(
        templates: Union[Sequence[onp.Array2D], Sequence[Mapping[float, onp.Array2D]]],
        borders: Optional[Sequence[Union[Sequence[BorderSpec], BorderSpec, int]]] = None,
        use_opt_flow=False, align_options: Optional[AlignOptions] = None, n_planes=1,
        yx_position_guesses: Union[onp.ToArray2D, None] = None) -> list[tuple[onp.Array2D, onp.Array2D]]:
    """
    Align a series of templates in an iterative fashion (1 to 2, 2 to 3, ..., n-1 to n).
    Returns a list of n-1 tuples (x_remap, y_remap) which can be passed on to register_ROIs_multiple.
    yx_position_guesses: relative position of each template in (y, x) image coordinates, used as a hint for alignment.
        Shape should be n_templates x 2 [x n_planes].
    """
    n_templates = len(templates)

    if borders is None:
        borders = [0] * n_templates
    
    if yx_position_guesses is None:
        yx_pos = np.zeros((n_templates, 2))
    else:
        yx_pos: onp.Array[onp.AtLeast2D] = np.asarray(yx_position_guesses)
        if yx_pos.shape[0] != n_templates:
            raise ValueError('Height of position guesses matrix does not match number of templates')
        if yx_pos.shape[1] != 2:
            raise ValueError('Width of position guesses matrix should be 2 (y, x)')
    
    # align each pair of sessions
    xy_remaps: list[tuple[np.ndarray, np.ndarray]] = []

    # always warp the first session, so it should be 'template2'
    for (template2, border2, pos2), (template1, border1, pos1) in pairwise(zip(templates, borders, yx_pos)):
        border = _get_common_border(template1, template2, border1, border2)

        # the guess is how to shift template 2, so we want to subtract its current position and add the position of template 1
        template2_shift_guess = (pos1[0] - pos2[0], pos1[1] - pos2[1])
        xy_remaps.append(align_templates(
            template1, template2, use_opt_flow=use_opt_flow, align_options=align_options,
            n_planes=n_planes, border=border, template2_shift_guess=template2_shift_guess))
    return xy_remaps


def align_templates_allpairs(
    templates: Union[Sequence[onp.Array2D], Sequence[Mapping[float, onp.Array2D]]], 
    borders: Optional[Sequence[Union[Sequence[BorderSpec], BorderSpec, int]]] = None,
    use_opt_flow=False, align_options: Optional[AlignOptions] = None, n_planes=1,
    yx_position_guesses: Union[onp.ToArray2D, None] = None,
    precomputed_remaps: Optional[Array5D[np.floating]] = None, precomputed_mask: Sequence[bool] = ()
    ) -> Array5D[np.floating]:
    """
    Align all pairs of given templates, similar to align_templates_multiple.
    The return value "remaps" is a 5-D NDArray of size (len(templates), len(templates)-1, 2) + templates[0].shape
    (assuming all templates have the same shape).
    remaps[i, j] contains the mapping for i -> j if i > j, i -> j+1 otherwise.
    Each entry remaps[i, j] contains the (x, y) mappings stacked in the first dimension.
    If precomputed_remaps is provided, should be a 5-D NDArray of the remaps between a subset of the given templates;
        these will not be recomputed. precomputed_mask should be provided along with it, indicating which of the templates
        were precomputed.

    The templates can also be provided as a sequence of mappings from plane positions in um to plane projections.
        In this case, all planes should be the same shape (borders should not be excluded). 
        Interpolation is used to produce a template for session j at appropriate Z positions to compute a
        planewise mapping for each session i. In this case, n_planes is ignored.
    """
    n_templates = len(templates)
    if n_templates == 0:
        raise ValueError('At least one template must be provided')

    if borders is None:
        borders = [0] * n_templates
    
    if precomputed_remaps is not None:
        # validate precomputed remaps
        if len(precomputed_mask) != n_templates:
            raise ValueError('precomputed_mask of same length as templates must be provided along with precomputed_remaps')
        if sum(precomputed_mask) != precomputed_remaps.shape[0]:
            raise ValueError('Total number of precomputed sessions does not match size of precomputed_remaps')
    
        precomputed_inds = [i for i in range(n_templates) if precomputed_mask[i]]
    else:
        precomputed_inds = []

    if yx_position_guesses is None:
        yx_pos = np.zeros((n_templates, 2))
    else:
        yx_pos: onp.Array2D = np.asarray(yx_position_guesses)
        if yx_pos.shape[0] != n_templates:
            raise ValueError('Height of position guesses matrix does not match number of templates')
        if yx_pos.shape[1] != 2:
            raise ValueError('Width of position guesses matrix should be 2 (y, x)')

    if isinstance(templates[0], Mapping):
        plane_shape = next(iter(templates[0].values())).shape
        if any(not isinstance(template, Mapping) or any(pl.shape != plane_shape for pl in template.values()) for template in templates):
            raise ValueError('If provided as mappings, each plane must have the same shape.')

        shape = (plane_shape[0], plane_shape[1] * len(templates[0]))  # here we assume all templates have the same number of planes
    else:
        shape = templates[0].shape
        if any(not isinstance(template, np.ndarray) or template.shape != shape for template in templates[1:]):
            raise ValueError('All templates must have the same shape')
    
    remaps = np.empty((n_templates, n_templates - 1, 2) + shape, dtype=np.float32)
    # like above, we call the "from" template template2 and the "to" template template1
    for i_from, (template2, border2, pos2) in enumerate(zip(templates, borders, yx_pos)):
        for to_ind, j_to in enumerate(chain(range(i_from), range(i_from + 1, n_templates))):
            if precomputed_remaps is not None and precomputed_mask[i_from] and precomputed_mask[j_to]:
                # reuse precomputed remap
                i_precomputed = precomputed_inds.index(i_from)
                j_precomputed = precomputed_inds.index(j_to)
                if j_precomputed > i_precomputed:
                    j_precomputed -= 1  # account for diagonal compression

                remaps[i_from, to_ind] = precomputed_remaps[i_precomputed, j_precomputed]
            else:
                template1 = templates[j_to]
                border1 = borders[j_to]

                # compute max borders between sessions 1 and 2, potentially for each plane
                border = _get_common_border(template1, template2, border1, border2)

                # the guess is how to shift template 2, so we want to subtract its current position and add the position of template 1
                pos1 = yx_pos[j_to]
                template2_shift_guess = (pos1[0] - pos2[0], pos1[1] - pos2[1])

                logging.debug(f'Computing a map from {i_from} to {j_to}')
                this_remap = align_templates(
                    template1, template2, use_opt_flow=use_opt_flow, align_options=align_options,
                    n_planes=n_planes, border=border, template2_shift_guess=template2_shift_guess
                )
                remaps[i_from, to_ind] = this_remap
    return remaps


@dataclass
class RemapMatchingInfo:
    """Data needed to match remap results"""
    sess_name: str
    metadata: dict[str, Any]
    params: cmp.UpToMcorrParamStruct


def get_indices_of_matching_remaps(
    mapping_path: str, matching_info: Sequence[RemapMatchingInfo], 
    after_realigning_planes: bool) -> onp.Array1D[np.integer]:
    """
    Look for each given session in the given mappings file, checking up to MCORR params to ensure
    that compatible templates were used. Returns a list with the index of each session in the file,
    or -1 if it was not found.
    
    after_realigning_planes, which marks whether the mappins is done after undoing motion correction
    offset between planes, must match what is saved in the 'after_realign' field (default false). 
    """
    indices = np.full(len(matching_info), -1)
    with np.load(mapping_path) as mapping_f:
        if 'params' not in mapping_f:
            logging.info(f'Mapping file {os.path.split(mapping_path)[1]} has no saved params; skipping')
            return indices

        is_after_realign = mapping_f.get('after_realign', False)
        if is_after_realign != after_realigning_planes:
            return indices

        for i, info in enumerate(matching_info):
            name_matches = np.flatnonzero(info.sess_name == mapping_f['sess_names'])
            for match_ind in name_matches:
                # compare saved params
                params_saved = cmp.UpToMcorrParamStruct.model_validate_json(mapping_f['params'][match_ind])
                if params_saved.do_params_match(info.params, info.metadata):
                    indices[i] = match_ind
                    break
    return indices


def load_remaps_with_indices(mapping_path: str, indices: Union[Sequence[int], onp.Array1D[np.integer]]) -> Array5D[np.floating]:
    """Load remap data with the given indices from the npz file"""
    # get correct row/column indices, given the diagonal is skipped
    row_inds = np.tile(np.asarray(indices)[:, np.newaxis], (1, len(indices)-1))
    col_inds = np.empty_like(row_inds)
    for i, ind in enumerate(indices):
        ci = np.concatenate([indices[:i], indices[i+1:]])
        ci[ci >= ind] -= 1
        col_inds[i, :] = ci

    with np.load(mapping_path) as mapping_f:
        return mapping_f['xy_remaps'][row_inds, col_inds, ...]


def load_remaps_allpairs(mapping_path: str, sess_names: Sequence[str]) -> tuple[Sequence[bool], Array5D[np.floating]]:
    """
    Load x/y mappings from an npz file, between the sessions specified in sess_names.
    The result is of shape from_session x to_session x (x,y) x source_x x source_y.
    Also, self-mappings are excluded, so mappings[i, j] is i -> j if j < i but i -> j+1 if j >= i.
    Returns (b_found, mappings) where b_found[i] is true if the i'th session was found in the file.

    Since it does not check for matching parameters, this function should be use only when we
    are certain that this is the correct file, e.g. when reloading remaps after alignment
    when the remap path (with date string) is saved with the results.
    """
    with np.load(mapping_path) as mapping_f:
        if np.array_equal(mapping_f['sess_names'], sess_names):
            b_found = [True] * len(sess_names)
            xy_remaps = mapping_f['xy_remaps']
        else:
            file_sess_names = list(mapping_f['sess_names'])
            b_found = [name in file_sess_names for name in sess_names]
            file_sess_inds = [file_sess_names.index(name) for name, found in zip(sess_names, b_found) if found]

            # rebuild mapping matrix by selectively copying from file
            xy_remaps = np.empty_like(mapping_f['xy_remaps'],
                                      shape=(len(file_sess_inds), len(file_sess_inds)-1) + mapping_f['xy_remaps'].shape[2:])
            for i, ind1 in enumerate(file_sess_inds):
                for j, ind2 in enumerate(file_sess_inds[:i] + file_sess_inds[i+1:]):  # j = index when excluding self-mapping
                    xy_remaps[i, j, ...] = mapping_f['xy_remaps'][ind1, ind2 if ind2 < ind1 else ind2-1]

    return b_found, xy_remaps


def compute_flat_remaps_for_sessions(
        mouse_id: Union[int, str], sess_ids: Sequence[Union[int, str]], rec_type='learning_ppc',
        tags: Union[Sequence[Optional[str]], None] = None, rigid_offsets: Optional[ScaledDataFrame] = None,
        max_initial_shift=50, max_additional_shift=10, max_deviation_rigid=6, projection_params: Optional[Union[str, dict]] = None,
        precomputed_remaps: Optional[Array5D[np.floating]] = None, precomputed_mask: Sequence[bool] = (),
        after_realigning_planes=True) -> Array5D[np.floating]:
    """
    Compute all the flat (non-planewise) remaps between pairs of given sessions,
    combining with any precomputed remaps that are provided.
    """
    sess_names = make_sess_names(sess_ids, tags)

    logging.info('Loading z-stack for each session')
    templates, borders = get_zmax_templates_and_borders_multisession(
        mouse_id, sess_names, rec_type=rec_type, include_dead_pixel_border=True, projection_params=projection_params,
        after_realigning_planes=after_realigning_planes)

    if rigid_offsets is not None:
        logging.info('Using saved rigid X/Y offsets')
        yx_pos_df = rigid_offsets.loc[sess_names, :]
    else:
        logging.info('Estimating rigid X/Y offsets')
        yx_pos_df = guess_yx_positions_multiple(templates, borders=borders, max_shift=max_initial_shift)
        
    yx_position_guesses = yx_pos_df.loc[:, ['y', 'x']].to_pixels().to_numpy()

    # compute every pair
    logging.info('Estimating nonrigid X/Y mappings')
    align_options = AlignOptions(
        max_shifts=(max_additional_shift, max_additional_shift),
        max_deviation_rigid=max_deviation_rigid)

    return align_templates_allpairs(
        templates, borders, align_options=align_options, yx_position_guesses=yx_position_guesses,
        precomputed_remaps=precomputed_remaps, precomputed_mask=precomputed_mask)


def compute_planewise_remaps_for_sessions(
        mouse_id: Union[int, str], sess_ids: Sequence[Union[int, str]], rec_type='learning_ppc',
        tags: Union[Sequence[Optional[str]], None] = None, rigid_offsets: Optional[ScaledDataFrame] = None,
        max_initial_shift=50, max_additional_shift=10, max_deviation_rigid=6, projection_params: Optional[Union[str, dict]] = None,
        precomputed_remaps: Optional[Array5D[np.floating]] = None, precomputed_mask: Sequence[bool] = (),
        use_rigid_offsets_for_yx_guess=False, use_maxproj_for_yx_guess=False,
        after_realigning_planes=True) -> Array5D[np.floating]:
    """
    Compute all the planewise remaps between pairs of given sessions, combining with any precomputed
    remaps that are provided. If rigid_offsets is not given, assumes all sessions are aligned in Z.
    """
    sess_names = make_sess_names(sess_ids, tags)

    if rigid_offsets is None or 'z' not in rigid_offsets:
        logging.warning('Z offsets not provided - assuming sessions are aligned in Z')
        z_positions = np.zeros(len(sess_ids))
    else:
        z_positions = rigid_offsets.to_um().loc[sess_names, 'z'].to_numpy()

    # load mapping from Z position in um to plane projection for each session
    templates, borders = get_z_mapping_templates_and_borders_multisession(
        mouse_id, sess_names, z_positions, rec_type=rec_type, projection_params=projection_params,
        include_dead_pixel_border=True, after_realigning_planes=after_realigning_planes)
    
    if rigid_offsets is not None and use_rigid_offsets_for_yx_guess:
        logging.info('Using saved rigid X/Y offsets')
        yx_pos_df = rigid_offsets.loc[sess_names, :]
        yx_position_guesses = yx_pos_df.loc[:, ['y', 'x']].to_pixels().to_numpy()
    else:
        logging.info('Estimating rigid X/Y offsets')
        
        if use_maxproj_for_yx_guess:
            templates_zmax = [np.max(list(sess_template.values()), axis=0) for sess_template in templates]
            borders_zmax = [BorderSpec.max(*sess_borders) for sess_borders in borders]
            position_df = guess_yx_positions_multiple(templates_zmax, borders=borders_zmax, max_shift=max_initial_shift)
            yx_position_guesses = position_df.loc[:, ['y', 'x']].to_pixels().to_numpy()

        else:
            # get shift for each plane
            yx_pos_dfs = guess_yx_positions_planewise(templates, borders=borders, max_shift=max_initial_shift)
            # concatenate in 3rd dimension
            yx_position_guesses = np.stack(
                [yx_pos_df.loc[:, ['y', 'x']].to_pixels().to_numpy() for yx_pos_df in yx_pos_dfs], axis=2)
    

    # compute every pair
    logging.info('Estimating nonrigid X/Y mappings (planewise)')
    align_options = AlignOptions(
        max_shifts=(max_additional_shift, max_additional_shift),
        max_deviation_rigid=max_deviation_rigid)

    return align_templates_allpairs(
        templates, borders, align_options=align_options, yx_position_guesses=yx_position_guesses,
        precomputed_remaps=precomputed_remaps, precomputed_mask=precomputed_mask)


def load_or_compute_remaps_for_sessions(
        mouse_id: Union[int, str], sess_ids: Sequence[Union[int, str]], rec_type='learning_ppc',
        tags: Union[Sequence[Optional[str]], None] = None, grouptag: Optional[str] = None,
        uuids: Optional[Sequence[Optional[str]]] = None, use_saved_mappings: Optional[bool] = None,
        # the remaining options are only relevant if computing mappings
        save_mappings_with_grouptag=False, rigid_offsets: Optional[ScaledDataFrame] = None,
        use_rigid_offsets_for_yx_guess=False, max_initial_shift=50, max_additional_shift=10, max_deviation_rigid=6,
        projection_params: Optional[Union[str, dict]] = None, planewise=True, after_realigning_planes=True
        ) -> tuple[Array5D[np.floating], str]:
    """
    Helper to load nonrigid mappings between sessions for the given sessions or compute them if they
    are not saved. If computing mappings, rigid_offsets will be used for the initial guesses if it is not None.
    See register_ROIs_multisession_3D for the other parameters.
    See load_remaps_allpairs for the format of the returned mappings array.

    If UUIDs are specified for each session, these are selected to get the correct params to match
        with saved params in matchings files; otherwise, the current parameters in the latest files are used.

    use_saved_mappings is a ternary flag:
        - If False, skips trying to load and just computes the mappings
        - If True, only loads and errors if they are not available
        - If None (default), tries to load, and computes if they are not available.

    Returns (mappings, mappings_file_path)
    """
    sess_names = make_sess_names(sess_ids, tags)

    if uuids is None:
        uuids = [None] * len(sess_names)

    processed_dir = get_processed_dir(mouse_id, rec_type=rec_type)
    alignment_dir = os.path.join(processed_dir, 'alignment')

    planewise_str = 'planewise_' if planewise else ''
    untagged_fn_pattern = f'{mouse_id}_session_mappings_{planewise_str}%dt.npz'
    tagged_fn_pattern = f'{mouse_id}_{grouptag}_session_mappings_{planewise_str}%dt.npz' if grouptag else None

    mappings_found = [False] * len(sess_names)
    xy_remaps = None

    # gather data needed to tell whether mappings match (and to save at the end)
    matching_info: list[RemapMatchingInfo] = []
    for sess_name, uuid in zip(sess_names, uuids):
        sessinfo = cma.load_latest(mouse_id, sess_name, rec_type=rec_type)
        if uuid is not None:
            sessinfo.select_cnmf_run(uuid, quiet=True, save=False)
        matching_info.append(RemapMatchingInfo(sess_name=sess_name, metadata=sessinfo.metadata, params=sessinfo.params))

    if not os.path.exists(alignment_dir):
        logging.info('Alignment dir not found; creating')
        os.mkdir(alignment_dir)
    elif use_saved_mappings is False:
        logging.info('Not trying to load mappings since use_saved_mappings is false')
    else:
        # check files to find which has (the most) matching sessions, including params - start with tagged, then untagged
        files_to_check = get_all_timestamped_files(alignment_dir, untagged_fn_pattern)
        if tagged_fn_pattern is not None:
            files_to_check = get_all_timestamped_files(alignment_dir, tagged_fn_pattern) + files_to_check

        if len(files_to_check) == 0:
            logging.warning('No saved mappings found')
        else:
            logging.info('Looking for saved nonrigid X/Y mappings between every pair of sessions')
            inds_per_file = np.zeros((len(files_to_check), len(sess_names)), dtype=int)
            for i, file in enumerate(files_to_check):
                inds_per_file[i, :] = get_indices_of_matching_remaps(file, matching_info, after_realigning_planes)

            # find the file with the most matching sessions
            n_found_per_file = np.sum(inds_per_file != -1, axis=1)
            best_file_ind = np.argmax(n_found_per_file)
            n_found = n_found_per_file[best_file_ind]
            mappings_found = inds_per_file[best_file_ind] != -1

            if n_found == 0:
                logging.warning('None of the requested sessions had matching saved mappings')
                xy_remaps = None
            else:
                mapping_load_path = files_to_check[best_file_ind]
                logging.info(f'Loading mappings from {mapping_load_path}')
                xy_remaps = load_remaps_with_indices(mapping_load_path, inds_per_file[best_file_ind, mappings_found])

                if n_found == len(sess_names):
                    return xy_remaps, mapping_load_path
                else:
                    logging.warning('The following sessions did not have matching saved mappings: ' +
                    ', '.join([sess for sess, found in zip(sess_names, mappings_found) if not found]))

    # if we're here, not all mappings were found.
    if use_saved_mappings:
        raise RuntimeError('Failed to load mappings and use_saved_mappings is true, so not computing')
    elif use_saved_mappings is None:
        logging.info('Computing mappings for any/all missing sessions')
    
    if planewise:
        xy_remaps = compute_planewise_remaps_for_sessions(
            mouse_id, sess_names, rec_type=rec_type, rigid_offsets=rigid_offsets, use_rigid_offsets_for_yx_guess=use_rigid_offsets_for_yx_guess,
            max_initial_shift=max_initial_shift, max_additional_shift=max_additional_shift, max_deviation_rigid=max_deviation_rigid,
            projection_params=projection_params, precomputed_remaps=xy_remaps, precomputed_mask=mappings_found, after_realigning_planes=after_realigning_planes
        )
    else:
        xy_remaps = compute_flat_remaps_for_sessions(
            mouse_id, sess_names, rec_type=rec_type, rigid_offsets=rigid_offsets if use_rigid_offsets_for_yx_guess else None,
            max_initial_shift=max_initial_shift, max_additional_shift=max_additional_shift, max_deviation_rigid=max_deviation_rigid,
            projection_params=projection_params, precomputed_remaps=xy_remaps, precomputed_mask=mappings_found, after_realigning_planes=after_realigning_planes
        )

    # save for next time
    logging.info('Saving X/Y mappings')

    save_file_pattern = tagged_fn_pattern if tagged_fn_pattern and save_mappings_with_grouptag else untagged_fn_pattern
    mapping_save_path = os.path.join(alignment_dir, make_timestamped_filename(save_file_pattern))
    # serialize params from each session to save along with names
    ser_params = [info.params.serialize_params(stage=cmp.AnalysisStage.MCORR, pretty=False) for info in matching_info]

    np.savez(
        mapping_save_path, xy_remaps=xy_remaps, sess_names=np.array(sess_names), params=np.array(ser_params),
        after_realign=np.array(after_realigning_planes))
    return xy_remaps, mapping_save_path


def align_templates_multisession(
        mouse_id: int, sess_ids: Sequence[int], rec_type='learning_ppc',
        tags: Union[str, Sequence[Optional[str]], None] = None,
        align_options: Optional[AlignOptions] = None, use_opt_flow=False, template_params: Optional[dict] = None,
        yx_position_guesses: Union[Sequence, np.ndarray, None] = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Just align templates (projections) from the given sessions, in an iterative fashion (1 to 2, 2 to 3, ..., n-1 to n).
    Does not require CNMF results. Returns a list of n-1 tuples (x_remap, y_remap) which can be passed on to register_ROIs_multiple.
    template_params defaults to {'type': 'mean', 'norm_medw': 25}.
    yx_position_guesses: relative position of each session in (y, x) image coordinates, used as a hint for alignment.
        Shape should be n_sessions x 2.
    """
    if isinstance(tags, (str, type(None))):
            tags = [tags] * len(sess_ids)
        
    if template_params is None:
        template_params = {'type': 'mean', 'norm_medw': 25}
    
    if align_options is not None and 'use_opt_flow' in align_options:
        raise ValueError('"use_opt_flow" in align_options is no longer supported; pass as a separate argument')

    # make template for each session
    templates: list[np.ndarray] = []
    n_planes = None
    borders: list[BorderSpec] = []

    for sess_id, tag in zip(sess_ids, tags):
        # load existing analysis object
        info = cma.load_latest(mouse_id=mouse_id, sess_id=sess_id, rec_type=rec_type, tag=tag)
        if n_planes is None:
            n_planes = info.metadata['num_planes']
        elif n_planes != info.metadata['num_planes']:
            raise RuntimeError(f'Mismatch in number of planes in session {sess_id}{tag or ""}')
        
        if info.mc_result is None:
            raise RuntimeError(f'Motion correction not done in session {sess_id}{tag or ""}')
        borders.append(BorderSpec.max(*info.mc_result.border_asym))
        templates.append(info.get_projection_for_seed(**template_params)[0])
    assert n_planes is not None, 'No sessions processed'

    return align_templates_multiple(
        templates, borders, use_opt_flow=use_opt_flow, align_options=align_options, n_planes=n_planes,
        yx_position_guesses=yx_position_guesses)


def guess_yx_positions_multiple(
    templates: Sequence[np.ndarray], max_shift=50, borders: Optional[Sequence[Union[BorderSpec, int]]] = None
    ) -> ScaledDataFrame:
    """
    Use rigid correction with generous max shift to get an initial estimate of relative X/Y 
    offsets of a sequence of templates. The output is a len(templates) x 2 matrix of relative
    positions (in pixels) that can be used as an input to align_templates_multiple, etc.
    """
    align_options = AlignOptions(max_shifts=(max_shift, max_shift), max_deviation_rigid=0)
    xy_remaps = align_templates_multiple(templates, borders, use_opt_flow=False, align_options=align_options, n_planes=1)

    # collect results into matrix; take advantage of the fact that the remap matrices are uniform except for the offset
    # and the entry at (0, 0) has no offset.
    pos_guesses = [np.array([0., 0.])]
    for x_remap, y_remap in xy_remaps:
        # subtract guessed offset of last one relative to next one from position of last one
        pos_guesses.append(pos_guesses[-1] - np.array([y_remap[0, 0], x_remap[0, 0]]))
    
    return make_pixel_df(pos_guesses, dim_names=['y', 'x'])


def guess_yx_positions_planewise(
    template_mappings: Sequence[Mapping[float, onp.Array2D[np.floating]]], max_shift=50,
    borders: Optional[Sequence[Union[Sequence[BorderSpec], BorderSpec, int]]] = None) -> list[ScaledDataFrame]:
    """Compute separate estimate of rigid X/Y offsets for each plane"""
    if len(template_mappings) == 0:
        raise ValueError('Must input at least one template mapping')
    
    n_planes = len(template_mappings[0])
    if any(len(mapping) != n_planes for mapping in template_mappings[1:]):
        raise ValueError('All template mappings must have the same number of planes')
    
    # do the planewise rigid alignment
    align_options = AlignOptions(max_shifts=(max_shift, max_shift), max_deviation_rigid=0)
    xy_remaps = align_templates_multiple(template_mappings, borders, use_opt_flow=False, align_options=align_options)

    # extract rigid shift for each plane
    pos_guesses = [[np.array([0., 0.])] for _ in range(n_planes)]
    for x_remap, y_remap in xy_remaps:
        plane_x_remaps = np.split(x_remap, n_planes, axis=1)
        plane_y_remaps = np.split(y_remap, n_planes, axis=1)
        for k_plane, (plane_x_remap, plane_y_remap) in enumerate(zip(plane_x_remaps, plane_y_remaps)):
            # assume that the width of each remap matrix = the plane width (should always be true)
            x_offset = plane_x_remap.shape[1] * k_plane
            # subtract guessed offset of last one relative to next one from position of last one
            pos_guesses[k_plane].append(pos_guesses[k_plane][-1] - np.array([plane_y_remap[0, 0], plane_x_remap[0, 0] - x_offset]))
    
    return [make_pixel_df(pos, dim_names=['y', 'x']) for pos in pos_guesses]


@dataclass
class RegisterROIsResults:
    """Return value type for register_ROIs"""
    matched1: list[int]    # ROIs in first set that matched with other set
    unmatched1: list[int]  # ROIs in first set that did not match
    matched2: list[int]
    unmatched2: list[int]
    performance: dict[str, float]
    costs: onp.Array1D[np.floating]  # costs of matches (same length as matched1, matched2)
    A1: sparse.csc_matrix  # First set of ROIs (unchanged)
    A2: sparse.csc_matrix  # Second set of ROIs after mapping to first image (if align_flag==True)
    # in x_remap and y_remap, None indicates that there was no remapping done, while NA means the data is missing.
    x_remap: Union[Optional[np.ndarray], NAType] = pd.NA  # x-values of pixel remap function
    y_remap: Union[Optional[np.ndarray], NAType] = pd.NA  # y-values of pixel remap function
    A2_orig: Optional[sparse.csc_matrix] = None  # Second set of ROIs (unchanged)
    components_used: Optional[onp.Array1D[np.integer]]  = None  # which of original components were used for registration


def compute_ROI_distance(
    A1: sparse.csc_matrix, A2: sparse.csc_matrix, dims: tuple[int, ...], com1: Optional[np.ndarray] = None, com2: Optional[np.ndarray] = None,
    thr_method: Literal['nrg', 'max'] = 'max', thr=0., max_dist=10., A1_has_comp_per_plane: Optional[onp.Array2D[np.bool_]] = None,
    do_thr_A1=True, do_thr_A2=True, include_distance_in_cost=False) -> onp.Array2D[np.floating]:
    """Compute cost matrix for ROI matches, to use in Hungarian algorithm-based methods"""
    A1 = sparse.csc_matrix(A1, copy=do_thr_A1)  # must make a copy if we are thresholding
    A2 = sparse.csc_matrix(A2, copy=do_thr_A2)

    if com1 is None:
        com1 = my_com(A1, *dims)

    if com2 is None:
        com2 = my_com(A2, *dims)

    # apply threshold (also for output)
    A_tr: list[sparse.csc_matrix] = []

    for A, do_thr in zip([A1, A2], [do_thr_A1, do_thr_A2]):
        if do_thr and A.dtype.kind != 'b':  # (if not already binary)
            footprint_utils.threshold_sparse_footprints_inplace(A, method=thr_method, thr=thr)
            A_tr.append(A > 0)
        else:
            A_tr.append(A)

    return distance_masks_per_plane(
        A_tr, (com1, com2), max_dist, use_comp_per_plane=(A1_has_comp_per_plane,), include_distance_in_cost=include_distance_in_cost)[0]


def register_ROIs(
    A1: MaybeSparse, A2: MaybeSparse, dims: tuple[int, ...], template1: Optional[np.ndarray] = None, template2: Optional[np.ndarray] = None,
    align_flag=True, xy_remap: Optional[tuple[np.ndarray, np.ndarray]] = None, com1: Optional[np.ndarray] = None, com2: Optional[np.ndarray] = None,
    D: Optional[list[np.ndarray]] = None, D_pow: Optional[np.ndarray] = None, thr_method: Literal['nrg', 'max'] = 'max', thr=0., use_opt_flow=False,
    thresh_cost=.7, max_dist=10., print_assignment=False, align_options: Optional[AlignOptions] = None, n_planes=1, border: Union[BorderSpec, int] = 0,
    template2_shift_guess: tuple[float, float] = (0, 0), A1_has_comp_per_plane: Optional[onp.Array2D[np.bool_]] = None,
    do_thr_A1=True, do_thr_A2=True) -> RegisterROIsResults:
    """
    See caiman.base.rois.register_ROIs for documentation
    Modified to return both A1 (filtered taking max_thr or nrg_thr into account) and A2.
    xy_remap: tuple of (x_remap, y_remap) to map template2 onto template1.
        If provided, skips registration step but uses these to map A2.
    n_planes (positive int): if not equal to 1, separate planes along x axis before doing registration.
    border: border to exclude when doing registration
    D_pow_A2: if specified, raise distances (which are in range [0, 1]) to this power (should broadcast with D)
    if A1_has_comp_per_plane is given, uses an algorithm that only considers pixels of A2 in planes
        in which A1 has nonzero pixels (for each cell)
    do_thr_A1, do_thr_A2: set to false to skip thresholding and use non-binary values (weighted Jaccard)
    """
    A1 = sparse.csc_matrix(A1)
    A2 = sparse.csc_matrix(A2)
    
    if xy_remap is None and align_flag and (template1 is not None and template2 is not None):
        if template1 is None or template2 is None:
            logging.warning('Templates not provided - skipping alignment')
        else:
            # first align ROIs from session 2 to the template from session 1
            xy_remap = align_templates(template1, template2, use_opt_flow=use_opt_flow,
                                        align_options=align_options, n_planes=n_planes, border=border,
                                        template2_shift_guess=template2_shift_guess)

    if xy_remap is not None:
        # Build new A2 by remapping each ROI
        A2_aligned = footprint_utils.map_footprints(A2, xy_remap)
    else:
        A2_aligned = A2

    if D is None:
        d = compute_ROI_distance(
            A1, A2_aligned, dims=dims, com1=com1, com2=com2, thr_method=thr_method, thr=thr,
            max_dist=max_dist, A1_has_comp_per_plane=A1_has_comp_per_plane, do_thr_A1=do_thr_A1, do_thr_A2=do_thr_A2)
    else:
        d = D[0]

    if D_pow is not None:
        d = d ** D_pow

    # find best matches between A1 and A2 by solving linear sum assignment problem
    matches, costs = find_matches([d], print_assignment=print_assignment)
    matches = matches[0]
    costs = np.asarray(costs[0])

    # store indices
    idx_tp = np.flatnonzero(costs < thresh_cost)
    matched_ROIs1 = list(matches[0][idx_tp])     # ground truth
    matched_ROIs2 = list(matches[1][idx_tp])     # algorithm - comp
    non_matched1 = list(np.setdiff1d(range(d.shape[0]), matches[0][idx_tp]))
    non_matched2 = list(np.setdiff1d(range(d.shape[1]), matches[1][idx_tp]))

    # compute precision and recall
    performance = compute_matching_performance(d.shape[0], d.shape[1], len(idx_tp))

    return RegisterROIsResults(
        matched1=matched_ROIs1,
        matched2=matched_ROIs2,
        unmatched1=non_matched1,
        unmatched2=non_matched2,
        performance=performance,
        costs=costs[idx_tp],
        A1=A1,
        A2_orig=A2,
        A2=A2_aligned,
        x_remap=xy_remap[0] if xy_remap else None,
        y_remap=xy_remap[1] if xy_remap else None,
    )

def register_ROIs_multiple(
        A: Sequence[MaybeSparse],
        dims: tuple[int, int],
        templates: Optional[Sequence[np.ndarray]] = None,
        align_flag=True,
        max_thr: float = 0,
        use_opt_flow=False,
        thresh_cost=.7,
        max_dist=10,
        align_options: Optional[AlignOptions] = None,
        xy_remaps: Optional[Sequence[tuple[np.ndarray, np.ndarray]]] = None,
        n_planes=1,
        borders: Optional[Sequence[Union[BorderSpec, int]]] = None,
        yx_position_guesses: Union[Sequence, np.ndarray, None] = None
        ) -> tuple[MaybeSparse, np.ndarray, list[np.ndarray], list[dict[str, float]], list[tuple], list[np.ndarray]]:
    """
    Register ROIs across multiple sessions using an intersection over union metric
    and the Hungarian algorithm for optimal matching. Registration occurs by 
    aligning session 1 to session 2, keeping the union of the matched and 
    non-matched components to register with session 3 and so on.

    Args:
        A: list of ndarray or csc_matrix matrices # pixels x # of components
           ROIs from each session

        dims: list or tuple
            dimensionality of the FOV

        templates: list of ndarray matrices of size dims
            templates from each session

        align_flag: bool
            align the templates before matching (false if templates are not provided)

        max_thr: scalar
            max threshold parameter before binarization    

        use_opt_flow: bool
            use dense optical flow to align templates

        thresh_cost: scalar
            maximum distance considered

        max_dist: scalar
            max distance between centroids
        
        align_options: Optional[dict]
            motion correction options to override defaults for alignment in register_ROIs
            (only used if use_opt_flow is false)
        
        xy_remaps: Optional[list[tuple[ndarray, ndarray]]]
            list of pre-computed alignment maps, should be 1 less than the number of sessions, to
            bypass computing alignment
        
        n_planes: int
            number of planes for each session, used to divide images along X axis before registration
        
        borders: Sequence[Union[BorderSpec, int]]
            size of borders to ignore around each plane, across sessions. If a sequence of length 1 is
            passed, it is repeated for all sessions. Used for registration.
        
        yx_position_guesses: relative position of each template in (y, x) image coordinates, used as a hint for alignment.
            Shape should be n_templates x 2

    Returns:
        A_union: csc_matrix # pixels x # of total distinct components
            union of all kept ROIs 

        assignments: ndarray int of size # of total distinct components x # sessions
            element [i,j] = k if component k from session j is mapped to component
            i in the A_union matrix. If there is no much the value is NaN

        matchings: list of lists
            matchings[i][j] = k means that component j from session i is represented
            by component k in A_union

    """
    logger = logging.getLogger("caiman")

    if align_options is not None and 'use_opt_flow' in align_options:
        raise ValueError('"use_opt_flow" no longer supported in align_options; pass as a separate argument')

    n_sessions = len(A)
    if n_sessions <= 1:
        raise ValueError('number of sessions must be greater than 1')

    if xy_remaps is not None:
        if len(xy_remaps) != n_sessions - 1:
            raise ValueError('xy_remaps should have length 1 less than the # of sessions')
        xy_remaps_in = xy_remaps
        align_flag = False
    else:
        xy_remaps_in = [None] * (n_sessions - 1)

    # Do alignment on sequence if needed/requested
    if align_flag:
        if templates is None:
            logging.warning('Templates not provided - skipping alignment')
            align_flag = False
        elif len(templates) != n_sessions:
            raise ValueError('templates should have length equal to the # of sessions')
        else:
            xy_remaps_in = align_templates_multiple(
                templates, borders, use_opt_flow=use_opt_flow, align_options=align_options, n_planes=n_planes,
                yx_position_guesses=yx_position_guesses)

    # Do ROI matching on each pair
    A_union = deepcopy(A[0])
    matchings: list[np.ndarray] = []
    costs: list[np.ndarray] = []
    all_performance: list[dict[str, float]] = []
    xy_remaps_out: list[tuple] = []  # mappings from n-1 to n for n in range(1, n_sessions)

    # add null values for first session to matchings and costs
    matchings.append(np.arange(A_union.shape[-1], dtype=int))
    costs.append(np.full(A_union.shape[-1], np.nan))

    for sess, xy_remap in zip(range(1, n_sessions), xy_remaps_in):
        reg_results = register_ROIs(
            A[sess], A_union, dims, align_flag=False, thr_method='max', thr=max_thr, thresh_cost=thresh_cost,
            max_dist=max_dist, xy_remap=xy_remap)

        matched_session = reg_results.matched1
        matched_union = reg_results.matched2
        nonmatch_session = reg_results.unmatched1
        _nonmatch_union = reg_results.unmatched2
        performance = reg_results.performance
        A2 = reg_results.A2
        xy_remaps_out.append((reg_results.x_remap, reg_results.y_remap))

        logger.info(len(matched_session))

        all_performance.append(performance)

        A_union = sparse.csc_array(A2, copy=True)
        A_sess = sparse.csc_array(A[sess])
        A_union[:, matched_union] = A_sess[:, matched_session]  # type: ignore
        A_union = sparse.hstack((A_union, A_sess[:, nonmatch_session]))
        new_match = np.zeros(A_sess.shape[-1], dtype=int)
        new_match[matched_session] = matched_union
        new_match[nonmatch_session] = range(A2.shape[-1], A_union.shape[-1])
        matchings.append(new_match)

        new_costs = np.full(A_sess.shape[-1], np.nan)
        new_costs[matched_session] = reg_results.costs
        costs.append(new_costs)

    assignments = np.empty((A_union.shape[-1], n_sessions)) * np.nan
    for sess in range(n_sessions):
        assignments[matchings[sess], sess] = range(len(matchings[sess]))

    return A_union, assignments, matchings, all_performance, xy_remaps_out, costs


def register_ROIs_multisession(
        mouse_id: int, sess_ids: Sequence[int], allow_gaps: bool = False, 
        rec_type: str = 'learning_ppc', tags: Union[str, Sequence[Optional[str]], None] = None,
        grouptag: Optional[str] = None, force: bool = False,
        use_accepted_only=False, align_flag=True, align_options: Optional[AlignOptions] = None, use_opt_flow=False,
        xy_remaps: Optional[Sequence[tuple[np.ndarray, np.ndarray]]] = None,
        yx_position_guesses: Union[Sequence, np.ndarray, None] = None,
        template_rec_type: Optional[str] = None, template_params: Optional[dict] = None,
        **register_opts) -> dict:
    """
    Uses register_multisession to match spatial components between N sessions that have already been processed.
    Saves to a .pkl file with the datetime and given tag, if any.
    Returns the sess_ids that were processed, followed by the return values of register_multisession.
    Note that the component indices are relative to *accepted* components only of each session.

    alllow_gaps: if True, does not raise an error if there are no recordings for some of the sess_ids (just skips these ids).
    tags: if scalar, loads each result using this tag. Or can be a list the same length as sess_ids to apply the corresponding tag
        when loading each session (in this case, sess_ids may contain duplicates that are disambiguated by the tag.)
    grouptag: label to use when saving results for this set of sessions
    force: if false, attempts to load multisession results rather than re-running
    use_accepted_only: whether to do session to session matching on all cells or only accepted ones
    align_flag: whether to call align_templates_multisession to align based on templates before matching ROIs
        Has no effect if xy_remaps is provided.
    align_options: Options to pass to align_templates_multisession if align_flag is true
    xy_remaps: can be a list of N-1 pre-computed mappings from each session to the next. Alignment will be skipped.
        If provided, allow_gaps is forced to False because a gap with mappings already computed must indicate some error.
    yx_position_guesses: Estimated relative position of each session in (y, x) coordinates - see align_templates_multisession
    template_rec_type: if not None, loads sessinfo from different rec_type (i.e. 'learning_ppc_dlx' for structural) to make templates
        (TODO: find a way to also account for offset b/w functional & structural images if not recorded simultaneously)
    template_params: parameters to get_projection_for_seed to use to get template for each session (default: {'type': 'mean', 'norm_medw': 25})
    register_opts: other inputs to register_ROIs_multiple (e.g., increasing thresh_cost increases lenience for matches)
    """
    if grouptag == '':
        logging.warning('Empty string grouptag is interpreted as no tag (just use None)')
        grouptag = None

    if not force:
        try:
            res = load_latest_multisession(mouse_id, rec_type=rec_type, grouptag=grouptag)
            logging.info('Using existing multisession results')
            if 'processed_sess_ids' in res:
                logging.info(f'Sessions: {res["processed_sess_ids"]}')
            else:
                logging.warning('Session IDs not saved in results')
            return res
        except NoMultisessionResults:
            pass

    if allow_gaps and xy_remaps is not None:
        logging.warning('Setting allow_gaps to False because precomputed mappings were provided')
        allow_gaps = False

    processed_sess_ids: list[int] = []
    processed_tags: list[Optional[str]] = []
    cnmf_uuids: list[str] = []
    As = []
    accepted_inds = []
    n_planes = None
    borders: list[BorderSpec] = []
    dims = None
    included_rois: list[np.ndarray] = []
    rec_dates: list[date] = []

    if isinstance(tags, (str, type(None))):
        tags = [tags] * len(sess_ids)

    for sess_id, tag in zip(sess_ids, tags):
        try:
            # load existing analysis object if possible
            info = cma.load_latest(mouse_id=mouse_id, sess_id=sess_id, rec_type=rec_type, tag=tag)
        except (RuntimeError, FileNotFoundError) as e:
            if allow_gaps and e.args[0] == cma.NO_FILES_MSG:
                logging.info(f'No recordings found for session {sess_id:03d}; continuing.')
                continue
            else:
                raise

        if info.cnmf_fit is None or info.cnmf_fit.estimates.A is None:
            raise RuntimeError(f'CNMF not run for session {sess_id}{tag or ""}')

        if dims is None:
            dims = info.cnmf_fit.estimates.dims
        else:
            assert info.cnmf_fit.estimates.dims == dims, 'dims should be equal for all sessions'

        if n_planes is None:
            n_planes = info.metadata['num_planes']
        elif n_planes != info.metadata['num_planes']:
            raise RuntimeError(f'Mismatch in number of planes in session {sess_id}{tag or ""}')
        
        # get border from motion correction results
        if info.mc_result is None:
            raise RuntimeError(f'Motion correction not run for session {sess_id}{tag or ""}')
        
        borders.append(BorderSpec.max(*info.mc_result.border_asym))

        # get contours to match from CNMF results
        A = info.cnmf_fit.estimates.A
        this_accepted_inds = info.cnmf_fit.estimates.idx_components
        assert this_accepted_inds is not None, 'Evaluation not run?'
        accepted_inds.append(this_accepted_inds)
        processed_sess_ids.append(sess_id)
        processed_tags.append(tag)
        uuid = info.get_selected_uuid()
        assert uuid is not None, 'Should have a selected UUID if there are CNMF results'
        cnmf_uuids.append(uuid)
        rec_date = info.scan_day
        assert rec_date is not None, 'Should know the date of the session'
        rec_dates.append(rec_date)

        if use_accepted_only:
            if isinstance(A, (sparse.coo_array, sparse.coo_matrix)):
                A = sparse.csc_array(A)  # necessary to allow indexing
            As.append(A[:, this_accepted_inds])
            included_rois.append(this_accepted_inds)
        else:
            As.append(A)
            included_rois.append(np.array(range(A.shape[1])))

    assert n_planes is not None and dims is not None, 'n_planes should be set with >= 1 session'

    # Do alignment, if requested/needed
    if xy_remaps is not None:
        align_flag = False
    elif align_flag:
        if template_rec_type is None:
            template_rec_type = rec_type
        xy_remaps = align_templates_multisession(
            mouse_id, sess_ids=processed_sess_ids, rec_type=template_rec_type, tags=processed_tags,
            align_options=align_options, use_opt_flow=use_opt_flow,
            template_params=template_params, yx_position_guesses=yx_position_guesses)

    spatial_union, assignments, matchings, all_performance, xy_remappings, costs = register_ROIs_multiple(
        A=As, dims=dims, align_flag=False, xy_remaps=xy_remaps, n_planes=n_planes, borders=borders, **register_opts)
    
    coms = com(spatial_union, *dims)

    # also save which are accepted in each session
    if use_accepted_only:
        accepted = ~np.isnan(assignments)  # shortcut b/c we know these are all accepted
    else:
        accepted = np.stack([np.isin(assn, acc) for assn, acc in zip(assignments.T, accepted_inds)], axis=1)        

    save_data = tabularize_multisession_data(
        mouse_id=mouse_id,
        included_rois=included_rois,
        rec_type=rec_type,
        processed_sess_ids=processed_sess_ids,
        processed_tags=[tag or '' for tag in processed_tags],
        cnmf_uuids=cnmf_uuids,
        grouptag=grouptag or '',
        spatial_union=spatial_union,
        assignments=assignments,
        accepted=accepted,
        matchings=matchings,
        costs=costs,
        all_performance=all_performance,
        xy_remappings=xy_remappings,
        cell_subset_name='accepted' if use_accepted_only else '',
        center_of_mass=coms,
        dates=rec_dates
    )

    save_multisession(save_data)
    return save_data


def save_multisession(save_data: dict) -> str:
    """
    Save register_ROIS_multisession results to a .pkl file and optionally also a mat-file.
    Returns the pkl filename.
    """
    grouptag = save_data['grouptag']
    mouse_id = save_data['mouse_id']
    rec_type = save_data['rec_type']
    data_dir = get_processed_dir(mouse_id, rec_type=rec_type)
    file_pattern = get_multisession_file_pattern(mouse_id, grouptag=grouptag)
    filename = make_timestamped_filename(file_pattern)
    filepath = os.path.join(data_dir, 'export', filename)
    logging.info(f'Saving multisession results to {filepath}')
    with open(filepath, 'wb') as file:
        pickle.dump(save_data, file)
    
    return filepath


def tabularize_multisession_data(*, mouse_id: Union[int, str], processed_sess_ids: Sequence[int], processed_tags: Sequence[Optional[str]],
                                 included_rois: list[np.ndarray], accepted: np.ndarray, cnmf_uuids: list[str],
                                 assignments: np.ndarray, matchings: list[np.ndarray], costs: list[np.ndarray],
                                 center_of_mass: Optional[np.ndarray] = None, dates: list[date], **other_data) -> dict:
    """Reformat cell/matching data into pandas tables to make it easier to query"""
    n_cells, n_sessions = assignments.shape
    union_table = pd.DataFrame({
        'union_cell_id': range(n_cells),
        'n_sessions': np.sum(~np.isnan(assignments), axis=1),
        'n_sessions_accepting': np.sum(accepted, axis=1)
    })
    union_table.loc[:, 'frac_sessions'] = union_table.n_sessions / n_sessions
    union_table.loc[:, 'frac_sessions_accepting'] = union_table.n_sessions_accepting / n_sessions
    union_table.loc[:, 'frac_sessions_accepting_of_matched'] = union_table.n_sessions_accepting / union_table.n_sessions
    if center_of_mass is not None:
        union_table.loc[:, 'com_y'] = center_of_mass[:, 0]
        union_table.loc[:, 'com_xz'] = center_of_mass[:, 1]

    sess_names = make_sess_names(processed_sess_ids, processed_tags)

    session_table = pd.DataFrame({
        'mouse_id': mouse_id,
        'sess_id': processed_sess_ids,
        'tag': processed_tags,
        'sess_name': sess_names,
        'date': dates,
        'cnmf_uuid': cnmf_uuids
    })

    matchings_table = pd.concat([
        pd.DataFrame({
            'sess_name': sess_name,
            'union_cell_id': matching,
            'session_cell_id': included,
            'accepted': this_accepted[matching],
            'cost': cost
        })
        for sess_name, matching, included, this_accepted, cost in zip(sess_names, matchings, included_rois, accepted.T, costs)
    ], ignore_index=True)

    return {'all_cells': union_table, 'sessions': session_table, 'matchings': matchings_table,
            'mouse_id': mouse_id, **other_data}


def populate_accepted_column(matchings: pd.DataFrame, session_info: pd.Series, rec_type: str) -> None:
    """
    Fill in the accepted column of the matchings table by reading session cell metadata. Mutates matchings.
    session_info is one row of the session table; only applies to that session's rows of matchings.
    """
    if 'accepted' not in matchings:
        matchings.insert(3, 'accepted', False)
    
    # load corresponding pickle file
    metadata = cma.load_cell_metadata(
        mouse_id=session_info.mouse_id, sess_id=session_info.sess_id, uuid=session_info.cnmf_uuid,
        tag=session_info.tag, rec_type=rec_type)
    
    # transfer "accepted" info to matchings table
    this_sess = matchings.sess_name == session_info.sess_name
    sess_cell_ids = matchings.loc[this_sess, 'session_cell_id']
    matchings.loc[this_sess, 'accepted'] = metadata['cells'].loc[sess_cell_ids, 'accepted'].values


def get_multisession_file_pattern(mouse_id: Union[int, str], grouptag: Optional[str] = None) -> str:
    tagstr = grouptag + '_' if grouptag else ''
    return f'{mouse_id}_multisession_{tagstr}%dt.pkl'


def load_multisession(multisession_res_path: str) -> dict:
    with open(multisession_res_path, 'rb') as file:
        data = pickle.load(file)
    
    no_uuids_error =  RuntimeError('CNMF UUIDs are missing! These cell IDs may not match the latest exported data.\n'
                                   'Please re-run the registration (or fix manually if you know what you are doing).')
    no_included_rois = 'use_accepted_only' in data and 'included_rois' not in data
    if no_included_rois:
        data['cell_subset_name'] = 'accepted' if data['use_accepted_only'] else ''

    if 'all_cells' in data:
        if 'cnmf_uuid' not in data['sessions']:
            raise no_uuids_error
        
        if no_included_rois:
            if data['use_accepted_only']:
                raise RuntimeError('Matchings saved in table with incorrect session ids - re-run')
            else:
                # ids are correct, just remove 'use_accepted_only'
                del data['use_accepted_only']
        
    else:  # if in old (non-tabular) format, tabularize
        if 'cnmf_uuids' not in data:
            raise no_uuids_error

        if no_included_rois:
            if data['use_accepted_only']:
                # have to load each session to figure out which cell IDs are accepted
                included_rois: list[np.ndarray] = [] 
                for sess_id, tag, uuid in zip(data['processed_sess_ids'], data['processed_tags'], data['cnmf_uuids']):
                    sessinfo = cma.load_latest(data['mouse_id'], sess_id, rec_type=data['rec_type'], tag=tag)
                    sessinfo.select_cnmf_run(uuid=uuid, force_reload=False, quiet=True)
                    assert sessinfo.cnmf_fit is not None and sessinfo.cnmf_fit.estimates.idx_components is not None, \
                        'No CNMF or evaluation results?'
                    included_rois.append(sessinfo.cnmf_fit.estimates.idx_components)
                data['included_rois'] = included_rois
            else:
                # all cells included so we can infer from length of results
                data['included_rois'] = [np.array(range(len(matchings))) for matchings in data['matchings']]
            del data['use_accepted_only']
        
        if 'center_of_mass' not in data:
            dims = data['xy_remappings'][0][0].shape
            data['center_of_mass'] = com(data['spatial_union'], *dims)

        if 'dates' not in data:
            data['dates'] = []
            for sess_id, tag in zip(data['processed_sess_ids'], data['processed_tags']):
                sessinfo = cma.load_latest(data['mouse_id'], sess_id, rec_type=data['rec_type'], tag=tag)
                rec_date = sessinfo.scan_day
                assert rec_date is not None, 'Should know scan day'
                data['dates'].append(rec_date)

        if 'costs' not in data:
            data['costs'] = [np.full_like(matching, np.nan, dtype=float) for matching in data['matchings']]

        data = tabularize_multisession_data(**data)
    return data


def load_latest_multisession(mouse_id: Union[int, str], rec_type: str = 'learning_ppc', grouptag: Optional[str] = None) -> dict:
    """Load latest results of register_ROIs_multisession for given mouse/tag"""
    file_pattern = get_multisession_file_pattern(mouse_id, grouptag=grouptag)
    data_dir = get_processed_dir(mouse_id, rec_type=rec_type)
    export_dir = os.path.join(data_dir, 'export')
    latest_file = get_latest_timestamped_file(export_dir, file_pattern)
    if latest_file is None:
        raise NoMultisessionResults()

    return load_multisession(latest_file)    


def save_matched_thumbnails(multisession_res: dict, union_cell_ids: onp.ToJustInt1D, session_names: Optional[Sequence[str]] = None,
                            **save_roi_thumbnails_opts) -> list[tuple[Optional[str], ...]]:
    """
    Save thumbnail images of given cells from given sessions (box_size x box_size pixels) in png format to files
    in a directory under the export dir of this mouse/rec type. Returns list that contains a tuple of the
    saved image paths for each session name, or None if the cell was not in that session.
    """
    session_table: pd.DataFrame = multisession_res['sessions']
    matchings_table: pd.DataFrame = multisession_res['matchings']
    mouse_id: int = multisession_res['mouse_id']
    rec_type: str = multisession_res['rec_type']

    if session_names is None:
        session_names = list(session_table.loc[:, 'sess_name'])

    save_paths_persession: list[list[Optional[str]]] = []
    cell_id_selector = pd.DataFrame({
        'union_cell_id': union_cell_ids,
        'sess_name': ''  # placeholder
    })

    for session_name in session_names:
        sess_inds = np.flatnonzero(session_table.sess_name == session_name)
        if len(sess_inds) == 0:
            raise ValueError(f'There is no session called {session_name} in these results')
        elif len(sess_inds) > 1:
            raise RuntimeError(f'Multiple sessions called {session_name} found!')
        sess_ind = sess_inds.item()

        # get session cell ids
        cell_id_selector.loc[:, 'sess_name'] = session_name
        match_res = matchings_table.merge(cell_id_selector, on=('union_cell_id', 'sess_name'), how='right')
        matched = match_res.session_cell_id.notna()
        sess_cell_ids = list(match_res.loc[matched, 'session_cell_id'].astype(int))
        
        # load session and select correct CNMF run
        sess_id = cast(onp.ToInt, session_table.at[sess_ind, 'sess_id'])
        tag = session_table.at[sess_ind, 'tag']
        assert isinstance(tag, (str, type(None)))
        uuid = str(session_table.at[sess_ind, 'cnmf_uuid'])
        sessinfo = cma.load_latest(mouse_id, int(sess_id), tag=tag, rec_type=rec_type)
        sessinfo.select_cnmf_run(uuid=uuid, force_reload=False)

        # save thumbnails
        saved_paths = sessinfo.save_roi_thumbnails(sess_cell_ids, **save_roi_thumbnails_opts)

        # fill in paths for indices that were saved
        this_save_paths: list[Optional[str]] = [None] * len(union_cell_ids)
        for valid_ind, path in zip(np.flatnonzero(matched), saved_paths):
            this_save_paths[valid_ind] = path
        
        save_paths_persession.append(this_save_paths)
    
    return list(zip(*save_paths_persession))


def get_zmax_templates_and_borders_multisession(
        mouse_id: Union[int, str], sess_ids: Sequence[Union[int, str]], rec_type='learning_ppc',
        tags: Union[Sequence[Optional[str]], None] = None, projection_params: Optional[Union[str, dict]] = None,
        include_dead_pixel_border=False, after_realigning_planes=True) -> tuple[list[onp.Array2D], list[BorderSpec]]:
    """Load max-z templates and borders for a series of sessions (helper for register_ROIS_multisession_3D)"""
    sess_names = make_sess_names(sess_ids, tags)
    
    templates: list[onp.Array2D] = []
    borders: list[BorderSpec] = []
    for sess_name in sess_names:
        logging.debug(f'Getting z-max projection for session {sess_name}')
        sessinfo = cma.load_latest(mouse_id, sess_name, rec_type=rec_type)
        templates.append(sessinfo.get_zmax_projection(
            projection_params=projection_params, realigned_from_mcorr=after_realigning_planes))

        if sessinfo.mc_result is None:
            raise RuntimeError('Motion correction not run?')
        
        plane_borders = sessinfo.get_borders(strict=True, realigned_from_mcorr=after_realigning_planes)
        border = BorderSpec.max(*plane_borders)

        if include_dead_pixel_border:
            # add border on left corresponding to dead pixels
            ndead = sessinfo.params.conversion.odd_row_ndead
            offset = sessinfo.params.conversion.odd_row_offset
            crop = sessinfo.crop

            ndead_max = 0 if ndead is None else max(ndead)
            shift_max = 0 if offset is None else math.ceil(abs(offset) / 2)
            n_to_clip = max(ndead_max + shift_max - crop.left, 0)

            # changed 12/21: add rather than taking max, we want to offset the left border
            # this far from the previous border (edge of image)
            border = border.increased(BorderSpec(left=n_to_clip))

        borders.append(border)
    return templates, borders


def get_z_mapping_templates_and_borders_multisession(
        mouse_id: Union[int, str], sess_ids: Sequence[Union[int, str]], z_offsets_um: onp.Array1D[np.floating],
        rec_type='learning_ppc', tags: Union[Sequence[Optional[str]], None] = None,
        projection_params: Optional[Union[str, dict]] = None, include_dead_pixel_border=False,
        after_realigning_planes=True) -> tuple[list[dict[float, onp.Array2D]], list[list[BorderSpec]]]:
    """Load dict from Z position in um to plane projection for each given session, along with borders"""
    sess_names = make_sess_names(sess_ids, tags)

    templates: list[dict[float, onp.Array2D]] = []
    borders: list[list[BorderSpec]] = []
    for sess_name, z_offset in zip(sess_names, z_offsets_um):
        logging.debug(f'Getting mapping from z to plane projections for session {sess_name}')
        sessinfo = cma.load_latest(mouse_id, sess_name, rec_type=rec_type)
        if projection_params is None:
            plane_projections = sessinfo.get_plane_projections_used_for_seed(
                exclude_border=False, realigned_from_mcorr=after_realigning_planes)
        else:
            plane_projections = sessinfo.get_plane_projections(
                projection_params, exclude_border=False, realigned_from_mcorr=after_realigning_planes)

        z_rel = sessinfo.get_relative_depths()
        z_abs = z_offset + z_rel
        templates.append(dict(zip(z_abs, plane_projections, strict=True)))

        if sessinfo.mc_result is None:
            raise RuntimeError('Motion correction not run?')
        
        border = sessinfo.get_borders(strict=True, realigned_from_mcorr=after_realigning_planes)

        if include_dead_pixel_border:
            # add border on left corresponding to dead pixels
            ndead = sessinfo.params.conversion.odd_row_ndead
            offset = sessinfo.params.conversion.odd_row_offset
            crop = sessinfo.crop

            ndead_max = 0 if ndead is None else max(ndead)
            shift_max = 0 if offset is None else math.ceil(abs(offset) / 2)
            n_to_clip = max(ndead_max + shift_max - crop.left, 0)

            # changed 11/12: add rather than taking max, we want to offset the left border
            # this far from the previous border (edge of image)
            border = [b.increased(BorderSpec(left=n_to_clip)) for b in border]

        borders.append(border) 
    return templates, borders


@dataclass
class PlanePosition:
    """Stores Z position of planes and X/Y remaps to others for a given session"""
    mouse_id: Union[int, str]
    sess_name: str
    rec_type: str
    z_planes_relative: np.ndarray  # Z location of each plane relative to first (in um)
    xy_mappings_to_others: dict[str, np.ndarray] = field(default_factory=dict)
    z_offset_um: Optional[float] = None  # Z offset of session relative to others. None = unknown.
    after_realigning_planes: bool = False  # indicates what kind of mappings we have

    @property
    def z_planes_um(self) -> Optional[np.ndarray]:
        """Z location of each plane relative to other sessions"""
        if self.z_offset_um is None:
            return None
        return self.z_offset_um + self.z_planes_relative
    
def get_plane_positions(
    mouse_id: Union[int, str], sess_names: Sequence[str], rec_type='learning_ppc',
    grouptag: Optional[str] = None, offset_filename_fmt='{}_daily_offsets.csv',
    after_realigning_planes=True) -> list[PlanePosition]:
    """"Collect PlanePosition for each recording (with z offsets relative to each other)"""
    sess_names = [format_sess_name(name) for name in sess_names]

    # load mappings
    xy_remaps_all, _ = load_or_compute_remaps_for_sessions(
        mouse_id, sess_names, rec_type=rec_type, grouptag=grouptag, use_saved_mappings=True,
        after_realigning_planes=after_realigning_planes)
    
    try:
        rec_offsets = load_offsets_for_sessions(
            mouse_id, sess_names, rec_type=rec_type, filename_fmt=offset_filename_fmt, zero_first=False)
        z_offsets = rec_offsets.to_um().loc[:, 'z'].to_list()
    except FileNotFoundError:
        logging.warning(f'Offsets not found at {offset_filename_fmt.format(mouse_id)}. '
                        'Not adding relative Z positions to PlanePosition objects.')
        z_offsets = [None] * len(sess_names)
    
    plane_positions: list[PlanePosition] = []
    
    for i, (sess_name, z_offset, mappings_arr) in enumerate(zip(sess_names, z_offsets, xy_remaps_all)):
        # convert mappings_arr to a dictionary
        mappings_dict: dict[str, np.ndarray] = {}
        for j in range(len(sess_names)):
            if i != j:
                mappings_dict[sess_names[j]] = mappings_arr[j if j < i else j-1]

        # get each session's plane locations
        sessinfo = cma.load_latest(mouse_id, sess_name, rec_type=rec_type)
        z_planes_relative = sessinfo.get_relative_depths()
        
        plane_positions.append(PlanePosition(
            mouse_id=mouse_id, sess_name=sess_name, rec_type=rec_type, z_planes_relative=z_planes_relative,
            xy_mappings_to_others=mappings_dict, z_offset_um=z_offset, after_realigning_planes=after_realigning_planes))
    
    return plane_positions


def get_mapped_projections_and_zs(
        plane_positions: list[PlanePosition], projection_params: Union[str, dict],
        map_to_session: Union[str, int], map_to_tag: Optional[str] = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the given type of projection on each plane from each session in plane_positions and map to map_to_session.
    Returns a stack of planes (plane x Y x X) and the vector of relative Z positions (um) for each plane.
    """
    planes: list[np.ndarray] = []
    zs: list[np.ndarray] = []

    if isinstance(map_to_session, str):
        if map_to_tag is not None:
            raise ValueError('Cannot provide both string session and tag')
        map_to_session = format_sess_name(map_to_session)
    else:
        map_to_session = make_sess_name(map_to_session, map_to_tag)

    for plane_pos in plane_positions:
        if (this_zs := plane_pos.z_planes_um) is None:
            raise RuntimeError(f'Z offset is not available for session {plane_pos.sess_name}')
        zs.append(this_zs)

        # load projections
        sessinfo = cma.load_latest(plane_pos.mouse_id, plane_pos.sess_name, rec_type=plane_pos.rec_type)
        plane_projs = sessinfo.get_plane_projections(
            projection_params=projection_params, exclude_border=False, realigned_from_mcorr=plane_pos.after_realigning_planes)

        if plane_pos.sess_name != map_to_session:
            try:
                x_remap, y_remap = plane_pos.xy_mappings_to_others[map_to_session]
            except KeyError:
                raise RuntimeError(f'No mapping saved from {plane_pos.sess_name} to {map_to_session}')
            plane_projs = [remap_image(proj, x_remap=x_remap, y_remap=y_remap) for proj in plane_projs]        
        planes.extend(plane_projs)
    
    planes_cat = np.stack(planes)
    zs_cat = np.concatenate(zs)
    return planes_cat, zs_cat


def make_cross_session_projection(
        mouse_id: Union[int, str], sess_names: Sequence[str], map_to_session: Union[int, str],
        plane: int, rec_type='learning_ppc_dlx', map_to_rec_type: Optional[str] = None,
        map_to_tag: Optional[str] = None, projection_params: Optional[Union[str, dict]] = None,
        grouptag: Optional[str] = None, offset_filename_fmt='{}_daily_offsets.csv',
        z_weight_sigma_um=4., z_avg_type: Literal['weighted_mean', 'weighted_median'] = 'weighted_median',
        use_saved_mappings: Optional[bool] = None, after_realigning_planes=True,
        # arguments relevant if computing new mappings:
        save_mappings_with_grouptag=False, max_initial_shift=50, max_additional_shift=10, max_deviation_rigid=3
        ) -> np.ndarray:
    """
    Make a weighted median of projections of planes from all specified sessions, mapped to the
    map_to session, weighted by a Gaussian of their distance in Z from the specified plane of
    this session. Useful for getting a less noisy image for identifying cells from 
    structural recordings or seeding CNMF.

    If map_to_rec_type is given, or if the map_to_session is not in sess_names,
    finds the location to map to based on a session not included in the mappings matrix.
    If it is not on the same day as one of the sess_names given, finds the closest one,
    nonrigidly maps to this and then rigid shifts to account for the remaining offset.
    """
    if isinstance(map_to_session, str):
        if map_to_tag is not None:
            raise ValueError('Cannot provide both string session and tag')
        map_to_session = format_sess_name(map_to_session)
    else:
        map_to_session = make_sess_name(map_to_session, map_to_tag)

    if map_to_rec_type is None:
        map_to_rec_type = rec_type

    if projection_params is None:
        projection_params = {
            'type': 'mean',
            'norm_medw': 25,
            'gSig': (5, 7),
            'blur_gSig_multiple': 0.2
        }

    # ensure we have mappings
    rigid_offsets = load_offsets_for_sessions(
        mouse_id, sess_ids=sess_names, rec_type=rec_type, filename_fmt=offset_filename_fmt, zero_first=False)

    load_or_compute_remaps_for_sessions(
        mouse_id, sess_ids=sess_names, rec_type=rec_type, grouptag=grouptag, use_saved_mappings=use_saved_mappings,
        rigid_offsets=rigid_offsets, projection_params=projection_params, save_mappings_with_grouptag=save_mappings_with_grouptag,
        max_initial_shift=max_initial_shift, max_additional_shift=max_additional_shift, max_deviation_rigid=max_deviation_rigid,
        after_realigning_planes=after_realigning_planes)

    # see whether we need to do a rigid shift at the end
    if map_to_rec_type == rec_type and map_to_session in sess_names:
        end_shift_x, end_shift_y = 0, 0
        z_loc = None  # will be taken from the PlanePosition object
    else:
        if map_to_rec_type == rec_type:
            logging.warning('map_to_rec_type matches rec_type, but the session was not included in sess_names - is this correct?')
        else:
            logging.info('map_to_rec_type != rec_type - determining whether an offset is necessary')

        # same mouse, so this should be comparable to the existing rigid offsets
        rigid_offset_map_to = load_offsets_for_sessions(  # zero_first is necessary so it is relative to the same zero as rigid_offsets
            mouse_id, sess_ids=[map_to_session], rec_type=map_to_rec_type, filename_fmt=offset_filename_fmt, zero_first=False)
        
        xy_diffs = rigid_offsets.loc[:, ['x', 'y']] - rigid_offset_map_to.loc[:, ['x', 'y']].to_numpy()
        xy_dist = np.linalg.norm(xy_diffs.to_numpy(), axis=1)
        map_to_ind = int(np.argmin(xy_dist))  # find closest session in X/Y
        end_shift_x, end_shift_y = -xy_diffs.to_pixels().iloc[map_to_ind].to_numpy()
        logging.info(f'Closest session to {map_to_rec_type} sess. {map_to_session} is {rec_type} sess. {sess_names[map_to_ind]}. '
                     f'Using offset of x={end_shift_x}, y={end_shift_y} pixels.')
        
        # determine z_loc based on plane positions of this session
        sessinfo = cma.load_latest(mouse_id, map_to_session, rec_type=map_to_rec_type)
        z_relative = sessinfo.get_relative_depths()[plane]
        z_loc = rigid_offset_map_to.to_um().iloc[0].at['z'] + z_relative

        map_to_session = sess_names[map_to_ind]
    
    # collect the plane positions
    plane_positions = get_plane_positions(
        mouse_id, sess_names, rec_type=rec_type, grouptag=grouptag, offset_filename_fmt=offset_filename_fmt,
        after_realigning_planes=after_realigning_planes)
    
    if z_loc is None:
        plane_zs = plane_positions[sess_names.index(map_to_session)].z_planes_um
        assert plane_zs is not None, 'Should have Z offset if the offset file was loaded earlier'
        z_loc = plane_zs[plane]
    
    # map projections to the session
    mapped_projs, zs = get_mapped_projections_and_zs(
        plane_positions, projection_params=projection_params, map_to_session=map_to_session)

    # do weighted median (or mean)
    weights = stats.norm.pdf(zs, loc=z_loc, scale=z_weight_sigma_um)
    weights = weights / np.sum(weights)

    if z_avg_type == 'weighted_mean':
        avg_proj = np.tensordot(weights, mapped_projs, axes=1)
    else:
        avg_proj = calc_weighted_median(mapped_projs, weights, axis=0)
    
    # finally apply rigid shift if necessary
    if end_shift_x != 0 or end_shift_y != 0:
        avg_proj = shift_image(avg_proj, x_shift=end_shift_x, y_shift=end_shift_y)
    
    return avg_proj


@dataclass
class SessionMappingData(ABC):
    """Stores info about ROIs in a session and mappings to other sessions"""
    mouse_id: Union[int, str] = field()  # explicit field() needed so type checker doesn't think it's abstract
    sess_name: str = field()
    xy_mappings_to_others: dict[str, onp.Array3D[np.floating]] = field()  # maps other session names to X/Y remappings
    rec_type: InitVar[str] = 'learning_ppc'
    cell_id_subset: InitVar[Optional[onp.Array1D[np.integer]]] = None
    pixel_thr_method: Literal['nrg', 'max'] = 'nrg'
    pixel_thr: Optional[float] = None
    req_uuid: InitVar[Optional[str]] = None
    session_z_offset_um: InitVar[Optional[float]] = None
    after_realigning_planes: bool = False  # what kind of mappings/footprints we have

    # non-constructor fields
    dims: tuple[int, int] = field(init=False) # Y, X dimensions of each plane
    accepted: onp.Array1D[np.integer] = field(init=False) # idx_components
    snr: onp.Array1D[np.floating] = field(init=False)
    uuid: str = field(init=False) # UUID of the CNMF run
    session_cell_ids: onp.Array1D[np.integer] = field(init=False)  # same length as matchings with the session cell IDs (defaults to all, in order)
    scan_date: date  = field(init=False) # scan day
    com: ScaledDataFrame = field(init=False)  # centers of mass 

    
    @property
    @abstractmethod
    def footprints(self) -> MaybeSparse:
        ...

    @property
    @abstractmethod
    def footprint_dims(self) -> tuple[int, ...]:
        """Dimensions of footprints (e.g., could be 2D or 3D)"""
        ...

    @property
    def binarize_thr(self) -> float:
        if self.pixel_thr is None:
            return 0.9 if self.pixel_thr_method == 'nrg' else 0.2
        return self.pixel_thr

    @property
    def n_plane_pixels(self) -> int:
        return self.dims[0] * self.dims[1]

    @property
    def n_cells(self) -> int:
        return self.session_cell_ids.size


    def __post_init__(
        self, rec_type: str, cell_id_subset: Optional[onp.Array1D[np.integer]], req_uuid: Optional[str],
        session_z_offset_um: Optional[float]):
        sessinfo = cma.load_latest(self.mouse_id, self.sess_name, rec_type=rec_type, quiet=True)
        if req_uuid is not None:
            # try to select the given UUID
            sessinfo.select_cnmf_run(req_uuid, save=False)
            self.uuid = req_uuid
        else:
            uuid = sessinfo.get_selected_uuid()
            assert uuid is not None, 'Should have a selected UUID if there are CNMF results'
            self.uuid = uuid

        self.dims = sessinfo.plane_size
        scan_day = sessinfo.scan_day
        assert scan_day is not None, 'Should know recording date'
        self.scan_date = scan_day

        if sessinfo.cnmf_fit is None:
            raise RuntimeError(f'CNMF not run for session {self.sess_name}')

        est = sessinfo.cnmf_fit.estimates
        if est.A is None:
            raise RuntimeError('No A; CNMF not run?')

        if est.idx_components is None or est.SNR_comp is None:
            raise RuntimeError('No idx_components or snr; evaluation not run?')

        self.accepted = est.idx_components
        if cell_id_subset is None:
            self.session_cell_ids = np.arange(est.A.shape[1])
        else:
            self.session_cell_ids = cell_id_subset

        self.snr = est.SNR_comp[self.session_cell_ids]

        # compute centers of mass
        self.com = sessinfo.get_coms_3d(
            unit='um', realigned_from_mcorr=self.after_realigning_planes).iloc[self.session_cell_ids, :]

        if session_z_offset_um is None:
            # ignore Z
            self.com.loc[:, 'plane'] = 0
        else:
            # account for session-specific Z offset
            self.com.loc[:, 'plane'] += session_z_offset_um


@dataclass
class SessionMappingDataWithWeightedFootprints(SessionMappingData):
    """
    SessionMappingData for algorithm using weights to flatten footprints for matching
    Here, xy_mappings_to_others must be *not* planewise (i.e., just for a single plane)
    """
    xy_footprints: sparse.csc_matrix[np.floating] = field(init=False)
    weights: np.ndarray = field(init=False) # sum of masks for each component

    include_snr_in_weights: InitVar[bool] = False

    @property
    def footprints(self) -> sparse.csc_matrix[np.floating]:
        # for this class, footprints used for matching are X/Y footprints
        return self.xy_footprints

    @property
    def footprint_dims(self) -> tuple[int, ...]:
        return self.dims


    def __post_init__(
        self, rec_type: str, cell_id_subset: Optional[onp.Array1D[np.integer]],
        req_uuid: Optional[str], session_z_offset_um: Optional[float], include_snr_in_weights: bool):

        super().__post_init__(rec_type, cell_id_subset, req_uuid, session_z_offset_um)

        sessinfo = cma.load_latest(self.mouse_id, self.sess_name, rec_type=rec_type, quiet=True)
        sessinfo.select_cnmf_run(self.uuid, save=False)

        # retrieve footprints and COMs
        xy_footprints = sessinfo.get_xy_footprints(normalize=True, realigned_from_mcorr=self.after_realigning_planes)[:, self.session_cell_ids]

        self.weights = footprint_utils.count_pixels(xy_footprints, method=self.pixel_thr_method, thr=self.binarize_thr)
        if include_snr_in_weights:
            self.weights = self.weights * np.clip(self.snr, 0, None)

        self.xy_footprints = xy_footprints


    def get_flat_footprints_mapped_to_session(
        self, sess_name: str, which_cells: Union[slice, onp.Array1D] = slice(None)) -> sparse.csc_matrix[np.floating]:
        """
        Get selected footprints mapped to the session with the given name.
            which_cells is an index into the cells included in this session (not session cell IDs).
        """
        try:
            xy_mapping = self.xy_mappings_to_others[sess_name]
        except KeyError:
            raise ValueError(f'No mapping known from session {self.sess_name} to session {sess_name}')
        
        return footprint_utils.map_footprints(self.xy_footprints[:, which_cells], (xy_mapping[0], xy_mapping[1]))

    
    def get_flat_footprints_and_coms_mapped_to_session(
        self, to_sess: Self, which_cells: Union[slice, onp.Array1D] = slice(None)) -> tuple[sparse.csc_matrix[np.floating], ScaledDataFrame]:
        """
        Get footprints along with 3D COMs in um, mapped to given session
            which_cells is an index into the cells included in this session (not session cell IDs).
        """
        sess_name = to_sess.sess_name
        try:
            xy_mapping = self.xy_mappings_to_others[sess_name]
        except KeyError:
            raise ValueError(f'No mapping known from session {self.sess_name} to session {sess_name}')

        fps = self.get_flat_footprints_mapped_to_session(sess_name, which_cells)
        coms = remap_points_from_df(self.com.iloc[which_cells, :], *xy_mapping)
        return fps, coms


@dataclass
class SessionMappingDataWithWeighted3DFootprints(SessionMappingDataWithWeightedFootprints):
    """
    SessionMappingData that stores 3D footprints and planewise mappings to other sessions
    This can now deal with either flat or planewise mappings
    """
    match_using_3d_footprints: bool = field(default=True, kw_only=True)
    fp_per_plane: 'footprint_utils.FootprintsPerPlane' = field(init=False)
    um_per_pixel_x: float = field(init=False)
    um_per_pixel_y: float = field(init=False)
    session_z_offset_um: InitVar[float] = field(kw_only=True)  # make required

    @property
    def depths(self) -> onp.Array1D[np.floating]:
        return self.fp_per_plane.z_positions

    @property
    def n_planes(self) -> int:
        return self.fp_per_plane.n_planes

    @property
    def footprints(self) -> sparse.csc_matrix[np.floating]:
        if self.match_using_3d_footprints:
            return self.fp_per_plane.data
        else:
            return self.xy_footprints

    @property
    def footprint_dims(self) -> tuple[int, ...]:
        if self.match_using_3d_footprints:
            return self.dims + (self.fp_per_plane.n_planes,)
        else:
            return self.dims

    def __post_init__(
        self, rec_type: str, cell_id_subset: Optional[onp.Array1D[np.integer]],
        req_uuid: Optional[str], session_z_offset_um: float, include_snr_in_weights: bool):

        super().__post_init__(rec_type, cell_id_subset, req_uuid, session_z_offset_um, include_snr_in_weights)

        # add 3D footprints
        self.fp_per_plane = footprint_utils.FootprintsPerPlane.load_from_session(
            mouse_id=self.mouse_id, sess_id=self.sess_name, tag=None, session_z_offset_um=session_z_offset_um,
            rec_type=rec_type, session_cell_ids=self.session_cell_ids, uuid=self.uuid, realigned_from_mcorr=self.after_realigning_planes
        )

        # retrieve metadata
        sessinfo = cma.load_latest(self.mouse_id, self.sess_name, rec_type=rec_type, quiet=True)        
        self.um_per_pixel_x = sessinfo.metadata['um_per_pixel_x']
        self.um_per_pixel_y = sessinfo.metadata['um_per_pixel_y']

    
    def get_flat_footprints_mapped_to_session(
        self, sess_name: str, which_cells: Union[slice, onp.Array1D] = slice(None)) -> sparse.csc_matrix[np.floating]:
        """
        Get selected footprints mapped to the session with the given name.
            which_cells is an index into the cells included in this session (not session cell IDs).
        """
        mapped_footprints = self.fp_per_plane.select_and_copy(which_cells)
        mapped_footprints.remap(self.xy_mappings_to_others, to_sess=sess_name)

        # flatten
        xy_footprints = footprint_utils.collapse_footprints_to_xy(mapped_footprints.data, dims=self.dims, n_planes=self.n_planes)
        return footprint_utils.normalize_footprints(xy_footprints)


    def get_mapped_footprints_and_3d_coms(
        self, to_sess: Self, which_cells: Union[slice, onp.Array1D] = slice(None), binarize=False
        ) -> tuple['footprint_utils.FootprintsPerPlane', ScaledDataFrame]:
        """Map footprints to the given session, and also return the recomputed 3D centers of mass"""
        mapped_footprints = self.fp_per_plane.select_and_copy(which_cells)
        mapped_footprints.remap(self.xy_mappings_to_others, to_sess=to_sess.sess_name)

        # this is very unlikely to matter but technically X and Y are in "to_sess" space whereas Z is still in "self" space
        coms = footprint_utils.get_coms_3d(
            mapped_footprints.data, plane_shape=to_sess.dims, um_per_pixel_x=to_sess.um_per_pixel_x, um_per_pixel_y=to_sess.um_per_pixel_y,
            depths=self.depths, unit='um')

        if binarize:
            # now binarize in 3D (changed from before so that size of footprint
            # on each plane doesn't get distorted)
            mapped_footprints.binarize(planewise=False, method=self.pixel_thr_method, thr=self.binarize_thr)

        return  mapped_footprints, coms

    
    def get_flat_footprints_and_coms_mapped_to_session(
        self, to_sess: Self, which_cells: Union[slice, onp.Array1D] = slice(None)) -> tuple[sparse.csc_matrix[np.floating], ScaledDataFrame]:
        """
        Get footprints along with 3D COMs in um, mapped to given session
            which_cells is an index into the cells included in this session (not session cell IDs).
        """
        # first map the footprints, then get the COMs from the unflattened footprints, finally flatten the footprints
        mapped_footprints, coms = self.get_mapped_footprints_and_3d_coms(to_sess, which_cells, binarize=False)

        # flatten footprints
        xy_footprints = footprint_utils.collapse_footprints_to_xy(mapped_footprints.data, dims=self.dims, n_planes=self.n_planes)
        fps = footprint_utils.normalize_footprints(xy_footprints)        
        return fps, coms


#----- classes to manage matching multiple sessions -----#

PairCostArgs = tuple[int, int, sparse.csc_matrix, onp.Array2D[np.floating], Optional[onp.Array2D[np.bool_]]]

@dataclass
class KAPSettings:
    """
    thresh_type values:
    - 'allpairs': Cell must have < threshold distance from all other cells in clique (distances
                  above thresh_cost are set to inf)
    - 'anypair':  Cell must be connected by at least one edge, i.e. the clique must be a connected
                  component of edges below thresh_dist. If anypair_initial_thresh is given, uses this as the
                  "soft" threshold initially.
    - 'mean':     Uses kap's "threshold" argument; this subtracts the threshold from each weight and
                  only takes cliques with positive total weight, i.e. average weight must be < threshold.
    """
    algo: Literal['Am', 'Bm', 'Cm', 'Dm', 'Em', 'Fm', 'Shift', '1dv', 'sdv', 'ils', 'memetic'] = 'ils'
    thresh_type: Literal['allpairs', 'anypair', 'mean'] = 'anypair'
    time_limit: Optional[float] = 600
    anypair_initial_thresh: Optional[float] = 1.  # threshold to use for anypair method when finding cliques

    def __setattr__(self, prop: str, val):
        if prop == "time_limit" and val is not None and self.algo not in ('ils', 'memetic'):
            logging.warning('time_limit only applies to ils and memetic algorithms; setting to none')
            val = None
        super().__setattr__(prop, val)


@dataclass(frozen=True)
class MatchingResults:
    """Results of a sequential or KAP matching run"""
    sess_names: Sequence[str]
    n_cells_union: int
    matchings: Sequence[onp.Array1D[np.integer]]  # union cell IDs for each session
    costs: Sequence[onp.Array1D[np.floating]]
    pairwise_match_costs: list[pd.DataFrame | None] | None = None  # for KAP only


@dataclass
class SessionMatcher[SessionDataType: SessionMappingData](ABC):
    """Abstract protocol for computing matchings between sessions"""
    # Required regular parameters
    mouse_id: Union[int, str] = field()
    sess_names: Sequence[str] = field()

    # InitVars to create from mouse_id and sessions
    xy_remaps: InitVar[Array5D[np.floating]] = field()
    daily_offsets_um: InitVar[Optional[ScaledDataFrame]] = None

    # data from each session filled in by post_init
    session_data: tuple[SessionDataType, ...] = field(init=False)
    dims: tuple[int, int] = field(init=False) # (plane dims)

    # regular parameters
    rec_type: str = 'learning_ppc'
    session_cell_ids: Optional[onp.Array1D[np.integer]] = None
    pixel_thr_method: Literal['nrg', 'max'] = 'nrg'
    pixel_thr: Optional[float] = None  # see binarize_thr property
    thresh_cost: float = 0.7
    max_dist_um: float = 20.
    after_realigning_planes: bool = False

    # params for weighting by number of cells previously matched to union cell ID
    n_matched_weight: float = 0.5
    only_count_accepted_for_n_matched: bool = False
    
    # state for sequential matching
    n_cells_union: int = field(init=False)
    matchings: list[onp.Array1D[np.integer]] = field(init=False)
    costs: list[onp.Array1D[np.floating]] = field(init=False)
    n_matched: onp.Array1D[np.integer] = field(init=False)
    n_matched_and_accepted: onp.Array1D[np.integer] = field(init=False)

    @property
    def n_sessions(self) -> int:
        return len(self.session_data)

    @property
    def binarize_thr(self) -> float:
        if self.pixel_thr is None:
            return 0.9 if self.pixel_thr_method == 'nrg' else 0.2
        return self.pixel_thr

    @property
    def n_plane_pixels(self) -> int:
        return self.dims[0] * self.dims[1]


    @abstractmethod
    def construct_session_mapping_data(
        self, sess_name: str, remaps_to_others: dict[str, onp.Array3D[np.floating]], session_z_offset_um: Optional[float]
        ) -> SessionDataType:
        """Make SessionMappingData of the correct type for the given session"""
        ...

    def __post_init__(self, xy_remaps: Array5D[np.floating], daily_offsets_um: Optional[ScaledDataFrame]):

        session_data: list[SessionDataType] = []
        dims: Optional[tuple[int, int]] = None

        for i, (sess_name, remaps_to_others) in enumerate(zip(self.sess_names, xy_remaps)):
            (other_names := list(self.sess_names)).pop(i)
            remap_dict = {name: remap for name, remap in zip(other_names, remaps_to_others)}
            if daily_offsets_um is None:
                session_z_offset_um = None
            else:
                session_z_offset_um = daily_offsets_um.loc[sess_name].at['z']
            
            this_sess_data = self.construct_session_mapping_data(
                sess_name=sess_name, remaps_to_others=remap_dict, session_z_offset_um=session_z_offset_um)
        
            if dims is None:
                dims = this_sess_data.dims
            elif this_sess_data.dims != dims:
                raise RuntimeError('X/Y dimensions of sessions being registered do not all match')
            
            session_data.append(this_sess_data)

        self.session_data = tuple(session_data)

        if dims is None:
            raise ValueError('Must pass at least one session in sess_names')
        self.dims = dims


    @abstractmethod
    def map_footprints_and_coms_from_sessions(
        self, to_session_idx: int, n_cells_result: int, index_map: Mapping[int, onp.Array2D[np.integer]]
        ) -> tuple[sparse.csc_matrix, onp.Array2D[np.floating]]:
        """
        Create new footprints and centers of mass by mapping them from other sessions to to_session_idx
        and combining. Results have n_cells_result cells.
        The index_map has the following form: Each key is an index into self.session_data.
            Each value is a 2-column matrix with indices into the cells included in loaded sesion data
            in the first column and index of the result (e.g., union cell ids) in the second column.
        """
        ...


    def init_sequential_matching(self):
        """Initialize a new round of matching"""
        self.n_cells_union = 0
        self.n_matched = np.zeros((0,), dtype=int)
        self.n_matched_and_accepted = np.zeros((0,), dtype=int)
        self.matchings = [np.full(sess.n_cells, -1) for sess in self.session_data]
        self.costs = [np.full(sess.n_cells, np.nan) for sess in self.session_data]


    def build_union_footprints_to_match_session(
        self, to_session_idx: int, cells_to_map: onp.Array1D[np.integer], n_cells_union: int,
        ) -> tuple[sparse.csc_matrix, onp.Array2D[np.floating]]:
        """Called to get footprints and centers of mass, to use for this round of sequential matching"""
        # build index map to pass to map_footprints_and_coms_from_sessions
        index_map: dict[int, onp.Array2D[np.integer]] = {}

        for s, other_session_matchings in enumerate(self.matchings):
            if s == to_session_idx:
                continue

            _, inds_of_session, inds_of_union = np.intersect1d(
                other_session_matchings, cells_to_map, return_indices=True
            )
  
            index_map[s] = np.stack([inds_of_session, inds_of_union], axis=1)
        
        return self.map_footprints_and_coms_from_sessions(to_session_idx, n_cells_union, index_map)


    def finish_matching_to_session(
        self, to_session_idx: int, reg_results: RegisterROIsResults, union_ids_used: onp.Array1D[np.integer]):
        """Called each time new matches have been identified for a session"""
        to_session = self.session_data[to_session_idx]

        matched_session_inds = reg_results.matched1
        unmatched_session_inds = reg_results.unmatched1
        matched_union_inds = union_ids_used[reg_results.matched2]
        self.matchings[to_session_idx][matched_session_inds] = matched_union_inds
        self.matchings[to_session_idx][unmatched_session_inds] = range(
            self.n_cells_union, self.n_cells_union + len(unmatched_session_inds))
        self.costs[to_session_idx][matched_session_inds] = reg_results.costs
        self.costs[to_session_idx][unmatched_session_inds] = np.nan
        self.n_cells_union += len(unmatched_session_inds)
        self.n_matched[matched_union_inds] += 1
        self.n_matched = np.concatenate((self.n_matched, np.ones(len(unmatched_session_inds), dtype=int)))
        self.n_matched_and_accepted = np.concatenate((self.n_matched_and_accepted, np.zeros(len(unmatched_session_inds), dtype=int)))
        self.n_matched_and_accepted[self.matchings[to_session_idx][to_session.accepted]] += 1


    def do_sequential_matching(self) -> MatchingResults:
        """
        Populates "matchings" in all constituent session data objects using an approach that iteratively
        compares sessions to an accumulated library and then merges matched cells with the library
        """
        self.init_sequential_matching()

        for i, to_session in enumerate(self.session_data):
            logging.info(f'Matching to session {to_session.sess_name}')
            cells_to_map = np.setdiff1d(np.arange(self.n_cells_union), self.matchings[i])

            A_union, com_union = self.build_union_footprints_to_match_session(
                i, cells_to_map, self.n_cells_union)

            # now find matchings to this session's ROIs using register_ROIs
            if self.only_count_accepted_for_n_matched:
                # weigh components by n_matched_and_accepted
                D_pow = 1 + self.n_matched_weight * (self.n_matched_and_accepted[cells_to_map] - 1)
            else:
                # weigh components by n_matched
                D_pow = 1 + self.n_matched_weight * (self.n_matched[cells_to_map] - 1)
            
            A1 = to_session.footprints

            com1 = to_session.com.to_um().to_numpy()
            # subset to dimensions we have from union
            com1 = com1[:, :com_union.shape[1]]
            
            A1_has_comp_per_plane = getattr(to_session, 'cell_present_per_plane', None)

            reg_results = register_ROIs(
                A1=A1, A2=A_union, dims=to_session.footprint_dims, align_flag=False,
                com1=com1, com2=com_union, thr_method=self.pixel_thr_method,
                thr=self.binarize_thr, thresh_cost=self.thresh_cost, max_dist=self.max_dist_um, D_pow=D_pow,
                A1_has_comp_per_plane=A1_has_comp_per_plane)
            
            # update matchings and other info
            self.finish_matching_to_session(i, reg_results, cells_to_map)

        return MatchingResults(
            sess_names=self.sess_names,
            n_cells_union=self.n_cells_union,
            matchings=self.matchings,
            costs=self.costs
        )
        

    def _get_costs_for_session_pair(self, args: PairCostArgs) -> onp.Array2D[np.floating]:
        """Parallel helper for do_k_assignment_matching"""
        source_idx, dest_idx, A_dest, com_dest, A_dest_has_comp_per_plane = args

        n_rois = self.session_data[source_idx].session_cell_ids.size
        index_map = {source_idx: np.tile(np.arange(n_rois)[:, np.newaxis], (1, 2))}
        A_mapped, com_mapped = self.map_footprints_and_coms_from_sessions(
            to_session_idx=dest_idx, n_cells_result=n_rois, index_map=index_map)
        
        return compute_ROI_distance(
            A_dest, A_mapped, self.session_data[dest_idx].footprint_dims, com_dest, com_mapped,
            thr_method=self.pixel_thr_method, thr=self.binarize_thr,
            max_dist=self.max_dist_um, A1_has_comp_per_plane=A_dest_has_comp_per_plane,
            include_distance_in_cost=True)


    def do_k_assignment_matching(self, settings: KAPSettings, dview: DViewType = None) -> MatchingResults:
        """
        Uses KAP to solve the K-assignment prolem and produce matches (alternate to do_sequential_matching)
        algo: which version of the algorithm to use, see: https://github.com/inspiros/kap#solving-k-assignment-problem
            Of the multiple hungarian methods (Xm), only Am is feasible for > 7 sessions (Bm takes about 25 minutes for 6 sessions, 4 hours for 7)
        thresh_type: what to do with cost_thresh; see register_ROIs_multisession_3D for description
        """
        if self.n_sessions < 2:
            raise ValueError('Must have at least 2 sessions to do matching')

        # Build list of matrices of costs for each pair of sessions
        pair_cost_args: dict[tuple[int, int], PairCostArgs] = {}

        for dest_idx, dest_session in enumerate(self.session_data):
            # get footprints and COMs of this session
            A_dest = sparse.csc_matrix(dest_session.footprints)
            com_dest = dest_session.com.to_um().to_numpy()            
            A_dest_has_comp_per_plane = getattr(dest_session, 'cell_present_per_plane', None)

            for source_idx in range(dest_idx + 1, self.n_sessions):
                pair_cost_args[dest_idx, source_idx] = (
                    source_idx, dest_idx, A_dest, com_dest, A_dest_has_comp_per_plane
                )

        # Compute pair costs, maybe in parallel
        if dview is None:
            logging.info('Building cost matrices...')
            pair_costs: dict[tuple[int, int], onp.Array2D[np.floating]] = {}
            on_sess = -1
            for (dest_idx, source_idx), args in pair_cost_args.items():
                if dest_idx > on_sess:
                    logging.info(f'\tComparing {self.session_data[dest_idx].sess_name} with other sessions')
                    on_sess = dest_idx
                pair_costs[dest_idx, source_idx] = self._get_costs_for_session_pair(args)
        else:
            logging.info('Building cost matrices in parallel')
            pair_costs = {inds: d for inds, d in zip(
                pair_cost_args.keys(), dview.map(self._get_costs_for_session_pair, pair_cost_args.values()))}


        # Solve the k-assignment problem
        logging.info('Solving k-assignment problem')
        # subtract thresh_cost from each cost matrix, so that our threshold on the *TOTAL* cost of a matching
        # is 0 (same as average cost > 0, i.e., above threshold). Then we will
        # add cells in groups below this threshold to "free" (i.e., unmatched cells)

        match settings.thresh_type:
            case "allpairs":
                # updated with version 0.3.0: k_assignment supports problems previously called "infeasible" when threshold
                # is set, so set pairs above threshold to inf.
                pair_costs_for_kap = [np.where(pair_cost < self.thresh_cost, pair_cost, np.inf) for pair_cost in pair_costs.values()]
                threshold = 1.  # dummy threshold that is now higher than all non-inf costs
 
            case "mean":
                # use the threshold feature, so each clique must be below the threshold *on average*
                # for this I also add distance to the cost matrix, so that pairs that aren't close are unlikely to be included
                pair_costs_for_kap = list(pair_costs.values())
                threshold = self.thresh_cost
            
            case "anypair":
                # here just do normal matching, then split matches as necessary below
                pair_costs_for_kap = list(pair_costs.values())
                threshold = settings.anypair_initial_thresh
            
            case _:
                raise ValueError(f'Unknown value {settings.thresh_type} for thresh_type')
            
        matching_result = k_assignment(
            pair_costs_for_kap, algo=settings.algo, return_free=True, threshold=threshold, time_limit=settings.time_limit)

        # Parse results to get matchings and costs
        logging.info('Assignment done! Saving union cell assignments')
        unmatched: list[tuple[int, int]] = matching_result.free
        cliques: list[list[tuple[int, int]]] = matching_result.cliques
        
        # init results variables
        matchings = [np.full(sess.n_cells, -1) for sess in self.session_data]
        costs = [np.full(sess.n_cells, np.nan) for sess in self.session_data]
        pairwise_match_costs: list[pd.DataFrame | None] = []

        union_id = 0  # counter

        # process matched cells
        for clique in cliques:
            clique = sorted(clique)

            # recover pairwise costs
            match_pair_costs = np.zeros((len(clique), len(clique)))
            
            for i, (sess_ind, sess_cell_id) in enumerate(clique):
                for j in range(i+1, len(clique)):
                    other_sess, other_cell = clique[j]
                    match_pair_costs[i, j] = pair_costs[sess_ind, other_sess][sess_cell_id, other_cell]
                    match_pair_costs[j, i] = match_pair_costs[i, j]

            if settings.thresh_type == "anypair":
                # identify disjoint sets of cells that are connected by costs below the threshold
                pairs_below_thresh = match_pair_costs < self.thresh_cost
                n_comps, labels = sparse.csgraph.connected_components(pairs_below_thresh)

                sub_cliques: list[list[tuple[int, int]]] = []
                sub_clique_costs: list[onp.Array2D[np.floating]] = []
                for k in range(n_comps):
                    sub_cliques.append([m for m, label in zip(clique, labels) if label == k])
                    sub_clique_costs.append(match_pair_costs[labels == k][:, labels == k])
            else:
                sub_cliques = [clique]
                sub_clique_costs = [match_pair_costs]
            
            for sub_clique, sub_costs in zip(sub_cliques, sub_clique_costs):
                if len(sub_clique) > 1:
                    sessions = pd.Series(self.sess_names[ind] for ind, _ in sub_clique)
                    pairwise_match_costs.append(pd.DataFrame(sub_costs, columns=sessions, index=sessions))
                else:
                    pairwise_match_costs.append(None)

                avg_costs = np.sum(sub_costs, axis=0) / (sub_costs.shape[0] - 1)  # exclude self-cost (0)

                for (sess_ind, sess_cell_id), cost in zip(sub_clique, avg_costs):
                    matchings[sess_ind][sess_cell_id] = union_id               
                    costs[sess_ind][sess_cell_id] = cost

                union_id += 1
        
        # process unmatched cells
        for sess_ind, sess_cell_id in unmatched:
            matchings[sess_ind][sess_cell_id] = union_id
            costs[sess_ind][sess_cell_id] = np.nan
            pairwise_match_costs.append(None)
            union_id += 1
        
        return MatchingResults(
            sess_names=self.sess_names,
            n_cells_union=union_id,
            matchings=matchings,
            costs=costs,
            pairwise_match_costs=pairwise_match_costs
        )


@dataclass
class FootprintFlatteningMatcher(SessionMatcher[SessionMappingDataWithWeightedFootprints]):
    """Mapper that uses weights to flatten 3D footprints"""
    planewise_mappings: bool = field(kw_only=True)
    footprint_weight_method: Literal['mean', 'max'] = field(kw_only=True)  # only applies to sequential matching
    include_snr_in_weights: bool = False

    # state for sequential matching
    max_weights_union: onp.Array1D[np.floating] = field(init=False)


    def construct_session_mapping_data(
        self, sess_name: str, remaps_to_others: dict[str, onp.Array3D[np.floating]],
        session_z_offset_um: Optional[float]) -> SessionMappingDataWithWeightedFootprints:

        if self.planewise_mappings:
            if session_z_offset_um is None:
                raise ValueError('session_z_offset_um is required for 3D/planewise footprint mapping method')
            return SessionMappingDataWithWeighted3DFootprints(
                mouse_id=self.mouse_id, rec_type=self.rec_type, pixel_thr_method=self.pixel_thr_method, pixel_thr=self.binarize_thr,
                sess_name=sess_name, xy_mappings_to_others=remaps_to_others, session_z_offset_um=session_z_offset_um,
                include_snr_in_weights=self.include_snr_in_weights, match_using_3d_footprints=False,
                after_realigning_planes=self.after_realigning_planes
            )
        else:
            return SessionMappingDataWithWeightedFootprints(
                mouse_id=self.mouse_id, rec_type=self.rec_type, pixel_thr_method=self.pixel_thr_method, pixel_thr=self.binarize_thr,
                sess_name=sess_name, xy_mappings_to_others=remaps_to_others, session_z_offset_um=session_z_offset_um,
                include_snr_in_weights=self.include_snr_in_weights, after_realigning_planes=self.after_realigning_planes
            )

    def init_sequential_matching(self):
        super().init_sequential_matching()
        self.max_weights_union = np.zeros((0,))


    def map_footprints_and_coms_from_sessions(
        self, to_session_idx: int, n_cells_result: int, index_map: Mapping[int, onp.Array2D[np.integer]]
        ) -> tuple[sparse.csc_matrix, onp.Array2D[np.floating]]:
        """
        For the requested cells, build a footrprints matrix for matching ROIs in to_session by combining footprints
        from all matched ROIs in other sessions and combining them using weights.
        Returns (union_footprints, union_coms)
        """
        if not all(indices.shape[1] == 2 for indices in index_map.values()):
            raise ValueError('Each index_map value must be a 2-column matrix')

        to_session = self.session_data[to_session_idx]
        com_union = np.zeros((n_cells_result, 3))
        A_union = sparse.lil_array((self.n_plane_pixels, n_cells_result))
        com_weights_added = np.zeros(n_cells_result)

        for other_session_idx, indices in index_map.items():
            if indices.size == 0:
                continue

            other_session = self.session_data[other_session_idx]
            sess_ids = indices[:, 0]
            result_inds = indices[:, 1]

            A_mapped, coms_mapped = other_session.get_flat_footprints_and_coms_mapped_to_session(to_session, sess_ids)
            A_union[:, result_inds] += A_mapped.multiply(other_session.weights[sess_ids])  # type: ignore
            if self.footprint_weight_method == 'mean':
                weights = other_session.weights[sess_ids]
            else:
                assert self.footprint_weight_method == 'max' # only include if weight equals the max value
                weights = (other_session.weights[sess_ids] == self.max_weights_union[result_inds])
            
            com_union[result_inds, :] += coms_mapped.to_numpy() * weights[:, np.newaxis]
            com_weights_added[result_inds] += weights
        
        # Only consider cells that were actually mapped
        com_union /= com_weights_added[:, np.newaxis]
        A_union = sparse.csc_matrix(A_union)

        return A_union, com_union


    def do_k_assignment_matching(self, settings: KAPSettings, dview: DViewType = None) -> MatchingResults:
        # just check to make sure we don't try to use max footprint weight method for K-assignment matching
        if self.footprint_weight_method == 'max':
            raise RuntimeError("'max' footprint_weight_method cannot be used for K-assignment matching")
        return super().do_k_assignment_matching(settings=settings, dview=dview)


    def finish_matching_to_session( 
        self, to_session_idx, reg_results: RegisterROIsResults, union_ids_used: onp.Array1D[np.integer]):
        super().finish_matching_to_session(to_session_idx, reg_results, union_ids_used)

        if self.footprint_weight_method == 'max':
            # update max weight
            to_session = self.session_data[to_session_idx]
            matched_session_inds = reg_results.matched1
            unmatched_session_inds = reg_results.unmatched1
            matched_union_inds = union_ids_used[reg_results.matched2]

            self.max_weights_union[matched_union_inds] = np.maximum(
                self.max_weights_union[matched_union_inds], to_session.weights[matched_session_inds])
            self.max_weights_union = np.concatenate((self.max_weights_union, to_session.weights[unmatched_session_inds]))


@dataclass
class FootprintInterpolatingMatcher(SessionMatcher[SessionMappingDataWithWeighted3DFootprints]):
    """Mapper that uses interpolators to flatten 3D footprints for each Z position"""
    interp_type: Literal['smoothing_spline', 'rbf', 'gaussian'] = 'gaussian'
    include_snr_in_weights: bool = False

    def construct_session_mapping_data(
        self, sess_name: str, remaps_to_others: dict[str, onp.Array3D[np.floating]],
        session_z_offset_um: Optional[float]) -> SessionMappingDataWithWeighted3DFootprints:

        if session_z_offset_um is None:
            raise ValueError('session_z_offset_um is required for footprint interpolation method')

        return SessionMappingDataWithWeighted3DFootprints(
            mouse_id=self.mouse_id, rec_type=self.rec_type, pixel_thr_method=self.pixel_thr_method, pixel_thr=self.binarize_thr,
            sess_name=sess_name, xy_mappings_to_others=remaps_to_others, session_z_offset_um=session_z_offset_um,
            include_snr_in_weights=self.include_snr_in_weights, match_using_3d_footprints=True,
            after_realigning_planes=self.after_realigning_planes)


    def map_footprints_and_coms_from_sessions(
        self, to_session_idx: int, n_cells_result: int, index_map: Mapping[int, onp.Array2D[np.integer]]
        ) -> tuple[sparse.csc_matrix, onp.Array2D[np.floating]]:
        """
        We construct an interpolator for each cell and use it to map footprints from other sessions
        to the average Z position of the current session.
        """
        if not all(indices.shape[1] == 2 for indices in index_map.values()):
            raise ValueError('Each index_map value must be a 2-column matrix')

        # first get a list of mapped footprints from all other sessions 
        to_session = self.session_data[to_session_idx]
        com_union = make_um_df(np.zeros((n_cells_result, 3)), dim_names=['y', 'x', 'plane'])
        weights_added = np.zeros(n_cells_result)

        mapped_footprints: list[footprint_utils.FootprintsPerPlane] = []
        matchings: list[onp.Array1D[np.integer]] = []

        # make border for each cell to speed interpolation
        borders = {i: BorderSpec.maximal(self.dims) for i in range(n_cells_result)}

        for other_session_idx, indices in index_map.items():
            if indices.size == 0:
                continue

            other_session = self.session_data[other_session_idx]
            sess_inds = indices[:, 0]
            result_inds = indices[:, 1]

            # get mapped binarized footprints as well as center of mass for this session
            mapped_fps, coms = other_session.get_mapped_footprints_and_3d_coms(to_session, sess_inds, binarize=True)
            coms.index = result_inds

            # update centers of mass
            weights = other_session.weights[sess_inds]
            com_union = cast(ScaledDataFrame, com_union.add(coms * weights[:, np.newaxis], fill_value=0))
            weights_added[result_inds] += weights

            # remove any that have become empty
            still_nonempty = np.any(mapped_fps.nonempty, axis=0)
            mapped_fps = mapped_fps.select_and_copy(still_nonempty)
            result_inds = result_inds[still_nonempty]

            mapped_footprints.append(mapped_fps)
            matchings.append(result_inds)

            # expand borders to include these footprints
            for plane_bboxes in mapped_fps.bboxes:
                for cell_bbox, result_ind in zip(plane_bboxes, result_inds):
                    borders[result_ind] = BorderSpec.min(borders[result_ind], cell_bbox)
        
        # finish weighted average for COMs
        com_union /= weights_added[:, np.newaxis]

        match self.interp_type:
            case 'smoothing_spline':
                interp_settings = footprint_utils.SmoothingSplineInterpSettings(
                    z_border=self.max_dist_um
                )
            case 'rbf':
                interp_settings = footprint_utils.RBFInterpSettings(
                    um_per_pixel_x=to_session.um_per_pixel_x, um_per_pixel_y=to_session.um_per_pixel_y,
                    max_dist=self.max_dist_um, query_zs=to_session.depths
                )
            case 'gaussian':
                interp_settings = footprint_utils.GaussianAverageSettings(
                    sigma=self.max_dist_um / 2, # 2 sigma ~= radius
                )
            case _:
                raise ValueError('Unknown interp_type')

        fp_interpolators, interp_borders = footprint_utils.footprint_interpolator_per_cell(
            mapped_footprints, matchings, borders, interp_settings
        )

        # finally create sparse matrix with footprints interpolated to each of this session's planes
        # (to compare with 3D footprints from this session)
        A_union_per_plane = [sparse.lil_matrix((n_cells_result, self.n_plane_pixels)) for _ in range(to_session.n_planes)]

        for k_cell, (cell_id, border) in enumerate(interp_borders.items()):
            interpolator = fp_interpolators(int(cell_id))
            for k_plane, depth in enumerate(to_session.depths):
                interp_mask = interpolator(float(depth))
                A_union_per_plane[k_plane][k_cell, border.flatmask(self.dims, order='F')] = interp_mask.ravel(order='F')

        A_union = sparse.hstack(A_union_per_plane, format="csr").T

        return A_union, com_union.to_numpy()


def register_ROIs_multisession_3D(
        mouse_id: Union[int, str], sess_ids: Sequence[Union[int, str]], rec_type='learning_ppc', tags: Union[Sequence[Optional[str]], None] = None,
        grouptag: Optional[str] = None, thresh_cost=0.8, max_dist_um=20., n_matched_weight=0.,
        pixel_thr_method: Literal['nrg', 'max'] = 'nrg', pixel_thr: Optional[float] = None,
        use_saved_xy_offsets=False, saved_offset_filename_fmt: Optional[str] = '{}_daily_offsets.csv',
        use_saved_mappings: Optional[bool] = None, save_mappings_with_grouptag=False,
        planewise_mappings=True, only_count_accepted_for_n_matched=False, include_snr_in_weights=False,
        footprint_weight_method: Literal['mean', 'max'] = 'mean', interpolate_union_footprints=True,
        interp_type: Literal['smoothing_spline', 'rbf', 'gaussian'] = 'gaussian',
        sort_sessions_by_z_offset=True, use_kap=True, kap_settings: Optional[KAPSettings] = None, dview: DViewType = None) -> dict:
    """
    Register ROIs for individual planes while keeping track of the estimated Z position
    for each ROI, based on size of ROI in each session and estimated Z of each plane
    in each session. Z offset between each ROI and planes of the current session is taken into
    account when scoring ROI matches.

    Args:
        mouse_id...max_dist_um:
            See register_ROIs_multisession, register_ROIs (except max_dist_um is in um instead of pixels)

        n_matched_weight (float):
            How much to weight how many previous sessions each ROI has matched with when making matchings.
            Any value > 0 will bias the algorithm towards matching with ROIs with more previous matched sessions.
            each column i of the distance matrix passed to the Hungarian algorithm
            (corresponding to union ROIs) is raised to the power of (1 + weight * (n_matched[i]-1)).
            This is not necessary with new default interpolation and matching settings.

        pixel_thr_method (Literal['nrg', 'max']):
            Method of thresholding pixel values in each ROI to obtain a weight for combining with other
            ROIs based on number of pixels. Either cumulative energy or fraction of max value.
            Edited 2026-09-14: also now controls thresholding for matching ROIs.
        
        pixel_thr (Optional[float]):
            The value of the energy or max threshold, see above. Defaults to 0.9 for energy or 0.2 for max.
            Edited 2026-09-14: also now controls thresholding for matching ROIs.

        use_saved_xy_offsets (bool):
            Load X/Y um offsets of each session from the first from a file and convert to pixels.
            Otherwise, estimates rigid offsets using guess_yx_positions_multiple.
            Either way, this is only used as the initial seed for nonrigid XY alignment.
        
        saved_offset_filename_fmt (Optional[str]):
            Filename of saved um offsets, used for Z offsets and X/Y if use_saved_xy_offsets is true.
            Can be a format string that takes mouse_id as a parameter.
            If None (which is not the default), does not load any offsets and ignores Z position.
        
        use_saved_mappings (Optional[bool]):
            Whether to load nonrigid mappings between pairs of sessions from a file:
            - If False, skips trying to load and just computes the mappings
            - If True, only loads and errors if they are not available
            - If None (default), tries to load, and computes whichever are missing if they are not available.

        save_mappings_with_grouptag (bool):
            If new mappings are computed, whether the file they're saved in should have the grouptag or not.
            Since all new files have a timestamp, and when loading all saved files are considered and params are compared,
            avoiding overwriting is no longer a concern, so this defaults to "False" to maximize usability for other runs.
        
        planewise_mappings (bool):
            Whether to use planewise mapping method rather than assuming that the X/Y mapping is the same for each plane.
        
        interpolate_union_footprints (bool):
            Use an alternate method that interpolates the footprints of all matched sessions to the Z locations of the
            current session rather than flattening them, and does not use distance.

        sort_sessions_by_z_offset (bool):
            If true, reorder sessions to process them from closest to furthest to the median of Z offsets
            Irrelevant when using most KAP algorithms

        use_kap (bool):
            Whether to use K-assignment matching (https://inspiros.github.io/kap) rather than the old sequential
            matching method. 

        kap_settings (optional KAPSettings):
            Algorithm  & other settings to use for K-assignment matching, if use_kap is True. None = use default KAPSettings().
            See here: https://inspiros.github.io/kap/algorithms.html
    """
    if len(sess_ids) == 0:
        raise ValueError('Must include at least one session in registration')

    if pixel_thr is None:
        pixel_thr = 0.9 if pixel_thr_method == 'nrg' else 0.2

    sess_names = make_sess_names(sess_ids, tags)

    if use_kap and kap_settings is None:
        kap_settings = KAPSettings()
    elif not use_kap:
        kap_settings = None
    # now kap_settings is None iff use_kap is False

    ## Step 0: load sessions being used and log differences in params to ensure we're not doing something 
    # we didn't mean to. TODO maybe use UUIDs for later steps to make absolutely sure they're using 
    # the right data (though they should all use load_latest) or allow UUIDs to be passed here.
    ref_sess = cma.load_latest(mouse_id, sess_names[0], rec_type=rec_type)
    ref_params = ref_sess.params
    ref_md = ref_sess.metadata
    
    # params that may be expected to differ between sessions and that's not a problem 
    expected_different_params = ('conversion.odd_row_ndead', 'conversion.odd_row_offset', 'patch.border_pix')

    for sess_name in sess_names[1:]:
        other_sess = cma.load_latest(mouse_id, sess_name, rec_type=rec_type)
        differing_params = list(ref_params.get_differing_params(
            other_sess.params, metadata=ref_md, extra_params_to_exclude=expected_different_params))
        
        if len(differing_params) > 0:
            logging.warning(f'Params differ between {sess_names[0]} and {sess_name}: ' + ', '.join(differing_params))

    ## Step 1: load estimated rigid offsets
    if saved_offset_filename_fmt is None:
        logging.info('Matching without offsets; ignoring Z axis')
        daily_offsets_um = None
        offset_file = None
    else:
        daily_offsets_um = load_offsets_for_sessions(
            mouse_id, sess_names, rec_type=rec_type, filename_fmt=saved_offset_filename_fmt)
        offset_file = saved_offset_filename_fmt.format(mouse_id)

        if sort_sessions_by_z_offset:
            med_z = daily_offsets_um['z'].median()
            sort_inds = np.argsort(np.abs(daily_offsets_um['z'].to_numpy() - med_z), stable=True)
            daily_offsets_um: ScaledDataFrame = daily_offsets_um.iloc[sort_inds, :]
            sess_names = daily_offsets_um.index.tolist()
            logging.info('Sorted session order: ' + ', '.join(sess_names))

    sess_ids, tags = split_sess_names(sess_names)

    ## Step 2: get nonrigid X/Y mappings between sessions
    xy_remaps, xy_remap_path = load_or_compute_remaps_for_sessions(
        mouse_id, sess_names, rec_type=rec_type, grouptag=grouptag, use_saved_mappings=use_saved_mappings,
        save_mappings_with_grouptag=save_mappings_with_grouptag, rigid_offsets=daily_offsets_um,
        use_rigid_offsets_for_yx_guess=use_saved_xy_offsets, planewise=planewise_mappings,
        after_realigning_planes=True)
        
    ## Step 3: load each session and collect masks, COMs, mappings, etc.
    logging.info('Loading ROI info from each session')

    if interpolate_union_footprints:
        SessionMatcherClass = partial(FootprintInterpolatingMatcher, interp_type=interp_type)
    else:
        SessionMatcherClass = partial(FootprintFlatteningMatcher,
            planewise_mappings=planewise_mappings, footprint_weight_method=footprint_weight_method)
    
    session_matcher: SessionMatcher = SessionMatcherClass(
        mouse_id=mouse_id, sess_names=sess_names, xy_remaps=xy_remaps, rec_type=rec_type,
        daily_offsets_um=daily_offsets_um, pixel_thr_method=pixel_thr_method, pixel_thr=pixel_thr,
        n_matched_weight=n_matched_weight, only_count_accepted_for_n_matched=only_count_accepted_for_n_matched,
        thresh_cost=thresh_cost, max_dist_um=max_dist_um, include_snr_in_weights=include_snr_in_weights,
        after_realigning_planes=True
    )

    ## Step 4: Do the matching
    if kap_settings is None:
        matching_res = session_matcher.do_sequential_matching()
        ## TODO: could add a merging step between union cell IDs that don't appear in the same
        # sessions and have max cost below a lower threshold
    else:
        matching_res = session_matcher.do_k_assignment_matching(settings=kap_settings, dview=dview)
    
    ## Step 5: compile data and save
    matchings: list[np.ndarray] = []
    costs: list[np.ndarray] = []
    included_rois: list[np.ndarray] = []
    assignments = np.full((matching_res.n_cells_union, len(sess_names)), np.nan)
    accepted = np.zeros((matching_res.n_cells_union, len(sess_names)), dtype=bool)

    for i, (sess, assgn_col, accept_col) in enumerate(zip(session_matcher.session_data, assignments.T, accepted.T)):
        matchings.append(matching_res.matchings[i])
        costs.append(matching_res.costs[i])
        this_included_rois = sess.session_cell_ids
        included_rois.append(this_included_rois)
        assgn_col[matchings[-1]] = this_included_rois
        accept_col[matchings[-1]] = np.isin(this_included_rois, sess.accepted)
    
    save_data = tabularize_multisession_data(
        mouse_id=mouse_id, included_rois=included_rois, rec_type=rec_type, processed_sess_ids=sess_ids,
        processed_tags=[tag or '' for tag in tags], cnmf_uuids=[sess.uuid for sess in session_matcher.session_data],
        grouptag=grouptag or '', assignments=assignments, accepted=accepted, matchings=matchings,
        costs=costs, cell_subset_name='', xy_remap_file=os.path.split(xy_remap_path)[1], offset_file=offset_file,
        dates=[data.scan_date for data in session_matcher.session_data], planewise=planewise_mappings,
        n_matched_weight=n_matched_weight, only_count_accepted_for_n_matched=only_count_accepted_for_n_matched,
        interpolate_union_footprints=interpolate_union_footprints, interp_type=interp_type,
        after_realigning_planes=True, use_kap=use_kap, kap_settings=asdict(kap_settings) if kap_settings else None,
        pairwise_match_costs=matching_res.pairwise_match_costs
    )
    save_multisession(save_data)
    return save_data


def rebuild_session_mapping_data_and_footprints(
        align_results: dict, offset_file: Optional[str] = None) -> tuple[list[SessionMappingData], list['footprint_utils.FootprintsPerPlane']]:
    """
    Gather session-mapping data and per-plane footprints from a completed multisession alignment run.
        - offset_file: can be provided to override Z offsets or fill in if the file was not saved with results.
    TODO maybe delete or change to creating a SessionMatcher; since matchings aren't stored in SessionMappingData anymore it's not very useful
    """
    # Unpack align_results into typed variables
    mouse_id: int = align_results['mouse_id']
    rec_type: str = align_results['rec_type']
    sessions: pd.DataFrame = align_results['sessions']
    matchings: pd.DataFrame = align_results['matchings']
    xy_remap_file: str = align_results['xy_remap_file']
    planewise: bool = align_results.get('planewise', False)
    used_interpolator: bool = align_results.get('interpolate_union_footprints', False)
    after_realign: bool = align_results.get('after_realigning_planes', False)

    sess_ids: list[int] = list(sessions.loc[:, 'sess_id'])
    tags: list[str] = list(sessions.loc[:, 'tag'])
    sess_names: list[str] = list(sessions.loc[:, 'sess_name'])

    # we read offset_file from align_results unless it was provided
    if offset_file is None and not (offset_file := align_results.get('offset_file')):
        raise RuntimeError('Z offsets required to make per-plane session mapping data')
    
    try:
        offsets_um = load_offsets_for_sessions(
            mouse_id, sess_ids=sess_ids, rec_type=rec_type, tags=tags, filename_fmt=offset_file)
    except FileNotFoundError as e:
        raise RuntimeError('Rigid offsets file not found') from e
    except KeyError as e:
        raise RuntimeError('Not all session dates found in rigid offsets file') from e

    z_offsets = offsets_um.loc[:, 'z'].to_numpy()
    xy_remap_path = os.path.join(get_processed_dir(mouse_id, rec_type=rec_type), 'alignment', xy_remap_file)
    b_found, all_remaps = load_remaps_allpairs(xy_remap_path, sess_names)
    if not all(b_found):
        raise RuntimeError('Not all nonrigid mappings for these sessions found in ' + xy_remap_file)

    session_data: list[SessionMappingData] = []
    footprints_per_plane: list[footprint_utils.FootprintsPerPlane] = []

    for i, (sess_id, tag, remaps_to_others, z_offset) in enumerate(zip(sess_ids, tags, all_remaps, z_offsets)):
        sess_name = (other_names := sess_names.copy()).pop(i)
        remap_dict = {name: remap for name, remap in zip(other_names, remaps_to_others)}
        session_cell_ids = matchings.session_cell_id[matchings.sess_name == sess_name].to_numpy()

        if used_interpolator:
            cls = partial(SessionMappingDataWithWeighted3DFootprints, match_using_3d_footprints=True)
        elif planewise:
            cls = partial(SessionMappingDataWithWeighted3DFootprints, match_using_3d_footprints=False)
        else:
            cls = SessionMappingDataWithWeightedFootprints

        this_session_data = cls(
            mouse_id=mouse_id, sess_name=sess_name, xy_mappings_to_others=remap_dict,
            rec_type=rec_type, cell_id_subset=session_cell_ids, session_z_offset_um=z_offset,
            after_realigning_planes=after_realign
        )
        session_data.append(this_session_data)

        footprints_per_plane.append(footprint_utils.FootprintsPerPlane.load_from_session(
            mouse_id=mouse_id, sess_id=sess_id, tag=tag, session_z_offset_um=z_offset,
            rec_type=rec_type, session_cell_ids=session_cell_ids, realigned_from_mcorr=after_realign
        ))
    
    # validate that dimensions match
    if len(footprints_per_plane) > 1:
        dims = footprints_per_plane[0].dims
        if not all(fp.dims == dims for fp in footprints_per_plane[1:]):
            raise RuntimeError('Not all dimensions match across requested sessions')

    return session_data, footprints_per_plane