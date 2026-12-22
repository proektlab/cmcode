"""Utilities for saving/loading data such as dealing with changes to conventions, etc."""
from copy import copy
from dataclasses import replace
from glob import glob
import logging
import os
from pathlib import Path
import shutil
from typing import Any, Optional, Literal

from caiman.source_extraction.cnmf.params import CNMFParams
import numpy as np

from cmcode import caiman_analysis as cma, caiman_params as cmp
from cmcode.util.paths import normalize_path, params_file_for_result
from cmcode.util.sbx_data import get_sess_ids_and_trial_numbers_from_files


def reconstruct_sessdata_obj(sessdata: 'cma.SessionAnalysis', loaded_info: dict[str, Any]):
    """
    To be called from the SessionAnalysis constructor with the unpickled fields passed in.
    Each step depends on the previous ones:
    1. Bring loaded_info up to date with the current fields (may move result files on disk)
    2. Build the params object from loaded_info, removing params-related entries
    3. Copy the remaining fields to sessdata, then apply fixes that need the full object
    """
    _update_loaded_fields(loaded_info)
    sessdata.params = _params_from_loaded_fields(loaded_info)

    for key, val in loaded_info.items():
        setattr(sessdata, key, val)

    _fix_mc_result(sessdata)
    _validate_or_write_missing_params_files(sessdata)


# obsolete fields that we don't care about anymore
# ('gridsearch_batch_path' is now a property that creates the batch file if it doesn't exist)
_FIELDS_TO_DISCARD = ['structural_sbx_files', 'structural_offset', 'structural_tif_file', 'tag_base', 'tif_file', 'corr_planes',
                      'cnmf_fit1', 'cnmf_fit1_filename', 'cnmf_fit2', 'image_dir', 'gridsearch_batch_path']

# fields that used to be stored on SessionAnalysis but are now part of SessionAnalysisParams.
# Only used to build params for sessions saved with cnmf_params; several are now read-only properties.
_LEGACY_PARAMS_FIELDS = ['odd_row_offset', 'downsample_factor', 'crop', 'odd_row_ndeads', 'highpass_cutoff',
                         'crossplane_merge_thr', 'seed_params', 'snr_type']


def _update_loaded_fields(loaded_info: dict[str, Any]):
    """
    Modify loaded_info in place to match the current SessionAnalysis fields: fill in missing fields,
    discard or rename old ones, normalize paths, and move result files saved before stage subdirectories
    were introduced. The sections must run in this order.
    """
    # 1. Set missing fields to what they would have been before these fields were added
    if 'tag' not in loaded_info:
        loaded_info['tag'] = None

    if 'source_sessions' not in loaded_info:
        loaded_info['source_sessions'] = [loaded_info['sess_id']]

    for field in ['plane_tifs', 'mc_result', 'mmap_file_transposed']:
        if field not in loaded_info:
            loaded_info[field] = None

    # mmap_file_transposed used to be stored in mc_result.
    # (This comes before normalizing paths so that it gets normalized as its own field.)
    if (mc_result := loaded_info['mc_result']) is not None and mc_result.mmap_file_transposed is not None:
        if loaded_info['mmap_file_transposed'] is None:
            loaded_info['mmap_file_transposed'] = mc_result.mmap_file_transposed
        loaded_info['mc_result'] = replace(mc_result, mmap_file_transposed=None)

    if 'rec_type' not in loaded_info:
        if loaded_info.get('data_dir'):
            loaded_info['rec_type'] = os.path.split(os.path.split(loaded_info['data_dir'])[0])[1]
        else:
            loaded_info['rec_type'] = None

    # 2. Discard obsolete fields and rename ones that changed
    for field in _FIELDS_TO_DISCARD:
        loaded_info.pop(field, None)

    _rename_field(loaded_info, 'frames_per_trial', '_frames_per_trial')  # public name is now a lazy property
    if isinstance(loaded_info.get('_frames_per_trial'), list):
        # better to avoid lists for exporting
        loaded_info['_frames_per_trial'] = np.array(loaded_info['_frames_per_trial'])

    _rename_field(loaded_info, 'cnmf_fit2_filename', 'cnmf_fit_filename')

    # 3. Normalize paths
    for field in cma.SessionAnalysis.PATH_FIELDS:
        if field in loaded_info:
            loaded_info[field] = normalize_path(loaded_info[field])

    # 4. Deal with SBX files (after path normalization)
    try:
        sbx_files: list[str] = loaded_info['sbx_files']
    except KeyError as e:
        raise RuntimeError('sbx_files not found; must be present to load SessionAnalysis') from e

    if 'trial_numbers' not in loaded_info or 'source_session_per_trial' not in loaded_info:
        loaded_info['source_session_per_trial'], loaded_info['trial_numbers'], b_valid = \
            get_sess_ids_and_trial_numbers_from_files(sbx_files)
        if not all(b_valid):
            raise RuntimeError('Session or trial numbers could not be inferred from some sbx filenames')

    # 5. Move result files into their stage subdirectories
    # Plane TIFs go in the 'conversion' subdir
    if (plane_tifs := loaded_info['plane_tifs']) is not None:
        new_plane_tifs = []
        for plane_tif in plane_tifs:
            file_dir, filename = os.path.split(plane_tif)
            if os.path.basename(file_dir) == 'conversion':
                new_plane_tifs.append(plane_tif)
                continue

            new_file_dir = os.path.join(file_dir, 'conversion')
            os.makedirs(new_file_dir, exist_ok=True)
            new_path = os.path.join(new_file_dir, filename)
            _move_to_new_location(plane_tif, new_path)
            new_plane_tifs.append(new_path)
        loaded_info['plane_tifs'] = new_plane_tifs

    # CNMF results go in the 'cnmf' subdir. Only fits saved directly in the data dir (non-mesmerize runs,
    # which are deprecated) are moved; for other paths within the data dir, only the path is changed.
    if (cnmf_fn := loaded_info.get('cnmf_fit_filename')) is not None:
        data_dir = loaded_info.get('data_dir')
        if data_dir is None:
            raise RuntimeError('data_dir is a required field but is missing from the loaded info')

        cnmf_path = Path(cnmf_fn)
        if cnmf_path.is_relative_to(data_dir) and (rel_path := cnmf_path.relative_to(data_dir)).parts[0] != 'cnmf':
            new_path = Path(data_dir) / 'cnmf' / rel_path
            loaded_info['cnmf_fit_filename'] = str(new_path)

            if cnmf_path.parent.resolve() == Path(data_dir).resolve():
                os.makedirs(new_path.parent, exist_ok=True)
                _move_to_new_location(cnmf_fn, str(new_path))


def _rename_field(loaded_info: dict[str, Any], old_name: str, new_name: str):
    """Move loaded_info[old_name] to new_name, unless new_name already has a value (other than None)"""
    if old_name in loaded_info:
        old_val = loaded_info.pop(old_name)
        if loaded_info.get(new_name) is None:
            loaded_info[new_name] = old_val


def _move_to_new_location(old_path: str, new_path: str):
    """
    Move a result file to its new location if it exists at the old one.
    If it exists in both places, keep using the file at the new location and issue a warning.
    """
    if not os.path.exists(old_path):
        return

    if os.path.exists(new_path):
        logging.warning(f'File {os.path.basename(old_path)} exists in both {os.path.dirname(old_path)} and '
                        f'{os.path.dirname(new_path)}. Using file at new location; consider deleting one of them '
                        'to avoid confusion.')
    else:
        shutil.move(old_path, new_path)
        logging.info(f'Moved {old_path} to {new_path}')


def _params_from_loaded_fields(loaded_info: dict[str, Any]) -> cmp.SessionAnalysisParams:
    """
    Find or create the SessionAnalysisParams object for a loaded session. Ideally, load it from the
    JSON file saved next to the session file; this is the canonical representation.
    Removes params-related entries (including legacy fields that are now part of params) from loaded_info.
    Expects loaded_info to have gone through _update_loaded_fields.
    """
    # pop these out to start with to ensure they are deleted from loaded_info
    params: Optional[cmp.SessionAnalysisParams] = loaded_info.pop('params', None)
    cnmf_params: Optional[CNMFParams] = loaded_info.pop('cnmf_params', None)
    sess_filename: str = loaded_info.pop('sess_filename')
    legacy = {field: loaded_info.pop(field) for field in _LEGACY_PARAMS_FIELDS if field in loaded_info}

    json_filename = os.path.splitext(sess_filename)[0] + '.json'

    if os.path.exists(json_filename):
        return cmp.SessionAnalysisParams.read_from_file(json_filename)

    if params is not None:
        return params

    if cnmf_params is None:
        raise ValueError('Cannot construct SessionAnalysis without params JSON file or either params or cnmf_params field')

    # build params from CNMF params and fields that used to be stored on the object
    conversion = cmp.ConversionParams(**{
        conv_field: legacy[conv_field]
        for conv_field in ['odd_row_offset', 'downsample_factor', 'crop'] if conv_field in legacy
    })

    if 'odd_row_ndeads' in legacy:
        conversion = conversion.replace(odd_row_ndead=legacy['odd_row_ndeads'])

    if (rec_type := loaded_info.get('rec_type')) and rec_type in ('learning_ppc_dlx', 'dlx_calibration'):
        # set channel for structural rec types to 1
        conversion = conversion.replace(channel=1)


    # old method was to auto adjust indices only if rigid shifts were used
    mcorr_extra = cmp.McorrParamsExtra(
        _indices_are_adjusted=bool(loaded_info.get('mc_result') and not cnmf_params.motion['pw_rigid']))


    transposition = cmp.TranspositionParams(**
        {'highpass_cutoff': legacy['highpass_cutoff']} if 'highpass_cutoff' in legacy else {}
    )


    # try to infer seed params from the existing seed file, if any
    cnmf_extra = cmp.CNMFParamsExtra()
    got_seed_params = False
    cnmf_fit_filename: Optional[str] = loaded_info.get('cnmf_fit_filename')
    if cnmf_fit_filename is not None:
        # look for Ain... file in same directory (should be mesmerize directory)
        logging.info('Trying to infer seed params from seed file...')
        cnmf_run_dir = os.path.split(cnmf_fit_filename)[0]
        matching_files = glob('Ain_*.npy', root_dir=cnmf_run_dir)
        if len(matching_files) == 1:
            seed_path = os.path.join(cnmf_run_dir, matching_files[0])
            cnmf_extra = cnmf_extra.replace(seed_params=cmp.SeedParams.infer_from_seed_path(seed_path))
            got_seed_params = True
            logging.info('Successfully inferred seed params')
        elif len(matching_files) == 0:
            logging.info('No seed file found; assuming no seed was used')
        else:
            logging.warning('Failed to infer seed params: multiple seed files found')

    if not got_seed_params and 'seed_params' in legacy:
        # saved seed params take lower precedence. small chance it does not match CNMF results.
        logging.info('Loading seed params saved in SessionAnalysis object')
        cnmf_extra = cnmf_extra.replace(seed_params=legacy['seed_params'])

    cnmf_post = cmp.CNMFPostprocessParams(**
        {'crossplane_merge_thr': legacy['crossplane_merge_thr']} if 'crossplane_merge_thr' in legacy else {})

    snr_type: Optional[Literal['normal', 'gamma']] = None
    if 'snr_type' in legacy:
        snr_type = legacy['snr_type']
    elif cnmf_fit_filename is not None:
        # try to infer from CNMF estimates
        cnmf_fit = cma.load_cnmf(cnmf_fit_filename, quiet=True)
        if cnmf_fit is None:
            # same as SessionAnalysis.cnmf_fit: CNMF results that can't be loaded are treated as invalidated
            loaded_info['cnmf_fit_filename'] = None
        else:
            # set snr type based on whether gamma SNR values are populated
            snr_type = 'normal' if cnmf_fit.estimates.snr_gamma_vals is None else 'gamma'

    eval_extra = cmp.EvalParamsExtra(**{'snr_type': snr_type} if snr_type else {})

    return cmp.SessionAnalysisParams.from_cnmf_params(
        cnmf=cnmf_params, conversion=conversion, mcorr_extra=mcorr_extra, transposition=transposition,
        cnmf_extra=cnmf_extra, cnmf_post=cnmf_post, eval_extra=eval_extra
    )


def _fix_mc_result(sessdata: 'cma.SessionAnalysis'):
    """fix motion correction results if necessary (so els holoview can be retrieved)"""
    if sessdata.mc_result is not None:
        updates = {}
        if sessdata.mc_result.dims is None:
            updates['dims'] = sessdata.plane_size
        if sessdata.mc_result.motion_params is None:
            # need motion params to reconstruct MotionCorrect object
            updates['motion_params'] = copy(sessdata.params.motion)

        if updates:
            sessdata.mc_result = replace(sessdata.mc_result, **updates)


def _validate_or_write_missing_params_files(sessdata: 'cma.SessionAnalysis'):
    """
    Validate existing params files and/or write missing params files for result files.
    
    For most results, the exact parameters that were used are not saved outside of params files,
    so we just have to assume when loading the first time after the SessionAnalysisParams feature
    was added that we were diligent about re-running stages after changing relevant parameters.

    For CNMF, we can check against the params in mesmerize, and if they don't match,
    write the params that were actually used, then invalidate according to what doesn't match.
    """
    def check_file(file_path: str, stage: cmp.AnalysisStage, file_desc: str) -> Optional[bool]:
        """
        Check one file, invalidating stage and returning False if params don't match
        and returning None and writing out params if no params file was found.
        """
        try:
            nonmatching_params = list(sessdata.get_nonmatching_params_for_result_file(file_path, stage))
            if len(nonmatching_params) > 0:
                logging.warning(file_desc + ' had non-matching parameters: ' + ', '.join(nonmatching_params))
                sessdata.invalidate_from_stage(stage)
                return False
        except FileNotFoundError:
            # assume current params are correct
            logging.info('Writing missing parameters for ' + file_desc)
            sessdata.write_params_for_result_file(file_path, stage)
        return True

    if sessdata.plane_tifs is not None:
        for k_plane, plane_file in enumerate(sessdata.plane_tifs):
            file_desc = f'plane {k_plane} TIF file'
            valid = check_file(plane_file, cmp.AnalysisStage.CONVERT, file_desc)
            if valid is False:
                return
            
    # to know where to invalidate if motion params saved in CNMF don't match
    # we assume the farthest back we will have to go is the conversion step
    last_validated_stage = cmp.AnalysisStage.CONVERT

    if sessdata.mc_result is not None:
        for k_plane, mcorr_file in enumerate(sessdata.mc_result.mmap_files):
            file_desc = f'plane {k_plane} motion correction'
            valid = check_file(mcorr_file, cmp.AnalysisStage.MCORR, file_desc)
            if valid is True:
                last_validated_stage = cmp.AnalysisStage.MCORR
            elif valid is False:
                return
    
    if sessdata.mmap_file_transposed is not None:
        valid = check_file(sessdata.mmap_file_transposed, cmp.AnalysisStage.TRANSPOSE,
                             'transposed/concatenated mmap file')
        if valid is True:
            last_validated_stage = cmp.AnalysisStage.TRANSPOSE
        elif valid is False:
            return
    
    if sessdata.cnmf_fit_filename is not None:
        try:
            if not sessdata.result_file_matches_params(
                sessdata.cnmf_fit_filename, cmp.AnalysisStage.CNMF_POST, raise_on_missing_params=True):
                logging.warning('CNMF had non-matching parameters')
                sessdata.invalidate_from_stage(cmp.AnalysisStage.CNMF_POST)
        except FileNotFoundError:
            logging.info('Params file not found for CNMF')
            # find params from the CNMF object itself and write missing params file
            # assume here that any params not saved with CNMF match what is in the object.
            cnmf_run_params, invalid_stage = sessdata.params.change_from_cnmf_h5_and_get_stage_to_invalidate(
                sessdata.cnmf_fit_filename, metadata=sessdata.metadata
            )

            params_file = params_file_for_result(sessdata.cnmf_fit_filename)
            logging.info('Writing missing parameters for CNMF')
            cnmf_run_params.write_params(params_file, stage=cmp.AnalysisStage.EVAL)

            if invalid_stage is None:
                # It matches, we can update our params (only things that don't matter for comparison)
                logging.info('CNMF batch item was saved with compatible parameters - updating params')
                sessdata.params = cnmf_run_params
            else:
                # don't just invalidate this stage, because we're doing something different here:
                # we know the given stage doesn't match the CNMF results, not our current params.
                # If we have params files for previous stages, we know those results do match our params,
                # so we can keep them. But otherwise, it's ambiguous what happened, so
                # invalidate from where there is a mismatch to be safe.
                logging.warning('CNMF batch item was saved with incompatible parameters - invalidating')
                sessdata.invalidate_from_stage(cmp.AnalysisStage(max(invalid_stage, last_validated_stage)))


