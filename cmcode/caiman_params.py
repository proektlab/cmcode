from collections.abc import Container, Iterator, Collection, Sequence, Mapping
from copy import deepcopy
from datetime import date
from enum import IntEnum, auto
from functools import cache
import h5py
from itertools import batched
import logging
import math
import os
from pathlib import Path
from typing import Optional, Literal, Union, Any, Annotated, cast, Self
from typing_extensions import TypedDict
import warnings

from caiman.source_extraction.cnmf import params
from caiman.source_extraction.cnmf.utilities import all_same
from caiman.utils.utils import recursively_load_dict_contents_from_group
import numpy as np
import pandas as pd
from pydantic import (BaseModel, ConfigDict, TypeAdapter, BeforeValidator,
                      Field, PrivateAttr, model_validator)
from pydantic.dataclasses import dataclass, is_pydantic_dataclass
from pydantic.json_schema import PydanticJsonSchemaWarning

from cmcode.util import types, paths, image


# pydantic helpers
def list_from_ndarray(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj

ReadNDArray = BeforeValidator(list_from_ndarray)

def border_from_spec(obj: Any) -> Any:
    if isinstance(obj, image.BorderSpec):
        return obj.ceil()
    return obj

class Border(TypedDict):
    """Same as Border in mesmerize-core, but using typing_extensions to make pydantic happy"""
    left: int
    right: int
    top: int
    bottom: int

BorderDict = Annotated[Border, BeforeValidator(border_from_spec)]


def real_fields(cls: type) -> dict[str, str]:
    """
    Get field names of a Pydantic dataclass that are not excluded
    Returns a mapping of field names to aliases.
    """
    if not is_pydantic_dataclass(cls):
        raise ValueError('real_fields can only be used on a Pydantic dataclass')
    return {name: val.alias or name for name, val in cls.__pydantic_fields__.items() if val.exclude is not True}


@dataclass(kw_only=True, frozen=True)
class StageParams:
    """Params for a particular analysis stage (abstract base class)"""
    __pydantic_config__ = ConfigDict(extra='forbid', serialize_by_alias=True, ser_json_inf_nan='constants')

    @classmethod
    @cache
    def input_params(cls) -> set[str]:
        """Param names that can be used in constructor etc. (excludes purely computed fields)"""
        ta = TypeAdapter(cls)
        # we don't care if some defaults aren't serializable
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=PydanticJsonSchemaWarning, message='Default value')
            return set(ta.json_schema(mode='validation')['properties'].keys())
    
    @classmethod
    @cache
    def params(cls) -> set[str]:
        """Parameters available to read from this group"""
        # Use the JSON schema to ensure we respect excluded fields, etc
        ta = TypeAdapter(cls)
        # we don't care if some defaults aren't serializable
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=PydanticJsonSchemaWarning, message='Default value')
            return set(ta.json_schema(mode='serialization')['properties'].keys())


    def get_differing_params(self, other: Self, metadata: dict[str, Any], ignore: Collection[str] = ()) -> Iterator[str]:
        """Find names of parameters that are different between self and other"""
        for param, alias in real_fields(type(self)).items():
            if param in ignore or alias in ignore:
                continue

            mine = getattr(self, param)
            others = getattr(other, param)
            if isinstance(mine, StageParams):
                if isinstance(others, type(mine)):
                    for subparam in mine.get_differing_params(others, metadata):
                        yield f'{alias}.{subparam}'
                else:
                    yield alias
            elif not all_same(mine, others):
                yield alias


    def matches(self, other: Self, metadata: dict[str, Any]) -> bool:
        """Find whether any parameters differ between self and other"""
        return not any(self.get_differing_params(other, metadata=metadata))

    def __eq__(self, other):
        if isinstance(other, type(self)):
            return self.matches(other, metadata={})  # test param match without assuming any metadata
        return NotImplemented
    
    def replace(self, **replacements) -> Self:
        """Make copy with replacements; like dataclasses.replace but recursing on other StageParams"""
        ta = TypeAdapter(type(self))
        param_dict = ta.dump_python(self, round_trip=True)

        # update the dict while recursing into other StageParams instances
        for key, val in replacements.items():
            if key not in self.input_params():
                if key in self.params():
                    raise KeyError(f'Key {key} is computed from other parameters and cannot be set directly')
                else:
                    raise KeyError(f'Cannot replace unknown key {key}')

            my_val = getattr(self, key)
            if isinstance(my_val, StageParams) and isinstance(val, Mapping):
                val = my_val.replace(**val)
            param_dict[key] = val
        
        return ta.validate_python(param_dict)

    # support copy.replace (for 3.13 and above)
    __replace__ = replace


# note: in the below params classes, defaults reflect the original values of each parameter/the
# value used if it is left unspecified when calling subroutines,
# which is not necessarily the same as the default when creating a new SessionAnalysis object.

# TODO: add stage params for file discovery (START stage) including trials_to_exclude, raw_dir, etc.


@dataclass(kw_only=True, frozen=True, eq=False)
class ConversionParams(StageParams):
    """Settings for convert_to_tif"""
    crop: BorderDict = Field(default_factory=lambda: Border(left=0, right=0, top=0, bottom=0))  # borders to crop out of image
    downsample_factor: Optional[int] = None
    keep_3d: bool = False

    # arguments to sbx_chain_to_tif
    channel: int = 0
    odd_row_offset: Optional[int] = None      # horizontal pixel offset of odd rows to correct
    # number of saturated pixels at the left of odd rows for each file (before any cropping)
    odd_row_ndead: Optional[list[int]] = None
    bigtiff: bool = True
    imagej: bool = False
    to32: Optional[bool] = None
    dtype: Optional[str] = None  # overrides to32
    chunk_size: Optional[int] = 100
    force_estim_ndead_offset: bool = False
    interp: bool = True
    dead_pix_mode: Union[bool, params.LitStr[Literal['copy', 'min']]] = 'copy'

    def get_differing_params(self, other: Self, metadata: dict[str, Any], ignore: Collection[str] = ()) -> Iterator[str]:
        """Determine whether loaded params are compatible with current ones"""
        # build list of fields that don't matter for outputs with current settings (or are checked separately)
        irrelevant_fields = {'chunk_size', 'odd_row_offset', 'odd_row_ndead', 'force_estim_ndead_offset'}.union(ignore)

        other_max_ndead = None if other.odd_row_ndead is None else max(other.odd_row_ndead, default=0)
        self_max_ndead = None if self.odd_row_ndead is None else max(self.odd_row_ndead, default=0)
        other_offset = other.odd_row_offset
        self_offset = self.odd_row_offset

        scan_mode = metadata.get('scanning_mode')
        if scan_mode == 'unidirectional':
            # set odd_row_offset and odd_row_ndead as they are in the actual function
            # Note this can only make max_ndead and offset compare equal when they wouldn't otherwise, not
            # vice versa (as well as ignore interp/dead_pix_mode). We skip if we don't know the scan mode.
            if not other.force_estim_ndead_offset:
                if other_max_ndead is None:
                    other_max_ndead = 0
                if other_offset is None:
                    other_offset = 0
            
            if not self.force_estim_ndead_offset:
                if self_max_ndead is None:
                    self_max_ndead = 0
                if self_offset is None:
                    self_offset = 0
        
        if (scan_mode is None and 'force_estim_ndead_offset' not in ignore 
            and other.force_estim_ndead_offset != self.force_estim_ndead_offset
            and (self_max_ndead == other_max_ndead == None or self_offset == other_offset == None)):
            # if we don't know the scanning mode, assume that a difference in force_estim_ndead_offset matters
            # even though it might not. In the unidirectional case, the above logic tests whether it actually
            # affects max_ndead and offset.
            yield 'force_estim_ndead_offset'

        if self_max_ndead == 0 and other_max_ndead == 0 and self_offset == 0 and other_offset == 0:
            # no correction to be done, can ignore dead pixel fields
            irrelevant_fields |= {'interp', 'dead_pix_mode'}

        if 'odd_row_ndead' not in ignore and self_max_ndead != other_max_ndead:
            yield 'odd_row_ndead'

        if 'odd_row_offset' not in ignore and self_offset != other_offset:
            yield 'odd_row_offset'

        yield from super().get_differing_params(other, metadata, ignore=irrelevant_fields)


@dataclass(kw_only=True, frozen=True, eq=False)
class Suite2pRegistrationParams(StageParams):
    """
    Params for registration using Suite2p
    See https://suite2p.readthedocs.io/en/latest/parameters/#registration for definitions
    (Note some defaults here differ from Suite2p defaults)
    """
    nimg_init: int = 400
    maxregshift: float = 0.1
    do_bidiphase: bool = False  # by default handled in conversion step
    bidiphase: float = 0.       # by default handled in conversion step
    batch_size: int = 100
    nonrigid: bool = True
    maxregshiftNR: int = 6  # increased for high motion
    block_size: tuple[int, int] = (128, 128)
    smooth_sigma_time: float = 0.
    smooth_sigma: float = 1.15
    spatial_taper: float = 3.45
    th_badframes: float = 1.
    norm_frames: bool = True
    snr_thresh: float = 1.2
    two_step_registration: bool = True   # turned on for low SNR


@dataclass(kw_only=True, frozen=True, eq=False)
class McorrParamsExtra(StageParams):
    """Extra params for the motion correction step"""
    # whether to automatically adjust indices to take odd_row_ndead, odd_row_offset and crop into account
    # None = only for rigid motion correction (resolved by McorrParamStruct.mcorr_extra)
    indices_exclude_fringe: Optional[bool] = None

    # not using this anymore, instead never updating the indices field in the "real" params
    # but rather creating a copy with adjusted indices when running motion correction
    _indices_are_adjusted: bool = Field(default=False, deprecated=True, exclude=True, repr=False)

    use_suite2p: bool = False

    def __setstate__(self, state: dict[str, Any]):
        """Handle pickles from when indices_exclude_fringe was computed through a reference to the McorrParamStruct"""
        state = dict(state)
        state.pop('_mcorr_params', None)
        if '_indices_exclude_fringe' in state:
            state['indices_exclude_fringe'] = state.pop('_indices_exclude_fringe')
        self.__dict__.update(state)


@dataclass(kw_only=True, frozen=True, eq=False)
class TranspositionParams(StageParams):
    """Settings for transpose/concat planes"""
    highpass_cutoff: float = 0.
    highpass_order: int = 4
    highpass_padtype: params.LitStr[Literal['odd', 'even', 'constant']] = 'odd'
    highpass_padlen: Optional[int] = None
    add_to_mov: float = 0.
    blur_kernel_size: int = 1  # same as blur_size in SeedParams
    remove_bg_mean: bool = False  # remove min- and gaussian-filtered mean projection (background estimate)
    bg_filter_size: int = Field(default=20, gt=1)  # size of square min filter (gaussian sigma is half this)
    bg_mean_scale: float = 1.  # scalar to multiply by background mean before subtracting

    def get_differing_params(self, other: Self, metadata: dict[str, Any], ignore: Collection[str] = ()) -> Iterator[str]:
        if self.highpass_cutoff == 0 and other.highpass_cutoff == 0:
            ignore = {'highpass_order', 'highpass_padtype', 'highpass_padlen'}.union(ignore)
        
        if not self.remove_bg_mean and not other.remove_bg_mean:
            ignore = {'bg_filter_size', 'bg_mean_scale'}.union(ignore)

        yield from super().get_differing_params(other, metadata, ignore=ignore)


@dataclass(kw_only=True, frozen=True, eq=False)
class CellposeParams(StageParams):
    """Params for using cellpose for seed"""
    # params to constructor
    pretrained_model: str = 'cpsam'
    diam_mean: Optional[float] = None

    # params to eval method
    normalize: Union[bool, dict] = True
    invert: bool = False
    rescale: Optional[float] = None
    diameter: Union[float, list[float], None] = None
    flow_threshold: Optional[float] = 0.8  # modified from cellpose default
    cellprob_threshold: Optional[float] = -3.  # modified from cellpose default
    min_size: Optional[int] = 15
    max_size_fraction: Optional[float] = 0.4
    niter: Optional[int] = None
    augment: bool = False
    tile_overlap: Optional[float] = 0.1

    @property
    def _constr_params(self) -> tuple[str, ...]:
        return ('pretrained_model', 'diam_mean')

    def get_constructor_params(self) -> dict[str, Any]:
        return {n: getattr(self, n) for n in self.params() if n in self._constr_params}

    def get_eval_params(self) -> dict[str, Any]:
        return {n: getattr(self, n) for n in self.params() if n not in self._constr_params}


@dataclass(kw_only=True, frozen=True, eq=False)
class ProjForSeedParams(StageParams):
    """argumemts fpr get_projection_for_seed"""
    type: str = 'none' # e.g. "mean", "skew"; "none" means don't use a seed at all
    norm_medw: Optional[int] = None
    blur_size: int = 1  # 1 = blurring in projection disabled
    borders: Optional[list[BorderDict]] = None  # None = auto-fill from mcorr

@dataclass(kw_only=True, frozen=True, eq=False)
class CaimanMaskExtractArgs(StageParams):
    """arguments for my_extract_binary_masks_from_structural_channel"""
    gSig: Annotated[Union[int, Sequence[int], None], ReadNDArray] = 5  # neuron pixel size (None = same as CNMF gSig)
    blur_type: params.LitStr[Literal['box', 'gaussian']] = 'gaussian'
    blur_gSig_multiple: Optional[float] = None  # this is for the extract_binary_masks step, not projection
    min_area_size: int = 30
    min_hole_size: int = 15
    expand_method: params.LitStr[Literal['closing', 'dilation']] = 'closing'
    selem: params.NDArray = Field(default_factory=lambda: np.ones((3, 3)))

@dataclass(kw_only=True, frozen=True, eq=False)
class SeedParams(ProjForSeedParams, CaimanMaskExtractArgs, StageParams):
    """Params for producing spatial seed"""
    # if set, uses cellpose instead of my_extract_binary_masks_from_structural_channel
    use_cellpose: bool = False
    cellpose_params: CellposeParams = CellposeParams()

    def to_proj_for_seed_params(self) -> ProjForSeedParams:
        """Get just the params related to making a projection"""
        return ProjForSeedParams(**{name: getattr(self, name) for name in real_fields(ProjForSeedParams)})

    def to_caiman_mask_extract_args(self, default_gSig: Union[int, Sequence[int], None] = None) -> CaimanMaskExtractArgs:
        """Get just the params related to using my_extract_binary_masks_from_structural_channel"""
        field_vals = {f: getattr(self, f) for f in real_fields(CaimanMaskExtractArgs)}
        if self.gSig is None:
            field_vals['gSig'] = default_gSig
        return CaimanMaskExtractArgs(**field_vals)


    def get_projection_name(self) -> str:
        """
        Make a string to identify the type of projection
        (like get_spatial_seed_name but ignores parameters only used for identifying neurons)
        """
        proj_name = self.type
        if self.blur_size > 1:
            proj_name += f'_blur_{self.blur_size}'
        if self.norm_medw is not None:
            proj_name += f'_medw_{self.norm_medw}'
        return proj_name

    def get_spatial_seed_name(self) -> str:
        """Make a string to identify the type of seed (used as filename)"""
        proj_name = self.get_projection_name()

        Ain_name = f'Ain_caiman_from_{proj_name}'
        if self.use_cellpose:
            Ain_name += '_cellpose'  # don't encode other params in filename, we have params file
        else:
            if self.gSig is not None:  # just leave out of name if default
                gSig = self.gSig
                if isinstance(gSig, int) or not hasattr(gSig, '__len__'):
                    gSig = [gSig]
                else:
                    gSig = list(gSig)
                Ain_name += '_gSig_' + ','.join(str(gs) for gs in gSig)

            if self.blur_gSig_multiple is not None:
                Ain_name += f'_blurmult_{self.blur_gSig_multiple:.2f}'
        return Ain_name

    @staticmethod
    def read_seed_params_from_path(path_to_seed: Union[str, Path]) -> dict[str, Any]:
        """Read just the seed params that are saved in a seed path (for non-cellpose only)"""
        mtime = date.fromtimestamp(os.stat(path_to_seed).st_mtime)
        # date when default changed and I did not otherwise save this info
        after_blur_type_change = mtime >= date(2025, 5, 1)
        seed_params: dict[str, Any] = {
            'blur_type': 'gaussian' if after_blur_type_change else 'box',
            'gSig': None  # omitted from filename if None
        }

        # decode filename
        filename = os.path.splitext(os.path.split(path_to_seed)[1])[0]
        if not filename.startswith('Ain_caiman_from'):
            raise RuntimeError('Seed filename does not follow expected format')
        params_part = 'type' + filename.removeprefix('Ain_caiman_from')
        
        for parts in batched(params_part.split('_'), 2):
            match parts:
                case ('type', val):
                    seed_params['type'] = val
                case ('medw', val):
                    seed_params['norm_medw'] = int(val)
                case ('blur', val):
                    seed_params['blur_size'] = int(val)
                case ('gSig', val):
                    seed_params['gSig'] = tuple(int(sig) for sig in val.split(','))
                case ('blurmult', val):
                    seed_params['blur_gSig_multiple'] = float(val)
                case ('cellpose', *_):
                    raise NotImplementedError('Inferring seed params from filename not supported with cellpose')
                case _:
                    raise RuntimeError('Seed filename does not follow expected format')                
        return seed_params

    @classmethod
    def infer_from_seed_path(cls, path_to_seed: Union[str, Path]) -> Self:
        """Infer seed params from deprecated filename encoding, partially based on modification time"""
        seed_params = cls.read_seed_params_from_path(path_to_seed)
        return cls(**seed_params)

    @classmethod
    def default(cls, metadata: dict, use_cellpose=True):
        """Default seed parameters; use empty dict for non-seeded CNMF"""
        _, scale = get_dxy_and_scale(metadata)
        return cls(
            type='mean',
            norm_medw=25,
            gSig=np.unique(round_to_odd(np.array([5, 7, 9]) * scale)).tolist(),
            use_cellpose=use_cellpose,
            cellpose_params=CellposeParams(flow_threshold=None)
            )

    def get_differing_params(self, other: Self, metadata: dict[str, Any], ignore: Collection[str] = ()) -> Iterator[str]:
        if self.type == 'none' and other.type == 'none':
            yield from ()
            return

        if self.use_cellpose and other.use_cellpose:
            # ignore all params associated with my_extract_binary_masks_from_structural_channel
            ignore = {
                'gSig', 'blur_type', 'blur_gSig_multiple', 'min_area_size', 'min_hole_size', 'expand_method', 'selem'
            }.union(ignore)
        elif not self.use_cellpose and not other.use_cellpose:
            # ignore cellpose params
            ignore = {'cellpose_params'}.union(ignore)

        for diff_param in super().get_differing_params(other, metadata, ignore=ignore):
            if diff_param == 'gSig':
                # treat 1-element sequences the same as scalars
                val1 = self.gSig if self.gSig is None else np.atleast_1d(self.gSig)
                val2 = other.gSig if other.gSig is None else np.atleast_1d(other.gSig)
                if all_same(val1, val2):
                    continue

            yield diff_param


@dataclass(kw_only=True, frozen=True, eq=False)
class CNMFParamsExtra(StageParams):
    """
    Extra parameters for operations associated with CNMF (that require
    re-running CNMF entirely if changed)
    """
    seed_params: SeedParams = SeedParams()
    # include params that were moved so that unpickling still works (with __setstate__)
    crossplane_merge_thr: Optional[float] = Field(
        default=None, exclude=True, repr=False, deprecated='this field is now in cnmf_post')
    post_merge_within_planes: bool = Field(
        default=False, exclude=True, repr=False, deprecated='this field is now in cnmf_post')
    post_merge_dilation: int = Field(
        default=0, exclude=True, repr=False, deprecated='this field is now in cnmf_post')  # pixels of dilation for the post-merge step


@dataclass(kw_only=True, frozen=True, eq=False)
class CNMFPostprocessParams(StageParams):
    """
    Params that must match for the CNMF estimates to be used/loaded,
    but that can be changed through post-processing steps (finish_cnmf_processing)
    Note however, not all changes are possible; if not possible,
        a runtime error will be thrown and the CNMF stage will be invalidated.
    """
    crossplane_merge_thr: Optional[float] = None
    post_merge_within_planes: bool = False  #  whether to also merge within planes in the post-merge step
    post_merge_dilation: int = 0  # pixels of dilation for the post-merge step
    post_merge_sigma_s: float = 0.  # amount to smooth C, in seconds, when finding components to merge


@dataclass(kw_only=True, frozen=True, eq=False)
class DffParams(StageParams):
    """Parameters for dF/F computation (F_dff and F_dff_denoised)"""
    baseline_pctile: float = 8.  # only used if auto_pctile is False
    auto_pctile: bool = False
    baseline_window: Optional[int] = 500  # frames to compute baseline over

    def get_differing_params(self, other: Self, metadata: dict[str, Any], ignore: Collection[str] = ()) -> Iterator[str]:
        if self.auto_pctile and other.auto_pctile:
            ignore = {'baseline_pctile'}.union(ignore)
        return super().get_differing_params(other, metadata, ignore)


@dataclass(kw_only=True, frozen=True, eq=False)
class EvalParamsExtra(StageParams):
    """Extra parameters for CNMF evaluation (do not require redoing CNMF)"""
    snr_type: params.LitStr[Literal['normal', 'gamma']] = 'normal'


class AnalysisStage(IntEnum):
    """
    Stages of analysis; ordered: if one stage is invalidated, then
    all higher ones should also be invalidated.
    In practice, the current stage is determined by which fields of
    CNMFAnalysis are set (and they can be unset to invalidate past a given stage).
    """
    START = 0            # raw data file identification
    CONVERT = auto()     # file format conversion
    MCORR = auto()       # motion correction
    TRANSPOSE = auto()   # concat/transpose to C order/possibly filter
    CNMF = auto()        # CNMF or CNMFE
    CNMF_POST = auto()   # CNMF post-processing
    DFF = auto()         # compute dF/F
    EVAL = auto()        # component quality evaluation
    FINAL = auto()

    @property
    def name(self) -> str:
        return [
            'file discovery',
            'file conversion',
            'motion correction',
            'transposition/plane concatenation',
            'CNMF',
            'CNMF post-processing',
            'dF/F computation',
            'component evaluation',
            'final',
            ][self]


# recursive models for serializing/deserializing parameters for each stage

# validate_by_name is needed for fields with aliases because revalidating an instance validates its __dict__
class ParamStruct(BaseModel, revalidate_instances='always', ser_json_inf_nan='constants',
                  serialize_by_alias=True, validate_by_name=True):
    @classmethod
    def group_names(cls) -> dict[str, str]:
        """
        Names of the param groups (as used in change dicts, saved files and get_differing_params),
        mapped to the names of the fields that store them
        """
        return {field.alias or name: name for name, field in cls.model_fields.items()}

    @classmethod
    def read_from_file(cls, path: Union[str, Path]) -> Self:
        with open(path, mode='r') as file:
            data = file.read()
        return cls.model_validate_json(data)
    
    def serialize_params(self, stage: Optional[AnalysisStage] = None, pretty=True) -> bytes:
        """Convert a group of params to JSON, optionally specifying the subset of params to serialize using params_type."""
        if stage is None:
            json_str = self.model_dump_json(round_trip=True, indent=4 if pretty else None)
            return json_str.encode("utf-8")
        else:
            # use TypeAdapter to serialize only params relevant for the stage
            ta = TypeAdapter(stage_cumulative_params[stage])
            return ta.dump_json(self, round_trip=True, indent=4 if pretty else None)


    def write_params(self, path: Union[str, Path], stage: Optional[AnalysisStage] = None, pretty=True):
        data = self.serialize_params(stage=stage, pretty=pretty)
        with open(path, mode='wb') as file:
            file.write(data)

    
    def get_differing_params(
            self, other: Union['ParamStruct', params.CNMFParams], metadata: dict[str, Any], stage: Optional[AnalysisStage] = None,
            include_different_toplevel=False, ignore_prereq_stages=False,
            params_to_exclude: Optional[Container[str]] = None, extra_params_to_exclude: Container[str] = ()) -> Iterator[str]:
        """
        Return flattened names of params that differ between first and second
        include_different_toplevel: include top-level keys if one is present and the other is not.
            By default, only compares top-level keys that are present in both dicts.
        """
        if params_to_exclude is None:
            params_to_exclude = {
                'online.path_to_model',  # depends on caiman data dir
                'online.init_batch',
                'online.movie_name_online',
                'preprocess.n_pixels_per_process',
                'spatial.n_pixels_per_process',
                'patch.n_processes',
                'data.caiman_version',  # could be relevant at some point, but don't show for now
                'data.last_commit',
                'data.fnames',
            }

        # infer whether CNMF is seeded because in this case we don't care about patch.rf and patch.only_init
        seeded = True
        for struct in self, other:
            if not isinstance(struct, CNMFParamStruct) or struct.cnmf_extra.seed_params.type == 'none':
                seeded = False

        # read groups by name rather than by field (e.g. to get mcorr_extra with indices_exclude_fringe resolved)
        first_fields = type(self).group_names().keys()
        if isinstance(other, params.CNMFParams):
            second_fields = set(other.groups)
        else:
            second_fields = type(other).group_names().keys()

        if stage is not None:
            if ignore_prereq_stages:
                # subset to fields for this stage
                stage_fields = stage_only_params[stage].group_names().keys()
            else:
                # subset to fields used up to this stage
                stage_fields = stage_cumulative_params[stage].group_names().keys()
            first_fields &= stage_fields
            second_fields &= stage_fields

        for key in first_fields | second_fields:
            if key in params_to_exclude or key in extra_params_to_exclude:
                continue

            if (key not in first_fields or key not in second_fields):
                if include_different_toplevel:
                    yield key
                continue

            val1, val2 = getattr(self, key), getattr(other, key)
            if isinstance(val1, params.GroupParams):
                assert isinstance(val2, type(val1)),  'same key should contain same types'
                for param, _, _ in val1.get_differing_params(val2):
                    # skip ones that we don't care about
                    param_flat = key + '.' + param
                    if param_flat in params_to_exclude or param_flat in extra_params_to_exclude:
                        continue

                    # ignore rf and only_init if we are using seeded CNMF
                    if seeded and key == 'patch' and param in ['rf', 'only_init']:
                        continue

                    yield param_flat
            else:
                assert isinstance(val1, StageParams), 'params dict should only contain subdicts and StageParams objects'
                assert isinstance(val2, type(val1)),  'same key should contain same types'
                for param in val1.get_differing_params(val2, metadata=metadata):
                    yield key + '.' + param
        
    def do_params_match(
        self, other: Union['ParamStruct', params.CNMFParams], metadata: dict[str, Any],
        stage: Optional[AnalysisStage] = None, ignore_prereq_stages=False) -> bool:
        return not any(self.get_differing_params(
            other, metadata=metadata, stage=stage, ignore_prereq_stages=ignore_prereq_stages))

    
    def get_differing_params_from_file(
            self, path: Union[str, Path], metadata: dict[str, Any], stage: Optional[AnalysisStage] = None) -> Iterator[str]:
        if stage is None:
            other_params = type(self).read_from_file(path)
        else:
            other_params = stage_cumulative_params[stage].read_from_file(path)
        return self.get_differing_params(other_params, metadata=metadata, stage=stage)
    
    def does_params_file_match(self, path: Union[str, Path], metadata: dict[str, Any], stage: Optional[AnalysisStage] = None) -> bool:
        return not any(self.get_differing_params_from_file(path, metadata=metadata, stage=stage))


class ConvertParamStruct(ParamStruct):
    conversion: ConversionParams

UpToConvertParamStruct = ConvertParamStruct

class McorrParamStruct(ParamStruct):
    motion: params.MotionParams
    suite2p_register: Suite2pRegistrationParams = Field(default_factory=Suite2pRegistrationParams)
    # mcorr_extra as given (indices_exclude_fringe may be None); read it through the mcorr_extra property
    mcorr_extra_raw: McorrParamsExtra = Field(alias='mcorr_extra')

    @property
    def mcorr_extra(self) -> McorrParamsExtra:
        """mcorr_extra with indices_exclude_fringe resolved (if None, it is used only for rigid motion correction)"""
        extra = self.mcorr_extra_raw
        if extra.indices_exclude_fringe is None:
            extra = extra.replace(indices_exclude_fringe=not self.motion.pw_rigid)
        return extra

    @mcorr_extra.setter
    def mcorr_extra(self, value: McorrParamsExtra):
        self.mcorr_extra_raw = value

    def __setstate__(self, state: dict[str, Any]):
        """Handle pickles from before mcorr_extra was stored in mcorr_extra_raw"""
        fields = state.get('__dict__', state)
        if 'mcorr_extra' in fields:
            fields['mcorr_extra_raw'] = fields.pop('mcorr_extra')
            fields_set = state.get('__pydantic_fields_set__')
            if fields_set is not None and 'mcorr_extra' in fields_set:
                state['__pydantic_fields_set__'] = (set(fields_set) - {'mcorr_extra'}) | {'mcorr_extra_raw'}
        super().__setstate__(state)

class UpToMcorrParamStruct(UpToConvertParamStruct, McorrParamStruct):
    pass

class TransposeParamStruct(ParamStruct):
    transposition: TranspositionParams

class UpToTransposeParamStruct(UpToMcorrParamStruct, TransposeParamStruct):
    pass

class CNMFParamStruct(ParamStruct):
    data: params.DataParams
    patch: params.PatchParams
    preprocess: params.PreprocessParams
    init: params.InitParams
    spatial: params.SpatialParams
    temporal: params.TemporalParams
    merging: params.MergingParams
    online: params.OnlineParams
    ring_CNN: params.RingCNNParams
    cnmf_extra: CNMFParamsExtra

    @model_validator(mode='before')
    @classmethod
    def model_validator(cls, data: Any) -> Any:
        """Handle compatibility when validating"""
        if isinstance(data, dict):
            return cls._move_cnmf_extra_params(data)
        return data

    @staticmethod
    def _move_cnmf_extra_params(data: dict[str, Any]) -> dict[str, Any]:
        """
        Get a params change/initialization dict from the passed-in one that 
        deletes some keys from the cnmf_extra subgroup
        """
        moved_subparams = ('crossplane_merge_thr', 'post_merge_within_planes', 'post_merge_dilation')

        if ('cnmf_extra' in data and isinstance(extra := data['cnmf_extra'], Mapping)
            and any(k in moved_subparams for k in extra)):

            extra = dict(extra)
            for subp in moved_subparams:
                if subp in extra:
                    del extra[subp]

            data = dict(data)
            data['cnmf_extra'] = extra

        return data


class UpToCNMFParamStruct(UpToTransposeParamStruct, CNMFParamStruct):
    pass

class CNMFPostParamStruct(ParamStruct):
    cnmf_post: CNMFPostprocessParams

class UpToCNMFPostParamStruct(UpToCNMFParamStruct, CNMFPostParamStruct):

    @staticmethod
    def _move_cnmf_extra_params(data: dict[str, Any]) -> dict[str, Any]:
        """
        Get a params change/initialization dict from the passed-in one that 
        moves some keys from the cnmf_extra to cnmf_post subgroup
        """
        moved_subparams = ('crossplane_merge_thr', 'post_merge_within_planes', 'post_merge_dilation')
        post_missing = 'cnmf_post' not in data  # create object at end (for setstate, where all fields should be objects)
        post: Union[Mapping[str, Any], CNMFPostprocessParams] = data.get('cnmf_post', {})
        extra: Union[Mapping[str, Any], CNMFParamsExtra] = data.get('cnmf_extra', {})

        if extra:
            if isinstance(extra, CNMFParamsExtra):
                if isinstance(post, CNMFPostprocessParams):
                    return data # when we have 2 objects, no reason to think the fields on "extra" are more valid
                
                if any(subp not in post for subp in moved_subparams):
                    post = dict(post)

                    for subp in moved_subparams:
                        if subp not in post:
                            # use value from deprecated "extra" field
                            with warnings.catch_warnings():
                                warnings.simplefilter('ignore', DeprecationWarning)
                                post[subp] = getattr(extra, subp)
            else:
                # any field we have passed as a dict for "extra" we assume should override
                extra = dict(extra)
                post_updates = {k: extra.pop(k) for k in moved_subparams if k in extra}

                if isinstance(post, CNMFPostprocessParams):
                    post = post.replace(**post_updates)
                else:  # both dicts - check for conflicts
                    post = dict(post)
                    for subp, val in post_updates.items():
                        if subp in post:
                            raise ValueError(f'Conflicting subkeys: {subp} present in both cnmf_extra and cnmf_post')
                        else:
                            post[subp] = val

            if post_missing and isinstance(post, dict):
                post = CNMFPostprocessParams(**post)
            
            data = dict(data)
            data['cnmf_post'] = post
            if 'cnmf_extra' in data and isinstance(extra, dict):  # replace with version with keys potentially removed
                data['cnmf_extra'] = extra

        return data


    def __setstate__(self, state: dict[str, Any]):
        """Handle compatibility when unpickling"""
        if '__dict__' in state:
            state['__dict__'] = self._move_cnmf_extra_params(state['__dict__'])
        else:
            state = self._move_cnmf_extra_params(state)

        super().__setstate__(state)
 

class DffParamStruct(ParamStruct):
    dff: DffParams = Field(default_factory=DffParams)

class UpToDffParamStruct(UpToCNMFPostParamStruct, DffParamStruct):
    pass

class EvalParamStruct(ParamStruct):
    quality: params.QualityParams
    eval_extra: EvalParamsExtra

class UpToEvalParamStruct(UpToDffParamStruct, EvalParamStruct):
    pass


class SessionAnalysisParams(UpToEvalParamStruct):
    """
    Object that contains CNMFParams as well as other parameters used in the SessionAnalysis pipeline.
    These params should not be modified directly; SessionAnalysis fields must be
    invalidated depending on what is changed. Instead, use the SessionAnalysis.update_params method.
    """
    _cnmf: params.CNMFParams = PrivateAttr()

    def model_post_init(self, context: Any) -> None:
        """Make CNMFParams object to manage changes to these params"""
        super().model_post_init(context)
        
        self._cnmf = params.CNMFParams(
            data=self.data,
            patch=self.patch,
            preprocess=self.preprocess,
            init=self.init,
            spatial=self.spatial,
            temporal=self.temporal,
            merging=self.merging,
            online=self.online,
            motion=self.motion,
            ring_CNN=self.ring_CNN,
            quality=self.quality
        )

    @classmethod
    def from_cnmf_params(cls,
        cnmf: params.CNMFParams,
        conversion: ConversionParams | None = None,
        suite2p_register: Suite2pRegistrationParams | None = None,
        mcorr_extra: McorrParamsExtra | None = None,
        transposition: TranspositionParams | None = None,
        cnmf_extra: CNMFParamsExtra | None = None,
        cnmf_post: CNMFPostprocessParams | None = None,
        dff: DffParams | None = None,
        eval_extra: EvalParamsExtra | None = None
        ):

        obj = cls(
            conversion=conversion or ConversionParams(),
            motion=cnmf.motion,
            suite2p_register=suite2p_register or Suite2pRegistrationParams(),
            mcorr_extra=mcorr_extra or McorrParamsExtra(),
            transposition=transposition or TranspositionParams(),
            data=cnmf.data,
            patch=cnmf.patch,
            preprocess=cnmf.preprocess,
            init=cnmf.init,
            spatial=cnmf.spatial,
            temporal=cnmf.temporal,
            merging=cnmf.merging,
            online=cnmf.online,
            ring_CNN=cnmf.ring_CNN,
            cnmf_extra=cnmf_extra or CNMFParamsExtra(),
            cnmf_post=cnmf_post or CNMFPostprocessParams(),
            dff=dff or DffParams(),
            quality=cnmf.quality,
            eval_extra=eval_extra or EvalParamsExtra()
        )

        obj._cnmf = cnmf
        return obj

    @classmethod
    def defaults(
        cls, metadata: dict, ndim: int, tif_file: Optional[str] = None, downsample_factor: Optional[int] = None,
        snr_type: Optional[Literal['normal', 'gamma']] = None) -> 'SessionAnalysisParams':
        """
        Constructor that makes CNMFParams based on other params (ensuring it is consistent)
        When called with just required arguments, this makes an object with the current defaults,
        as opposed to the normal constructor which always uses the values for new params that reproduce
        behavior from before those params were introduced.
        """
        if snr_type is None:
            snr_type = 'gamma'

        return cls.from_cnmf_params(
            conversion=ConversionParams(downsample_factor=downsample_factor, dtype='int16'),  # int16 needed for suite2p_register
            mcorr_extra=McorrParamsExtra(use_suite2p=True),
            transposition=TranspositionParams(highpass_cutoff=0.01, highpass_padtype='even', highpass_padlen=2000),
            cnmf=make_cnmf_params(
                metadata, ndim=ndim, tif_file=tif_file, snr_type=snr_type, downsample_factor=downsample_factor),
            cnmf_extra=CNMFParamsExtra(seed_params=SeedParams.default(metadata)),
            cnmf_post=CNMFPostprocessParams(
                crossplane_merge_thr=0.6, post_merge_within_planes=True, post_merge_dilation=1, post_merge_sigma_s=1.),
            eval_extra=EvalParamsExtra(snr_type=snr_type)
        )


    def get_first_nonmatching_stage(self, other: 'SessionAnalysisParams', metadata: dict[str, Any]) -> AnalysisStage:
        """Just identify the first invalid/nonmatching stage compared to another params object"""
        for stage_num in range(int(AnalysisStage.START) + 1, int(AnalysisStage.FINAL)):
            curr_stage = AnalysisStage(stage_num)

            if not self.do_params_match(other, metadata=metadata, stage=curr_stage, ignore_prereq_stages=True):
                return curr_stage

        return AnalysisStage.FINAL


    def change_params_and_get_stage_to_invalidate(
            self, changes: Mapping[str, dict[str, Any]], metadata: dict[str, Any]) -> tuple[Self, Optional[AnalysisStage]]:
        """
        Make a copy with new parameters, and also return which analysis stage should be invalidated
        to ensure we are using these new parameters in future operations (if any).
        """
        # strategy: iterate through stages from first to last
        # at each stage, make updates pertaining to this stage to the copy, 
        # and test whether that stage needs to be invalidated.
        # Once a stage to be invalidated has been found, the rest of the tests can be skipped.
        stage = AnalysisStage.START
        new_params = deepcopy(self)
        invalid_stage: Optional[AnalysisStage] = None
        changes = {key: deepcopy(val) for key, val in changes.items()}  # deepcopy and convert to dict

        # automatic additional changes - if this gets too complex should move to another function or rethink
        # if turning on suite2p registration, ensure we also use int16
        if 'mcorr_extra' in changes and changes['mcorr_extra'].get('use_suite2p', False):
            if 'conversion' not in changes:
                changes['conversion'] = {}
            if 'dtype' in changes['conversion'] and (dt := np.dtype(changes['conversion']['dtype'])) != np.int16:
                raise ValueError(f'Incompatible params: use_suite2p=True and dtype={dt}. Suite2p registration requires conversion to int16.')
            else:
                changes['conversion']['dtype'] = 'int16'
                logging.info('Added {"conversion": {"dtype": "int16"}} to params for Suite2p registration compatibility')

        while stage < AnalysisStage.FINAL:
            stage = AnalysisStage(stage + 1)

            stage_cnmf_updates: dict[str, dict[str, Any]] = {}

            for key, field_name in stage_only_params[stage].group_names().items():
                if key not in changes:
                    continue
                change_subparams = changes.pop(key)
                if not isinstance(change_subparams, dict):
                    raise TypeError('Changes should always be dicts to avoid replacing non-specified params')

                # use the stored field, e.g. mcorr_extra_raw rather than mcorr_extra, so automatic values stay automatic
                curr_subparams: Union[params.GroupParams, StageParams] = getattr(new_params, field_name)
                if isinstance(curr_subparams, params.GroupParams):
                    # update _cnmf field with this at end
                    stage_cnmf_updates[key] = change_subparams
                else:
                    # set new_params attribute to an updated copy
                    new_subparams = curr_subparams.replace(**change_subparams)
                    setattr(new_params, field_name, new_subparams)

            if stage_cnmf_updates:
                new_params._cnmf.change_params(stage_cnmf_updates)
                # update new_params.<cnmf_group> to refer to new_params._cnmf.<cnmf_group>
                for group in stage_cnmf_updates:
                    setattr(new_params, group, getattr(new_params._cnmf, group))

            if invalid_stage is None and not self.do_params_match(new_params, metadata=metadata, stage=stage, ignore_prereq_stages=True):
                invalid_stage = stage

        if changes:
            raise RuntimeError('These groups in change dict did not match: ' + ', '.join(changes.keys()))

        # check cross-group validity - if too complex, should move to its own function
        # suite2p is incompatibly with any conversion type except int16
        if new_params.mcorr_extra.use_suite2p and np.dtype(new_params.conversion.dtype) != np.int16:
            raise ValueError('Suite2p registration is incompatible with non-int16 conversion dtype')

        return new_params, invalid_stage

    
    def change_from_cnmf_h5_and_get_stage_to_invalidate(
        self, path_hdf5: Union[Path, str], metadata: dict[str, Any]) -> tuple[Self, Optional[AnalysisStage]]:
        """
        Make a copy that is updated to match those saved along with a CNMF run in the HDF5 results file
        (used if full params were not saved in an accompanying JSON flie)
        """
        cnmf_params = load_params_from_cnmf_h5(path_hdf5)
        # convert to dict of dicts so it will be accepted by change_params_and_get_stage_to_invalidate
        dict_of_dicts = cnmf_params.to_dict_roundtrip()
        return self.change_params_and_get_stage_to_invalidate(dict_of_dicts, metadata=metadata)

    
    def read_cnmf_params(self) -> params.CNMFParams:
        """Copy and return CNMFParams object"""
        # fix some fields that aren't relevant/depend on current environment
        default_params = params.CNMFParams()
        updates = {
            'patch': {
                'n_processes': default_params.patch['n_processes']  # set in mesmerize
            },
            'online': {
                'movie_name_online': default_params.online['movie_name_online'],
                'path_to_model': default_params.online['path_to_model'],
                'init_batch': default_params.online['init_batch']
            }
        }

        # fix rf and only_init depending on whether we are doing seeded CNMF
        if self.cnmf_extra.seed_params.type != 'none':
            updates['patch']['rf'] = None
            updates['patch']['only_init'] = False

        run_params = deepcopy(self._cnmf)
        run_params.change_params(updates)
        return run_params


    def copy_with_mesmerize_run_differences(self) -> Self:
        """
        Return a copy with changes to reflect the parameters used during a mesmerize-core run,
        before finish_cnmf_processing is called.
        """
        new_params = deepcopy(self)
        new_params.cnmf_post = self.cnmf_post.replace(crossplane_merge_thr=None)
        new_params.eval_extra = self.eval_extra.replace(snr_type='normal')
        return new_params
    

# convenience mappings to find params container for a given analysis stage
# (however, it is not useful for type checking/generics)
stage_only_params: dict[AnalysisStage, type[ParamStruct]] = {
    AnalysisStage.START: ParamStruct,
    AnalysisStage.CONVERT: ConvertParamStruct,
    AnalysisStage.MCORR: McorrParamStruct,
    AnalysisStage.TRANSPOSE: TransposeParamStruct,
    AnalysisStage.CNMF: CNMFParamStruct,
    AnalysisStage.CNMF_POST: CNMFPostParamStruct,
    AnalysisStage.DFF: DffParamStruct,
    AnalysisStage.EVAL: EvalParamStruct,
    AnalysisStage.FINAL: ParamStruct
}


stage_cumulative_params: dict[AnalysisStage, type[ParamStruct]] = {
    AnalysisStage.START: ParamStruct,
    AnalysisStage.CONVERT: UpToConvertParamStruct,
    AnalysisStage.MCORR: UpToMcorrParamStruct,
    AnalysisStage.TRANSPOSE: UpToTransposeParamStruct,
    AnalysisStage.CNMF: UpToCNMFParamStruct,
    AnalysisStage.CNMF_POST: UpToCNMFPostParamStruct,
    AnalysisStage.DFF: UpToDffParamStruct,
    AnalysisStage.EVAL: UpToEvalParamStruct,
    AnalysisStage.FINAL: SessionAnalysisParams
}


quality_params = {
    'normal': {
        'SNR_lowest': 2,
        'cnn_lowest': 0.1,
        'gSig_range': [[7, 7], [8, 8], [9, 9]],
        'min_SNR': 2.6,
        'min_cnn_thr': 0.99,
        'rval_lowest': 0,
        'rval_thr': 0.8,
        'use_cnn': False,
        'use_ecc': False,
        'max_ecc': 3
    },
    'gamma': {
        'SNR_lowest': 0.5,
        'min_SNR': 1.0,
        'rval_lowest': 0.1,
        'rval_thr': 0.6,
        'cnn_lowest': 0.1,
        'min_cnn_thr': 0.99,
        'gSig_range': [[7, 7], [8, 8], [9, 9]],
        'use_cnn': False,
        'use_ecc': False,
        'max_ecc': 3
    }
}


def make_cnmf_params(metadata: dict, ndim: int, tif_file: Optional[str] = None,
                     snr_type: Literal['normal', 'gamma'] = 'gamma', downsample_factor: Optional[int] = None) -> params.CNMFParams:
    dxy, scale = get_dxy_and_scale(metadata)    
    
    if downsample_factor is None:
        downsample_factor = 1

    params_dict: dict[str, dict] = {
        # general dataset-dependent parameters
        'data': {
            'fnames': [tif_file] if tif_file is not None else None,
            'fr': metadata['frame_rate'] / downsample_factor,  # imaging rate in frames per second
            # 'decay_time': 0.4,            # length of a typical transient in seconds
            'decay_time': 0.2,                         # for jGCaMP8f
            'dxy': dxy
        },
        
        # motion correction parameters
        'motion': {
            # start a new patch for pw-rigid motion correction every x pixels
            'strides': (48, 48, metadata['num_planes'])[:ndim],
            'overlaps': (24, 24, 0)[:ndim],     # overlap between patches (width of patch = strides+overlaps)
            'max_shifts': (round(15 * scale), round(15 * scale), 0)[:ndim],   # maximum allowed rigid shifts (in pixels)
            'max_deviation_rigid': round(10 * scale),  # maximum shifts deviation allowed for patch with respect to rigid shifts
            'pw_rigid': True,                   # flag for performing non-rigid motion correction
            'is3D': ndim == 3,
            'indices': (slice(None),) * ndim,
            'border_nan': 'copy',
            'shifts_interpolate': True,
            'nonneg_movie': False  # should already be nonnegative coming from scanbox - avoid offsetting output
        },
        
        'init': {
            'nb': 1,                      # number of global background components (set to 1 or 2) 11/6/24: seems that 1 works fine and is faster
            'K': 10,                      # number of components per patch
            'gSig': round_to_odd(np.array([9, 9]) * scale),     # expected half-width of neurons in pixels (Gaussian kernel standard deviation)
            'method_init': 'greedy_roi',  # initialization method (if analyzing dendritic data see demo_dendritic.ipynb)
            'ssub': 1,                    # spatial subsampling during initialization 
            'tsub': 10,                    # temporal subsampling during intialization
        },

        'spatial': {
            'nrgthr': 0.9
        },
        
        'temporal': {
            'p': 1,                 # order of the autoregressive system (set p=2 if there is visible rise time in data)
            'bas_nonneg': True      # enforce nonnegativity constraint on calcium traces (technically on baseline)
        },
        
        'merging': {
            'merge_thr': 0.8             # merging threshold, max correlation allowed
        },
        
        'patch': {
            # 'rf': 22,      # half-size of the patches in pixels (patch width is rf*2 + 1)
            # 'stride': 15   # amount of overlap between the patches in pixels (overlap is stride+1) 
            'rf': 60,
            'stride': 40
        },

        # parameters for component evaluation
        'quality': quality_params[snr_type]
    }

    params_dict['init']['gSiz'] = 2*params_dict['init']['gSig'] + 1           # Gaussian kernel width and height
    return params.CNMFParams(params_dict=params_dict) # CNMFParams is the parameters class


def get_dxy_and_scale(metadata: dict):
    """
    Get um per pixel in X and Y and zoom/scale relative to 
    the reference magnification of 1.2x.
    """
    reference_um_per_pixel = (1.0825, 1.1394)  # for 1.2x magnification
    if 'um_per_pixel_x' in metadata:
        dxy = (metadata['um_per_pixel_x'], metadata['um_per_pixel_y'])
    else:
        dxy = reference_um_per_pixel  # from before I set it to be saved in the mat file

    scalex = reference_um_per_pixel[0] / dxy[0]  # ratio of pixel size
    scaley = reference_um_per_pixel[1] / dxy[1]
    scale = (scalex + scaley) / 2

    return dxy, scale


def round_to_odd(x: Union[float, np.ndarray]):
    if isinstance(x, np.ndarray):
        return np.vectorize(round_to_odd)(x)
    
    # use floor(x/2) rather than round((x-1)/2) to avoid alternating rounding even numbers up vs. down
    return math.floor(x / 2) * 2 + 1


# more utilities for loading

def load_params_from_cnmf_h5(path_hdf5: Union[Path, str]) -> params.CNMFParams:
    """Load just params from CNMF HDF5 file"""
    path_bytes = os.fsencode(path_hdf5)
    if not h5py.h5f.is_hdf5(path_bytes):
        raise ValueError(f'Cannot load params from {path_hdf5} - not a valid HDF5 file')

    with h5py.File(path_hdf5, 'r') as h5file:
        params_grp = recursively_load_dict_contents_from_group(h5file, '/params/')
    loaded_params = params.CNMFParams(**params_grp)
    # blank out fnames to avoid data validation issue
    loaded_params.change_params({'data': {'fnames': None}})
    return loaded_params


def load_params_from_batch_item(item: pd.Series) -> Union[SessionAnalysisParams, params.CNMFParams]:
    """
    Load params used for this batch item, either from the full params JSON file (if saved),
    the params saved with the CNMF run, or if the run was unsuccessful, the params column of the batch table.
    """
    item = cast(types.MescoreSeries, item)
    # get output path without relying on the run having completed
    batch_path = item.paths.get_batch_path()
    output_dir = batch_path.parent / item.uuid
    cnmf_path = output_dir / f'{item.uuid}.hdf5'
    params_path = paths.params_file_for_result(cnmf_path)

    try:
        return SessionAnalysisParams.read_from_file(params_path)
    except FileNotFoundError:
        logging.debug('Params JSON file not found - falling back to CNMF HDF5 file')

    # next try loading params from HDF5 file
    try:
        return load_params_from_cnmf_h5(cnmf_path)
    except FileNotFoundError:
        logging.debug('CNMF HDF5 file not found - falling back to params saved in batch item')
    
    return params.CNMFParams(params_dict=item.params['main'])
