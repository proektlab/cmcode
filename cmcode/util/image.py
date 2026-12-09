# Plotting/image helpers
from collections.abc import Mapping, Sequence, Callable
from dataclasses import dataclass
from functools import partialmethod, partial, reduce
import math
from typing import Union, Optional, Any, Literal, overload
from typing import Self

import cv2
from matplotlib.axes import Axes
import numpy as np
from numpy.typing import ArrayLike
import optype.numpy as onp
import pandas as pd
from scipy import ndimage, interpolate
from scipy.ndimage import median_filter

from mesmerize_core.utils import Border

from cmcode.util.scaled import ScaledDataFrame, ScaledSeries, ScaledPixels
from cmcode.util.types import Real


COLORS = {
    'red':    (1., 0., 0.),
    'green':  (0., 1., 0.),
    'blue':   (0., 0., 1.),
    'yellow': (1., 1., 0.),
    'cyan':   (0., 1., 1.),
    'magenta':(1., 0., 1.)
}
# add single-letter aliases
single_letter_colors = {}
for (name, val) in COLORS.items():
    if name[0] not in single_letter_colors:
        single_letter_colors[name[0]] = val
COLORS.update(single_letter_colors)


@dataclass(init=False, frozen=True)
class BorderSpec:
    """For specifying the border of a 2D image unambiguously"""
    left_subpix: float
    right_subpix: float
    top_subpix: float
    bottom_subpix: float

    def __init__(
            self, left: Optional[Real] = None, right: Optional[Real] = None,
            top: Optional[Real] = None, bottom: Optional[Real] = None,
            *, left_subpix=0., right_subpix=0., top_subpix=0., bottom_subpix=0.):
        """
        Normal usage: provide borders as positional arguments, or nonzero borders as "left", "right", etc.
        keyword arguments. The *_subpix arguments are also provided so that "replace" works; these are
        used first as defaults, then the non-suffixed arguments are applied on top.
        """
        left = left if left is not None else left_subpix
        right = right if right is not None else right_subpix
        top = top if top is not None else top_subpix
        bottom = bottom if bottom is not None else bottom_subpix

        object.__setattr__(self, 'left_subpix', float(left))
        object.__setattr__(self, 'right_subpix', float(right))
        object.__setattr__(self, 'top_subpix', float(top))
        object.__setattr__(self, 'bottom_subpix', float(bottom))

    # if just accessing left/right/top/bottom, round up to nearest int
    @property
    def left(self) -> int:
        return math.ceil(self.left_subpix)
    
    @property
    def right(self) -> int:
        return math.ceil(self.right_subpix)
    
    @property
    def top(self) -> int:
        return math.ceil(self.top_subpix)
    
    @property
    def bottom(self) -> int:
        return math.ceil(self.bottom_subpix)
    
    # make compatible with old version when pickling/unpickling
    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        for side in ['left', 'right', 'top', 'bottom']:
            state[side] = getattr(self, side)
        return state

    def __setstate__(self, state: dict[str, Any]):
        for side in ['left', 'right', 'top', 'bottom']:
            if side in state:
                if side + '_subpix' not in state:
                    state[side + '_subpix'] = float(state[side])
                del state[side]
        self.__dict__.update(state)

    
    def ceil(self) -> Border:
        """Convert to dict with each side converted to next highest int"""
        return Border(left=self.left, right=self.right, top=self.top, bottom=self.bottom)

    def ceil_scalar(self) -> int:
        """Get scalar maximum border"""
        return max(self.left, self.right, self.top, self.bottom)

    def round(self) -> Self:
        """Round (rather than ceil each border)"""
        return type(self)(
            left=round(self.left_subpix), right=round(self.right_subpix),
            top=round(self.top_subpix), bottom=round(self.bottom_subpix))

    def _arithmetic_op(self, op: str, other: Union[Real, 'BorderSpec']) -> Self:
        """Apply arithmetic operation to all sides"""
        sides = ['left', 'right', 'top', 'bottom']
        op_method = getattr(float, op)
        if isinstance(other, Real):
            res = type(self)(**{side: op_method(getattr(self, side + '_subpix'), float(other)) for side in sides})
        elif isinstance(other, BorderSpec):
            res = type(self)(**{side: op_method(
                getattr(self, side + '_subpix'), getattr(other, side + '_subpix')
                ) for side in sides})
        else:
            return NotImplemented
        return type(self).max(res, 0)

    def increased(self, other: Union[Real, 'BorderSpec'], shape: Optional[tuple[int, int]] = None) -> Self:
        """Increase borders, limiting result to maximal borders if shape is given"""
        res = self._arithmetic_op('__add__', other)
        if shape is not None:
            res = type(self).min(res, type(self).maximal(shape=shape))
        return res
    
    def decreased(self, other: Union[Real, 'BorderSpec']) -> Self:
        """Decrease borders"""
        return self._arithmetic_op('__sub__', other)

    __mul__ = partialmethod(_arithmetic_op, '__mul__')
    __truediv__ = partialmethod(_arithmetic_op, '__truediv__')

    def shifted(self, x_shift: Real, y_shift: Real) -> Self:
        """Rigidly shift borders, clipping to 0"""
        res = type(self)(
            left=self.left_subpix + x_shift,
            right=self.right_subpix - x_shift,
            top=self.top_subpix + y_shift,
            bottom=self.bottom_subpix - y_shift
        )
        return type(self).max(res, 0)

    def _comparison_op(self, op: str, other: Union[Real, 'BorderSpec']) -> bool:
        """Delegate comparisons to int comparisons of all sides"""
        sides = ['left_subpix', 'right_subpix', 'top_subpix', 'bottom_subpix']
        op_method = getattr(float, op)
        if isinstance(other, Real):
            return all(op_method(getattr(self, side), other) for side in sides)
        elif isinstance(other, BorderSpec):
            return all(op_method(getattr(self, side), getattr(other, side)) for side in sides)
        else:
            return NotImplemented

    __eq__ = partialmethod(_comparison_op, '__eq__')
    __lt__ = partialmethod(_comparison_op, '__lt__')
    __le__ = partialmethod(_comparison_op, '__le__')
    __gt__ = partialmethod(_comparison_op, '__gt__')
    __ge__ = partialmethod(_comparison_op, '__ge__')

    @classmethod
    def equal(cls, border: Real) -> Self:
        return cls(left=border, right=border, top=border, bottom=border)
    
    @classmethod
    def maximal(cls, shape: tuple[int, int]) -> Self:
        return cls(left=shape[1], right=shape[1], top=shape[0], bottom=shape[0])
    
    @classmethod
    def combine(cls, fn: Callable[[float, float], float],
                border1: Union[Real, Self, None], border2: Union[Real, Self, None]) -> Self:
        """Combine 2 borders into a BorderSpec by applying the given function to each pair of matching dimensions.""" 
        if isinstance(border1, Real):
            border1 = cls.equal(border1)
        if isinstance(border2, Real):
            border2 = cls.equal(border2)

        if border1 is None:
            if border2 is None:
                raise TypeError('Both borders cannot be None')
            return border2
        if border2 is None:
            return border1
        
        return cls(
            left=fn(border1.left_subpix, border2.left_subpix),
            right=fn(border1.right_subpix, border2.right_subpix),
            top=fn(border1.top_subpix, border2.top_subpix),
            bottom=fn(border1.bottom_subpix, border2.bottom_subpix)
        )

    @classmethod
    def max(cls, first: Union[Real, Self], *others: Union[Real, Self]) -> Self:
        """Make a BorderSpec for the maximum border along each side"""
        if isinstance(first, Real):
            first = cls.equal(first)
        return reduce(partial(cls.combine, max), others, first)

    @classmethod
    def min(cls, first: Union[Real, Self], *others: Union[Real, Self]) -> Self:
        """Make a BorderSpec for the minimum border along each side"""
        if isinstance(first, Real):
            first = cls.equal(first)
        return reduce(partial(cls.combine, min), others, first)
    

    # center-related methods
    def center_point(self, shape: tuple[int, int]) -> tuple[float, float]:
        """(Y, X) point in the center of borders, for a given shape (where 0 = center of first pixel)"""
        y_center = (self.top_subpix + shape[0] - self.bottom_subpix) / 2 - 0.5
        x_center = (self.left_subpix + shape[1] - self.right_subpix) / 2 - 0.5
        return y_center, x_center

    @classmethod
    def around_point(
        cls, shape: tuple[int, int], center_point: tuple[float, float],
        center_shape: tuple[int, int], edge_behavior: Literal['shift', 'clip'] = 'shift'
        ) -> tuple[Self, Self]:
        """
        Make border for given center shape around a point, for an image of size shape
        Returns (source_border, dest_border), so a destination image of size center_shape
            can should be indexed by dest_border and assigned the source image indexed by source_border.
        
        edge_behavior:
        - "shift": Shifts the border to keep it within bounds, maintaining the same shape if possible
        - "clip": Clips off the out-of-bound area, maintinaing the same center and adjusting source_border

        Each border is rounded so that it falls on a pixel boundary.
        """
        def get_dim_borders(dim: Literal[0, 1]) -> tuple[tuple[Real, Real], tuple[Real, Real]]:
            """
            returns ((source_start, source_end), (dest_start, dest_end)) for the given dimension
            (where start and end refer to the amount to clip from each side, not indices)
            """
            if center_shape[dim] >= shape[dim] and edge_behavior == 'shift':
                # use 0 border for source and center in dest
                source_start = source_end = 0
                to_clip_in_dest = center_shape[dim] - shape[dim]
                dest_start = to_clip_in_dest // 2
                dest_end = to_clip_in_dest - dest_start
            else:
                dest_start = dest_end = 0
                source_start = math.floor(center_point[dim] - center_shape[dim] / 2 + 1)
                source_end = shape[dim] - center_shape[dim] - source_start

                # shift or clip to fit if necessary
                match edge_behavior:
                    case 'shift':
                        if source_start < 0:
                            source_end += source_start
                            source_start = 0
                        elif source_end < 0:
                            source_start += source_end
                            source_end = 0
                    case 'clip':
                        if source_start < 0:
                            dest_start = -source_start
                            source_start = 0
                        if source_end < 0:
                            dest_end = -source_end
                            source_end = 0
                    case _:
                        raise ValueError('edge_behavior must be "shift" or "clip"')
                
            return (source_start, source_end), (dest_start, dest_end)
        
        (source_top, source_bottom), (dest_top, dest_bottom) = get_dim_borders(0)
        (source_left, source_right), (dest_left, dest_right) = get_dim_borders(1)
        source_border = cls(left=source_left, right=source_right, top=source_top, bottom=source_bottom)
        dest_border = cls(left=dest_left, right=dest_right, top=dest_top, bottom=dest_bottom)
        return source_border, dest_border


    def is_center_nonempty(self, shape: tuple[int, int]) -> bool:
        """Whether there are any pixels left in the center, given shape"""
        center_shape = self.center_shape(shape)
        return center_shape[0] > 0 and center_shape[1] > 0

    
    def centered_square(
        self, shape: tuple[int, int], size: int, edge_behavior: Literal['shift', 'clip'] = 'shift') -> tuple[Self, Self]:
        """
        Get a square centered on the center of this border, if possible, or shifted to stay within bounds
        Returns (source_border, dest_border) (2nd output is a border for a destination image of size (size, size))
        """
        center = self.center_point(shape)
        return type(self).around_point(shape, center_point=center, center_shape=(size, size), edge_behavior=edge_behavior)


    def enclosing_square(
        self, shape: tuple[int, int], min_size=0, padding=0, edge_behavior: Literal['shift', 'clip'] = 'shift') -> tuple[Self, Self, int]:
        """
        Transform into another BorderSpec that removes fewer or equal rows and columns than this one (- padding on each side)
        and has a square center, if possible. Does nothing if the center is empty and min_size is 0.
        Returns (source_border, dest_border, dest_size) (2nd output is a border for a destination image of size (dest_size, dest_size))
        """
        if not self.is_center_nonempty(shape) and min_size == 0:
            return self, type(self)(), 0
        
        height, width = self.center_shape(shape)
        size = max(height + 2 * padding, width + 2 * padding, min_size)

        if height == width == size:
            return self, type(self)(), size

        source_border, dest_border = self.centered_square(shape, size, edge_behavior=edge_behavior)
        return source_border, dest_border, size


    def slices(self, shape: Sequence[int]) -> tuple[slice, slice]:
        """Make indexing slices for these borders given an image shape"""
        shape2d = shape[:2]
        return (
            slice(max(self.top, 0), max(shape2d[0]-max(self.bottom, 0), 0)),
            slice(max(self.left, 0), max(shape2d[1]-max(self.right, 0), 0))
        )

    def pad_widths(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Make pad_width to input to np.pad"""
        return ((self.top, self.bottom), (self.left, self.right))
    
    def center_shape(self, shape: tuple[int, int]) -> tuple[int, int]:
        """Make shape of center with borders removed"""
        return (max(shape[0] - self.top - self.bottom, 0),
                max(shape[1] - self.left - self.right, 0))

    def center_shape_subpix(self, shape: tuple[int, int]) -> tuple[float, float]:
        """Make shape of center with borders removed, using subpixels"""
        return (max(shape[0] - self.top_subpix - self.bottom_subpix, 0),
                max(shape[1] - self.left_subpix - self.right_subpix, 0))

    def flatmask(self, shape: tuple[int, ...], order: onp.OrderKACF = 'F') -> onp.Array1D[np.bool_]:
        """Make a boolean vector for masking a flattened array within these borders."""
        mask = np.zeros(shape, dtype=np.bool_)
        mask[self.slices(shape)] = True
        return mask.ravel(order=order)

    def excludes_points(
        self, shape: tuple[int, int], points: onp.ArrayND[np.floating], dim_axis=-1) -> onp.ArrayND[np.bool_]:
        """
        Returns a mask for whether each given (Y/X) point is outside the border (points must have shape 2 along dim_axis)
        Note, a value of 0 is in the *middle* of the first pixel; a value of shape[0]-1 is in the middle of the last pixel.
        So e.g. with a border of 1, points < 0.5 or > shape[0]-1.5 would be excluded.
        """
        points = np.asarray(points)
        if points.shape[dim_axis] != 2:
            raise TypeError('points must have shape 2 along dim_axis')
        
        y_vals = np.take(points, 0, axis=dim_axis)
        x_vals = np.take(points, 1, axis=dim_axis)

        excluded_top = y_vals < self.top - 0.5
        excluded_bottom = y_vals > shape[0] - self.bottom - 0.5
        excluded_left = x_vals < self.left - 0.5
        excluded_right = x_vals > shape[1] - self.right - 0.5
        return excluded_top | excluded_bottom | excluded_left | excluded_right


@dataclass(frozen=True)
class BorderedImage:
    """Image that also keeps track of some border through shifts and remaps"""
    image: onp.Array2D
    border: BorderSpec

    def __post_init__(self):
        if not isinstance(self.image, np.ndarray):
            object.__setattr__(self, 'image', np.asarray(self.image))

        if isinstance(self.border, Real):
            object.__setattr__(self, 'border', BorderSpec.equal(self.border))

    # for convenience, provide shape directly to BorderSpec methods
    @property
    def plane_shape(self) -> tuple[int, int]:
        return (self.image.shape[0], self.image.shape[1]) 
    
    @property
    def center_shape(self) -> tuple[int, int]:
        return self.border.center_shape(self.plane_shape)
    
    @property
    def center_shape_subpix(self) -> tuple[float, float]:
        return self.border.center_shape_subpix(self.plane_shape)
    
    @property
    def center(self) -> np.ndarray:
        """View into the center of this image (according to border)"""
        slices = self.border.slices(self.plane_shape)
        return self.image[slices]
    

    def shifted(self, x_shift: float, y_shift: float) -> 'BorderedImage':
        """Shift image and also adjust border"""
        shifted_image = shift_image(self.image, x_shift=x_shift, y_shift=y_shift)
        shifted_border = self.border.shifted(x_shift, y_shift) 
        return BorderedImage(image=shifted_image, border=shifted_border)
    

    def remapped(self, x_remap: Optional[onp.Array2D[np.floating]], y_remap: Optional[onp.Array2D[np.floating]]) -> 'BorderedImage':
        """Nonrigidly remap image and also adjust border"""
        remapped_image = remap_image(self.image, x_remap=x_remap, y_remap=y_remap)
        if x_remap is None:
            assert y_remap is None  # should be checked in remap_image
            return BorderedImage(image=remapped_image, border=self.border)
        assert y_remap is not None # should be checked in remap_image

        # infer new borders to fully contain shifted image
        # first get a boolean mask of where in the new image corresponds to valid pixels of the old image
        sz_y, sz_x = self.image.shape
        x_remap = np.asarray(x_remap)
        y_remap = np.asarray(y_remap)
        within_borders_x = (x_remap >= self.border.left_subpix) & (x_remap <= sz_x - 1 - self.border.right_subpix)
        within_borders_y = (y_remap >= self.border.top_subpix) & (y_remap <= sz_y - 1 - self.border.bottom_subpix)
        within_borders = within_borders_x & within_borders_y

        # then collapse along x and y and make new borders
        inds_within_x = np.flatnonzero(np.any(within_borders, axis=0))
        new_left = np.min(inds_within_x, initial=sz_x)
        new_right = np.min(sz_x - 1 - inds_within_x, initial=sz_x)

        inds_within_y = np.flatnonzero(np.any(within_borders, axis=1))
        new_top = np.min(inds_within_y, initial=sz_y)
        new_bottom = np.min(sz_y - 1 - inds_within_y, initial=sz_y)

        remapped_border = BorderSpec(left=new_left, right=new_right, top=new_top, bottom=new_bottom)
        return BorderedImage(image=remapped_image, border=remapped_border)


def colorize(im: onp.Array2D[np.number], color: Union[Sequence[float], str],
             clip_percentile: Union[float, tuple[float, float]] = (40, 99.7)) -> onp.Array3D[np.float32]:
    """
    Helper function to create an RGB image from a single-channel image using a 
    specific color.
    Source: https://bioimagebook.github.io/chapters/1-concepts/4-colors/python.html
    """
    # Check that we do just have a 2D image
    if len(s := im.shape) > 2 and s[2] != 1:
        raise ValueError('This function expects a single-channel image!')

    # Check string colors
    if isinstance(color, str):
        try:
            color_seq = COLORS[color]
        except KeyError:
            raise ValueError(f'{color} is not a recognized color')
    else:
        color_seq = color

    if not isinstance(clip_percentile, Sequence):
        clip_percentile = (clip_percentile, 100-clip_percentile)

    # Rescale the image according to how we want to display it
    im_scaled = im.astype(np.float32)
    im_scaled -= np.percentile(im_scaled, clip_percentile[0])
    im_scaled /= np.percentile(im_scaled, clip_percentile[1])
    im_scaled = np.clip(im_scaled, 0, 1)
    
    # Need to make sure we have a channels dimension for the multiplication to work
    im_scaled = np.atleast_3d(im_scaled)
    
    # Reshape the color (here, we assume channels last)
    color_seq = np.asarray(color_seq).reshape((1, 1, -1))
    return im_scaled * color_seq


def make_merge(im1: np.ndarray, im2: np.ndarray,
               color1: Union[Sequence[float], str] = 'g',
               color2: Union[Sequence[float], str] = 'r',
               clip_percentile: Union[float, tuple[float, float]] = (40, 99.7)) -> np.ndarray:
    # colorize 2 images and merge them
    rgb1 = colorize(im1, color1, clip_percentile=clip_percentile)
    rgb2 = colorize(im2, color2, clip_percentile=clip_percentile)
    return np.clip(rgb1 + rgb2, 0, 1)


def merge_to_rgb(
    color_to_im_mapping: Mapping[Union[Sequence[float], str], np.ndarray],
    clip_percentile: Union[float, tuple[float, float]] = (40, 99.7)) -> np.ndarray:
    """
    Colorize images according to their keys in color_to_im_mapping and merge into an RGB image.
    Example: merge_to_rgb({'r': <image>, (0., 1., 1.): <image>}) 
        ('c' is also understood for cyan)
    All images must have the same dimensions.
    """    
    rgb = None
    for color, im in color_to_im_mapping.items():
        channel = colorize(im, color, clip_percentile=clip_percentile)
        if rgb is None:
            rgb = channel
        else:
            rgb = np.clip(rgb + channel, 0, 1)
    
    if rgb is None:
        raise ValueError('Must provide at least one image to merge')
    
    return rgb


def shift_image(image: onp.ToFloat2D, x_shift: Real, y_shift: Real) -> np.ndarray:
    """Shift image by a number of pixels in X and Y"""
    shifts = (y_shift, x_shift)
    return ndimage.shift(image, shifts, order=1)


def shift_image_location(image: onp.ToFloat2D, start_loc: ScaledDataFrame, end_loc: ScaledDataFrame):
    """Shift image from start_loc to end_loc (both must have a single row)"""
    if start_loc.shape[0] != 1 or end_loc.shape[0] != 1:
        raise ValueError('start_loc and end_loc must both have a single row')

    start_pixels = start_loc.to_pixels().loc[:, ['x', 'y']].to_numpy().ravel()
    end_pixels = end_loc.to_pixels().loc[:, ['x', 'y']].to_numpy().ravel()
    x_shift, y_shift = end_pixels - start_pixels
    return shift_image(image, x_shift=float(x_shift), y_shift=float(y_shift))


def remap_image(image: np.ndarray, x_remap: Optional[onp.Array2D[np.floating]], y_remap: Optional[onp.Array2D[np.floating]]):
    """Use CV2 to remap an image according to remap function as returned from register_ROIs"""
    if x_remap is None or y_remap is None:
        if y_remap is not None or x_remap is not None:
            raise ValueError('x_remap and y_remap should both be either defined or not')
        return image
    return cv2.remap(image.astype(np.float32), x_remap, y_remap, cv2.INTER_CUBIC)


def invert_mapping(
    x_remap: onp.Array2D[np.floating], y_remap: onp.Array2D[np.floating], n_iters=10, damping=0.5
    ) -> tuple[onp.Array2D[np.floating], onp.Array2D[np.floating]]:
    """Adapted from https://stackoverflow.com/questions/72635492/what-are-the-inaccuracies-of-this-inverse-map-function-in-opencv"""
    # create ground-truth identity map
    I_y, I_x = np.indices(x_remap.shape, dtype=x_remap.dtype)

    # create matrices to hold the inverse
    x_inv = np.copy(I_x)
    y_inv = np.copy(I_y)

    for _ in range(n_iters):
        I_est_x, I_est_y = compose_mappings((x_remap, y_remap), (x_inv, y_inv))
        x_inv += (I_x - I_est_x) * damping
        y_inv += (I_y - I_est_y) * damping

    return x_inv, y_inv


@overload
def compose_mappings(
    xy_remap1: tuple[onp.Array2D, onp.Array2D], /, *xy_remaps: tuple[onp.Array2D, onp.Array2D]
    ) -> tuple[onp.Array2D, onp.Array2D]:
    ...

@overload
def compose_mappings(
    *xy_remaps: Union[tuple[onp.Array2D, onp.Array2D], tuple[None, None]]
    ) -> Union[tuple[onp.Array2D, onp.Array2D], tuple[None, None]]:
    ...

def compose_mappings(*xy_remaps: Union[tuple[onp.Array2D, onp.Array2D], tuple[None, None]]
                     ) -> Union[tuple[onp.Array2D, onp.Array2D], tuple[None, None]]:
    """
    Compose together all of the passed mappings, each of which should be an (X, Y)
    tuple and have the same shape. e.g. [A -> B, B -> C, C -> D] becomes A -> D.
    """
    non_nops = [remap for remap in xy_remaps if remap[0] is not None]

    if len(non_nops) == 0:
        return None, None
    
    cum_remap_x, cum_remap_y = non_nops[0]
    for next_x, next_y in non_nops[1:]:
        cum_remap_x = remap_image(cum_remap_x, x_remap=next_x, y_remap=next_y)
        cum_remap_y = remap_image(cum_remap_y, x_remap=next_x, y_remap=next_y)
    
    return cum_remap_x, cum_remap_y


def remap_points(
    points: onp.Array2D, x_remap: Optional[onp.Array2D], y_remap: Optional[onp.Array2D],
    mapping_is_inverted=False) -> np.ndarray:
    """
    Map a set of points from one coordinate system to another using a nonrigid mapping
    There must be 2 columns and they are assumed to be (Y, X).

    If mapping_is_inverted is true, and we are mapping points from session i to j,
        x_remap and y_remap should be a precomputed inverse of the mapping matrices
        used to map an *image* from session i to j (obtained using invert_mapping).
    """
    points = np.atleast_2d(points)
    if points.ndim > 2 or points.shape[1] != 2:
        raise ValueError('Points should be a matrix with 2 columns (Y and X)')
    yvals = points[:, 0]
    xvals = points[:, 1]

    if x_remap is None or y_remap is None:
        if y_remap is not None or x_remap is not None:
            raise ValueError('x_remap and y_remap should both be either defined or not')
        mapped_vals = (yvals, xvals)
    else:
        if mapping_is_inverted:
            remap_inv_x, remap_inv_y = x_remap, y_remap
        else:
            # take inverse of remapping so that we can do regular-grid interpolation
            # we want to map (y, x) locations to the coordinates in the new space (given by the inverted mapping)
            remap_inv_x, remap_inv_y = invert_mapping(x_remap=x_remap, y_remap=y_remap)

        interpolants = [
            interpolate.RectBivariateSpline(range(x_remap.shape[0]), range(x_remap.shape[1]), remap_dim)
            for remap_dim in (remap_inv_y, remap_inv_x)
        ]
        mapped_vals = [interpolant(yvals, xvals, grid=False) for interpolant in interpolants]
    
    return np.column_stack(mapped_vals)


def remap_points_from_df[DataFrameType: pd.DataFrame](
    df: DataFrameType, x_remap: Optional[np.ndarray], y_remap: Optional[np.ndarray]) -> DataFrameType:
    """
    Map a set of points from one coordinate system to another using a nonrigid mapping
    There must be 2 columns called x and y. A copy will be returned with x and y mapped
    and all other columns unchanged.
    If input is a ScaledDataFrame, this function handles converting the x and y columns
    to pixels to do the mapping and then back to the original unit(s).
    """
    if 'y' not in df or 'x' not in df:
        raise ValueError('DataFrame must have y and x values')
    
    yxvals = df.loc[:, ['y', 'x']]
    if isinstance(yxvals, ScaledDataFrame):
        orig_dtypes = yxvals._check_all_scaled()        
        yxvals = yxvals.to_pixels()
    else:
        orig_dtypes = None

    mapped_vals = remap_points(yxvals.to_numpy(), x_remap=x_remap, y_remap=y_remap)
    df_mapped = df.copy()

    if orig_dtypes is not None:
        assert isinstance(yxvals, ScaledDataFrame)

        for orig_dtype, col_name, values in zip(orig_dtypes, ['y', 'x'], mapped_vals.T):
            col = ScaledSeries(
                values, index=df.index,
                dtype=ScaledPixels(um_per_pixel=orig_dtype.um_per_pixel, dtype=orig_dtype.dtype))
            if (unit := orig_dtype.unit) is None:
                raise RuntimeError(f'Inconsistent unit for columns {col_name}')
            setattr(df_mapped, col_name, col.to_unit(unit))
    else:
        df_mapped.loc[:, ['y', 'x']] = mapped_vals
    
    return df_mapped


def preprocess_proj_for_seed(mean_img: onp.Array2D[np.floating], med_w: int = 25,
                             borders: Sequence[BorderSpec] = (BorderSpec.equal(0),)) -> onp.Array2D[np.floating]:
    """Make a brightness-normalized mean image for CNMF seed calculation"""
    concat_planes = len(borders)

    mean_frac_img_planes: list[np.ndarray] = []
    # split apart to process each plane separately
    for plane, border in zip(np.split(mean_img, concat_planes, axis=1), borders):
        # exclude the border, if any, for normalization
        center_slices = border.slices(plane.shape)
        center_part = plane[center_slices]
        local_med_img = median_filter(center_part, size=med_w)
        valid_pix = local_med_img != 0
        mean_frac_img = np.zeros_like(center_part)
        mean_frac_img[valid_pix] = center_part[valid_pix] / local_med_img[valid_pix]
        plane_corrected = np.zeros_like(plane)
        plane_corrected[center_slices] = mean_frac_img
        mean_frac_img_planes.append(plane_corrected)
    return np.concatenate(mean_frac_img_planes, axis=1)


def calc_weighted_median(data: np.ndarray, weights: onp.Array1D[np.floating], axis=0):
    """See: https://github.com/nudomarinero/wquantiles/blob/master/wquantiles.py"""
    ind_sorted = np.argsort(data, axis=axis)
    data_sorted = np.take_along_axis(data, ind_sorted, axis=axis)
    weights_sorted = weights[ind_sorted]

    Sn = np.cumsum(weights_sorted, axis=axis)
    Pn = (Sn - 0.5 * weights_sorted) / np.take(Sn, [-1], axis=axis)

    # loop to use np.interp on vectors
    axis = data.ndim + axis if axis < 0 else axis  # deal with negative axes
    Ni, Nj = data.shape[:axis], data.shape[axis+1:]
    res = np.empty(Ni + Nj)
    for ii in np.ndindex(Ni):
        for jj in np.ndindex(Nj):
            res[ii + jj] = np.interp(0.5, Pn[ii + (slice(None),) + jj], data_sorted[ii + (slice(None),) + jj])

    return res


def imshow_scaled(ax: Axes, image: ArrayLike, vmin_pct=40., vmax_pct=99.7, axes_off=True, **kwargs):
    """Convenience function b/c I'm tired of typing np.percentile"""
    vmin, vmax = np.percentile(np.ravel(image), [vmin_pct, vmax_pct])
    ax.imshow(image, vmin=float(vmin), vmax=float(vmax), **kwargs)
    if axes_off:
        ax.set_axis_off()