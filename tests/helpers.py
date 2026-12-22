"""
Plain helper functions shared by test modules in different areas (import them explicitly).
Shared fixtures go in tests/conftest.py instead, or in a helper module registered there with pytest_plugins.
"""
from collections.abc import Iterable
from pathlib import Path

import caiman as cm
from caiman.paths import memmap_frames_filename
import numpy as np
import optype.numpy as onp

from cmcode.util.types import MaybeSparse, ST


# ------------------------- footprints (CaImAn's A matrix) ------------------------- #

def flat(img: np.ndarray) -> onp.Array1D:
    """Flatten an image in F order, like a column of CaImAn's A matrix"""
    return np.asarray(img).ravel(order='F')


def col_image(A: MaybeSparse[ST], c: int, dims: tuple[int, int], plane: int = 0) -> onp.Array2D[ST]:
    """Get component c of A (optionally on a given plane) back as a 2D image"""
    pix_per_plane = dims[0] * dims[1]
    col = A[:, c] if isinstance(A, np.ndarray) else A[:, [c]].toarray().ravel()
    return col[plane * pix_per_plane:(plane + 1) * pix_per_plane].reshape(dims, order='F')


# ------------------------- pixel remappings (for cv2.remap) ------------------------- #

def identity_maps(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(x_remap, y_remap) for cv2.remap that leave an image unchanged"""
    y, x = np.indices(shape, dtype=np.float32)
    return x, y


def translation_maps(shape: tuple[int, int], *, dy: float = 0., dx: float = 0.) -> tuple[np.ndarray, np.ndarray]:
    """
    Maps with output(y, x) = input(y + dy, x + dx), i.e. image content moves by (-dy, -dx).
    These warp an image whose content is displaced by (dy, dx) back onto the original.
    """
    x, y = identity_maps(shape)
    return x + np.float32(dx), y + np.float32(dy)


# ------------------------- raw data and movie files ------------------------- #

def get_raw_dir(root: Path, mouse: int | str = 123, rec_type='learning_ppc') -> Path:
    """Raw data dir of a mouse under the given root data dir (created if necessary)"""
    raw_dir = root / 'raw' / rec_type / str(mouse)
    raw_dir.mkdir(parents=True, exist_ok=True)
    return raw_dir


def touch_trials(raw_dir: Path, sess: int, trials: Iterable[int], mouse: int | str = 123):
    """Create empty .sbx files named like Scanbox recordings for the given trials of a session"""
    for trial in trials:
        (raw_dir / f'{mouse}_{sess:03d}_{trial:03d}.sbx').touch()


def write_f_order_mmap(directory: Path, base_name: str, movie: np.ndarray) -> str:
    """Write a (frames, Y, X) movie as an F-order CaImAn mmap file (name encodes dims/frames) and return its path"""
    T, *dims = movie.shape
    path = str(directory / memmap_frames_filename(base_name, tuple(dims), T, order='F'))
    mm = np.memmap(path, dtype=np.float32, mode='w+', shape=(int(np.prod(dims)), T), order='F')
    mm[:] = movie.reshape((T, -1), order='F').T
    mm.flush()
    del mm
    return path


def load_movie(path) -> np.ndarray:
    """Load (frames, Y, X) into memory (so no memmap stays open)"""
    return np.array(cm.load(str(path)))
