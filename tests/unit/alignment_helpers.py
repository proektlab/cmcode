"""
Shared builders and fakes for the tests of cmcode.alignment (tests/unit/test_alignment_*.py).

Synthetic images are sums of Gaussian blobs. Footprints are flattened in F order like CaImAn's A matrix
(see the `make_footprints` fixture in tests/conftest.py).

Remap convention (cv2.remap, used by cmcode.util.image.remap_image): output(y, x) = input(y_remap, x_remap).
If the content of template2 is displaced by (dy, dx) relative to template1, the remap that warps template2
to fit template1 is y_remap = y + dy, x_remap = x + dx.
"""
from collections.abc import Sequence
from datetime import date
from types import SimpleNamespace
from typing import Any, Optional, Union

import numpy as np
import pytest
from scipy import sparse

from cmcode import caiman_analysis as cma
from cmcode.util.naming import make_sess_name, split_sess_name
from cmcode.util.scaled import ScaledDataFrame, make_um_df

MOUSE = 77
UM_PER_PIXEL = {'x': 1.5, 'y': 2.0}


# ---------- images and remaps ---------- #

def random_centers(seed: int, n: int, shape: tuple[int, int], margin=5.) -> list[tuple[float, float]]:
    rng = np.random.default_rng(seed)
    return [(float(y), float(x)) for y, x in zip(rng.uniform(margin, shape[0] - margin, n),
                                                 rng.uniform(margin, shape[1] - margin, n))]


def blob_image(shape: tuple[int, int], centers: Sequence[tuple[float, float]], sigma=2.,
               offset: tuple[float, float] = (0., 0.)) -> np.ndarray:
    """float32 image with a Gaussian blob at each (y, x) center, all displaced by offset = (dy, dx)"""
    y, x = np.indices(shape, dtype=float)
    img = np.zeros(shape)
    for cy, cx in centers:
        img += np.exp(-((y - cy - offset[0]) ** 2 + (x - cx - offset[1]) ** 2) / (2 * sigma ** 2))
    return img.astype(np.float32)


def remap_offset(x_remap: np.ndarray, y_remap: np.ndarray, x_origin=0.) -> tuple[float, float]:
    """Median (dy, dx) encoded by a remap, relative to the identity grid (x_origin = x offset of the plane)"""
    y, x = np.indices(x_remap.shape)
    return float(np.median(y_remap - y)), float(np.median(x_remap - x - x_origin))


def disk(shape: tuple[int, int], center: tuple[float, float], radius: float, value=1.) -> np.ndarray:
    y, x = np.indices(shape)
    return np.where((y - center[0]) ** 2 + (x - center[1]) ** 2 <= radius ** 2, value, 0.)


def footprints_from_images(*images: np.ndarray) -> sparse.csc_matrix:
    """Stack 2D images into a pixels x components matrix (F-order flattening)"""
    return sparse.csc_matrix(np.column_stack([np.asarray(img, dtype=float).ravel(order='F') for img in images]))


def coms_um(centers: Sequence[tuple[float, float]], plane: Union[float, Sequence[float]] = 0.,
            um_per_pixel: Optional[dict[str, float]] = None) -> ScaledDataFrame:
    """Centers of mass in um (columns y, x, plane) for pixel centers, like SessionAnalysis.get_coms_3d(unit='um')"""
    umpp = um_per_pixel or {'y': 1., 'x': 1.}
    centers_arr = np.array(centers, dtype=float).reshape(-1, 2)
    planes = np.broadcast_to(np.asarray(plane, dtype=float), (len(centers_arr),))
    return make_um_df({'y': centers_arr[:, 0] * umpp['y'], 'x': centers_arr[:, 1] * umpp['x'], 'plane': planes},
                      pixel_size={'y': umpp['y'], 'x': umpp['x'], 'plane': None})


# ---------- fake sessions ---------- #

class FakeSessions:
    """
    Registry of fake SessionAnalysis objects (SimpleNamespaces) that replaces cma.load_latest.
    Sessions are keyed by session name ('5' or '5_tag'); load_latest accepts either an int sess_id
    plus tag or a session name string, as the real one does. Each call is recorded in `calls`.
    """
    def __init__(self):
        self.sessions: dict[str, SimpleNamespace] = {}
        self.calls: list[tuple[str, str]] = []  # (sess_name, rec_type)

    @classmethod
    def install(cls, monkeypatch: pytest.MonkeyPatch) -> 'FakeSessions':
        fake = cls()
        monkeypatch.setattr(cma, 'load_latest', fake.load_latest)
        return fake

    def add(self, sess_name: Union[str, int], scan_day: Optional[date] = None, **attrs: Any) -> SimpleNamespace:
        """
        Add a session with defaults for the attributes most functions need (metadata, scan_day,
        select_cnmf_run, get_selected_uuid); keyword arguments override or add attributes.
        """
        sess_id, tag = split_sess_name(str(sess_name))
        name = make_sess_name(sess_id, tag)
        sess = SimpleNamespace(
            mouse_id=MOUSE, sess_id=sess_id, tag=tag, sess_name=name,
            metadata={'um_per_pixel_x': UM_PER_PIXEL['x'], 'um_per_pixel_y': UM_PER_PIXEL['y'],
                      'num_planes': 1, 'scanning_mode': 'unidirectional'},
            scan_day=scan_day if scan_day is not None else date(2024, 1, sess_id),
            selected_uuids=[],
            get_selected_uuid=lambda: f'uuid-{name}',
        )
        sess.select_cnmf_run = lambda uuid, **kwargs: sess.selected_uuids.append(uuid)
        for key, val in attrs.items():
            setattr(sess, key, val)
        self.sessions[name] = sess
        return sess

    def load_latest(self, mouse_id, sess_id, rec_type='learning_ppc', tag=None, **kwargs) -> SimpleNamespace:
        if isinstance(sess_id, str):
            sess_id, name_tag = split_sess_name(sess_id)
            tag = tag or name_tag
        name = make_sess_name(int(sess_id), tag)
        self.calls.append((name, rec_type))
        try:
            return self.sessions[name]
        except KeyError:
            raise RuntimeError(cma.NO_FILES_MSG)

# footprints are disks on a DIMS plane at the positions in CELLS (row, col)
DIMS = (30, 30)
CELLS = {0: (6., 6.), 1: (6., 22.), 2: (22., 6.), 3: (22., 22.), 4: (14., 14.), 5: (25., 14.)}


def cells(*ids: int, offset=(0., 0.), radius=3.) -> sparse.csc_matrix:
    """Footprints of the given CELLS, optionally all displaced by offset (rows, cols)"""
    return footprints_from_images(*[disk(DIMS, (CELLS[c][0] + offset[0], CELLS[c][1] + offset[1]), radius) for c in ids])
