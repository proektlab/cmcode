"""Small helpers shared by the test_caiman_viz*.py files"""
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from cmcode import caiman_viz as cv


def blob(shape: tuple[int, int], cy: float, cx: float, sigma: float = 1.) -> np.ndarray:
    """Gaussian blob image (peak 1) centered at (cy, cx)"""
    y, x = np.indices(shape)
    return np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * sigma ** 2))


def square_ring(cx: float, cy: float, half: float = 1.) -> np.ndarray:
    """Closed square contour (5 x [x, y] vertices) centered at (cx, cy)"""
    return np.array([[cx - half, cy - half], [cx + half, cy - half], [cx + half, cy + half],
                     [cx - half, cy + half], [cx - half, cy - half]], dtype=float)


NAN_ROW = np.array([[np.nan, np.nan]])


def caiman_style_contour(*rings: np.ndarray) -> np.ndarray:
    """Contour coordinates in the format of caiman's get_contours: [nan; ring1; nan; ring2; ...; nan]"""
    parts = [NAN_ROW]
    for ring in rings:
        parts += [ring, NAN_ROW]
    return np.concatenate(parts, axis=0)


def quiet_widgets(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """
    Make ButtonWithFeedback usable outside Jupyter: record what caiman_viz displays instead of printing it,
    and skip its 5 s pause after success. Returns the list of displayed objects.
    """
    shown: list[Any] = []
    monkeypatch.setattr(cv, 'display', shown.append)
    monkeypatch.setattr(cv, 'time', SimpleNamespace(sleep=lambda _seconds: None, time=time.time))
    return shown


class Recorder:
    """Callable that records its calls (args, kwargs) and returns a fixed value"""
    def __init__(self, return_value: Any = None):
        self.calls: list[tuple[tuple, dict]] = []
        self.return_value = return_value

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.return_value

    @property
    def kwargs(self) -> dict:
        """kwargs of the only call"""
        assert len(self.calls) == 1, f'expected 1 call, got {len(self.calls)}'
        return self.calls[0][1]

    @property
    def args(self) -> tuple:
        """args of the only call"""
        assert len(self.calls) == 1, f'expected 1 call, got {len(self.calls)}'
        return self.calls[0][0]
