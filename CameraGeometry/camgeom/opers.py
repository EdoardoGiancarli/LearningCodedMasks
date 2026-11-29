"""
Module for `camgeom` helper objs.
"""

import json
from pathlib import Path
from typing import Any
import warnings

import pandas as pd

from bloodmoon.coords import shift2angle, equatorial2shift
from bloodmoon.mask import CodedMaskCamera
from bloodmoon.types import CoordEquatorial
from darksun.benchmarking import source_catalogue_data
from darksun.data import DataLoader, CatalogueLoader


# -----------   I/O operators   -----------

def save_json(data: Any, filepath: str | Path, mode: str = 'w') -> None:
    with open(filepath, mode) as f:
        json.dump(data, f, indent=4)
    return

def load_json(filepath: str | Path) -> dict[str, Any]:
    with open(filepath, 'r') as f:
        dmap = json.load(f)
    return dmap


def save_to_csv(df: pd.DataFrame, save_to: str | Path, **kwargs) -> None:
    """Saves input DataFrame to CSV file."""
    df.to_csv(save_to, **kwargs)
    return

def load_from_csv(filepath: str | Path, index_col: int = 0, **kwargs) -> pd.DataFrame:
    """Load CSV file into DataFrame."""
    df = pd.read_csv(filepath, index_col=index_col, **kwargs)
    return df


def select_sims(
    parent: str | Path,
    pattern: str = '*',
    exclude: tuple[str | Path, ...] = (),
) -> tuple[Path, ...]:
    """
    Globs WM sims with given pattern in parent dir.
    """
    def check_fpath(p: str | Path, matches: set[Path]) -> Path:
        p = Path(p)
        p = parent / p if not p.is_absolute() else p
        if p not in matches:
            warnings.warn(f"Chosen file (to select/exclude) '{p.name}' not in directory.")
        return p

    parent = Path(parent)
    matches = set(parent.glob(pattern))
    if not exclude:
        return tuple(matches)

    exclude = tuple(check_fpath(p, matches) for p in exclude)
    return tuple(matches.difference(exclude))

def check_and_pick(parent: Path, pattern: str) -> Path:
    matches = tuple(parent.glob(pattern))
    if not matches:
        raise ValueError(f"A file matching the pattern {str(parent / pattern)} is expected but missing.")
    f, *extra_matches = matches
    if extra_matches:
        raise ValueError(
            f"Found unexpected extra matches for glob pattern {str(parent / pattern)}."
            f"File with pattern {pattern} should be unique"
        )
    return f


# ------   coords handling   ------

def get_source_coords(sourceID: str, catalogue: CatalogueLoader) -> CoordEquatorial:
    """Extracts the source RA/Dec coords from catalogue."""
    data = source_catalogue_data(sourceID, catalogue.DLdata)
    return CoordEquatorial(data['RA'], data['DEC'])

def equatorial2angle(
    sdl: DataLoader,
    camera: CodedMaskCamera,
    ra: float,
    dec: float,
) -> tuple[float, float]:
    """Converts RA/Dec coords to camera local-frame angular coords."""
    shifts = equatorial2shift(sdl, camera, ra, dec)
    tx, ty = map(lambda s: shift2angle(camera, s), shifts)
    return tx, ty


# -----------   data operators   -----------

def arcmin2deg(val: float, unit: str) -> float:
    avail = ('deg', 'arcmin')
    if unit not in avail:
        raise ValueError(f"Invalid unit '{unit}', must be in {avail}")
    return val if unit == 'deg' else val / 60

def micron2mm(val: float, unit: str) -> float:
    avail = ('mm', 'micron')
    if unit not in avail:
        raise ValueError(f"Invalid unit '{unit}', must be in {avail}")
    return val if unit == 'mm' else 1e-3 * val


def update_entry(data: dict, keypath: str, value: Any, sep: str = '.') -> None:
    """Edits input dict entry defined by `keypath` with given `value`, in-place."""
    keys = keypath.split(sep)
    curr = data
    for k in keys[:-1]:
        curr = curr[k]
    curr[keys[-1]] = value
    return


def update_maskOff(data: dict[str, Any], idx: int, val: float) -> None:
    """Adds given value offset to mask pos along specified axis."""
    data['mask']['maskOff'][idx] += val
    return

def update_maskRot(data: dict[str, Any], idx: int, val: float) -> None:
    """Overwrites given value to mask rot angle along specified axis."""
    data['mask']['maskRot'][idx] = val
    return

def update_detPos(data: dict[str, Any], idx: int, val: float, sddID: str) -> None:
    """Adds given value offset to SDD pos along specified axis."""
    data['focalplane']['detPos'][sddID][idx] += val
    return

def update_detRot(data: dict[str, Any], idx: int, val: float, sddID: str) -> None:
    """Overwrites given value to SDD rot angle along specified axis."""
    data['focalplane']['detRot'][sddID][idx] = val
    return


# end