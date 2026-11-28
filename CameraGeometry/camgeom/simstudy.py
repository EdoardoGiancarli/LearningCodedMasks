"""
Coded-mask camera geometric configuration analyser.
This module is intended for benchmarking the performance of a LEM-X camera accounting for assembling systematics,
such as mask and/or SDDs (or even whole detector plane) rotations and/or shifts with respect to the nominal design.
"""

from functools import lru_cache, partial
from pathlib import Path
from typing import Any, Callable, Optional
import warnings

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.optimize import least_squares
from tqdm import tqdm

from bloodmoon.coords import (
    pos2shift,
    shift2angle,
    equatorial2pos,
    equatorial2shift,
)
from bloodmoon.images import argmax
from bloodmoon.mask import CodedMaskCamera
from bloodmoon.mask import (
    count,
    decode,
    variance,
)
from bloodmoon.optim import model_sky
from bloodmoon.types import CoordEquatorial
import darksun as ds
from darksun.benchmarking import source_catalogue_data, crop_source_psf
from darksun.data import DataLoader, CatalogueLoader
from darksun.filtering import select_source_photons

from .types import OptResult


# ------   I/O operations   ------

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

def save_to_csv(df: pd.DataFrame, save_to: str | Path, **kwargs) -> None:
    """Saves input DataFrame to CSV file."""
    df.to_csv(save_to, **kwargs)
    return

def load_from_csv(filepath: str | Path, index_col: int = 0, **kwargs) -> pd.DataFrame:
    """Load CSV file into DataFrame."""
    df = pd.read_csv(filepath, index_col=index_col, **kwargs)
    return df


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


# ------   array operations   ------

def find_boxmax(
    arr: NDArray,
    centre: tuple[int, int],
    boxsize: int | tuple[int, int] = 5,
) -> tuple[int, int]:
    """Finds argmax of given `arr` in box centered around `centre`."""
    br, bc = (boxsize, boxsize) if isinstance(boxsize, int) else boxsize
    p, q = centre
    r0, r1 = max(0, p - br), min(arr.shape[0], p + br + 1)
    c0, c1 = max(0, q - bc), min(arr.shape[1], q + bc + 1)
    n, m = argmax(arr[r0 : r1, c0 : c1])
    return r0 + int(n), c0 + int(m)


# ------   output data logging   ------

def srcdmap_to_df(dmap: dict[str, dict[str, float]], set_srcID_col: bool = True) -> pd.DataFrame:
    """Convert given source data dmap to pandas DataFrame."""
    df = pd.DataFrame.from_dict(dmap, orient='index')
    if set_srcID_col:
        df.reset_index(names=['srcID'], inplace=True)
    return df


# -----------   source PSF fit    -----------

def _get_covar_from_jac(jac: NDArray, scale: float = 1.0):
    """Computes CoVar matrix from Jacobian via SVD, accounting for rank-deficiency."""
    _, s, vt = np.linalg.svd(jac, full_matrices=False)

    if not s.size or not s[0]:
        return np.full((jac.shape[1], jac.shape[1]), np.inf, dtype=np.float64)

    thresh = np.finfo(float).eps * max(jac.shape) * s[0]
    s_inv = np.divide(1.0, s, out=np.zeros_like(s), where=s > thresh)
    pcov = (vt.T * np.square(s_inv)) @ vt

    return scale * pcov

def solver(
    func: Callable[[NDArray], Any],
    x0: NDArray,
    abs_sigma: bool = False,
    verbose: bool = False,
    **kwargs,
) -> OptResult:
    """
    Defines the fit solver for the source model parameters optimisation.
    The optimisation procedure is performed with scipy's `least_squares`.

    # Notes:
        * `abs_sigma` refers to measurements uncertainties for
          uncorrelated residuals (i.e., `w_i = 1 / sigma_i`).
    """
    res = least_squares(fun=func, x0=x0, **kwargs)

    dof = max(1, res.fun.size - res.x.size)
    chi2 = float(2 * res.cost / dof)
    pcov = _get_covar_from_jac(res.jac, scale=1.0 if abs_sigma else chi2)
    out = OptResult(res.x, pcov, chi2, int(res.status))

    if verbose:
        errs = np.sqrt(np.clip(np.diag(pcov), a_min=0.0, a_max=None))
        get_par_gain = lambda st, opt: (opt - st) * 100 / abs(st) if st else opt

        print(f'\n## Optimisation Results:')
        for idx, (s, p, dp) in enumerate(zip(x0, res.x, errs)):
            print(
                f'  * p[{idx}]:\n'
                f'      - START: {float(s):.7f}\n'
                f'      - OPTIM: {float(p):.7f} +/- {float(dp):.7f}\n'
                f'      - GAIN: {float(get_par_gain(s, p)):.3f} %'
            )

    return out


def fitter(
    camera: CodedMaskCamera,
    skymap: NDArray,
    arg_sky: tuple[int, int],
    vignetting: bool | Callable[[CodedMaskCamera, NDArray, float, float], NDArray],
    psfy: bool | Callable[[CodedMaskCamera, NDArray], NDArray],
    weights: Optional[NDArray] = None,
    psf_crp_xyoff: tuple[int, int] = (0, 0),
    cam_coding_power: float = 0.85,
    abs_sigma: bool = False,
    use_cached: bool = True,
    verbose: bool = False,
) -> OptResult:
    """
    Performs single point-like source PSF and parameters fit procedure.
    """
    # process source PSF (crop + flattening for optimised fit performance)
    rows, cols = crop_source_psf(camera, arg_sky, *psf_crp_xyoff)
    process_arr: Callable[[NDArray], NDArray] = lambda arr: arr[rows, cols].ravel()

    # since sky decoding is linear wrt counts, we compute a normalised model
    def _norm_model(shift_x: float, shift_y: float) -> NDArray:
        """Computes normalised source PSF."""
        sky = model_sky(camera, shift_x, shift_y, 1.0, vignetting, psfy)
        return process_arr(sky)

    get_norm_model = (
        lru_cache(maxsize=64)(_norm_model) if use_cached else _norm_model
    )

    sky_ydata = process_arr(skymap)
    w = process_arr(weights) if weights is not None else np.ones_like(sky_ydata)

    sx_start, sy_start = pos2shift(camera, *arg_sky)
    sky_peak = skymap[*arg_sky]
    cts_start = sky_peak / cam_coding_power if psfy else sky_peak
    p0 = np.array([sx_start, sy_start, cts_start])

    # define fit params boundaries
    #   * source shifts are allowed to fluctuate in a 4x4 binning element box 
    #     as the PSF peak position is close enough to the true source coords;
    #     A small box also account for superimposed or close sources, which
    #     may introduce biases in the PSF and params fit procedure
    #   * the box is built from the digital upsampling to account for both
    #     vignetting and inclined penetration from off-axis photons
    #   * the fluence cannot be smaller than the one observed at the peak due
    #     to instrumental effects action (lower value is just for precaution)
    halfbox_x, halfbox_y = (
        2 * camera.specs.mask_deltax / camera.upscale_f.x,
        2 * camera.specs.mask_deltay / camera.upscale_f.y,
    )
    low_bnd = (
        max(sx_start - halfbox_x, camera.bins_sky.x[0]),
        max(sy_start - halfbox_y, camera.bins_sky.y[0]),
        0.9 * cts_start,
    )
    up_bnd = (
        min(sx_start + halfbox_x, camera.bins_sky.x[-1]),
        min(sy_start + halfbox_y, camera.bins_sky.y[-1]),
        1.4 * cts_start,
    )

    # define model Jacobian and diff steps 5000x smaller
    # than single oversampled binning grid element
    dsx, dsy = 1e-4 * halfbox_x, 1e-4 * halfbox_y

    def jac(pars: NDArray) -> NDArray:
        sx, sy, cts = pars
        f0 = get_norm_model(sx, sy)
        
        h_x = dsx if sx + dsx <= up_bnd[0] else -dsx
        f1_sx = (get_norm_model(sx + h_x, sy) - f0) / h_x
        h_y = dsy if sy + dsy <= up_bnd[1] else -dsy
        f1_sy = (get_norm_model(sx, sy + h_y) - f0) / h_y
        
        J = np.empty((sky_ydata.size, 3), dtype=np.float64)
        J[:, 0] = w * cts * f1_sx
        J[:, 1] = w * cts * f1_sy
        J[:, 2] = w * f0
        return J

    def objective(pars: NDArray) -> NDArray:
        sx, sy, cts = pars
        return w * (cts * get_norm_model(sx, sy) - sky_ydata)

    slv_kws = dict(
        jac=jac,
        bounds=(low_bnd, up_bnd),
        method='trf',
        ftol=1e-8,
        xtol=1e-8,
        x_scale='jac',
    )
    result = solver(
        func=objective,
        x0=p0,
        abs_sigma=abs_sigma,
        verbose=verbose,
        **slv_kws,
    )
    return result


# ------   analysis   ------

def fit_src_in_skygrid(
    camera: CodedMaskCamera,
    sdl: DataLoader,
    ctg: CatalogueLoader,
    src_fitter: Callable[[NDArray, tuple[int, int], NDArray], OptResult],
    log_progress: bool = True,
    **phs_corr,
) -> dict[str, dict[str, float]]:
    """
    Reconstructs and fits each catalogued point-like source across the sky field,
    building an output log with data from fitted and true source parameters.

    Args:
        camera (CodedMaskCamera):
            Coded-mask camera model defining geometry and binning.
        sdl (DataLoader):
            Instance with exposure photon event list.
        ctg (CatalogueLoader):
            Source catalogue. Entries with `ID == '-1'` are
            treated as CXB and excluded from the fitted target list.
        src_fitter (Callable[[NDArray, tuple[int, int], NDArray], OptResult]):
            Pre-configured point-source PSF fitter accepting
            `(skymap, arg_sky, weights)` and returning an `OptResult`.
        log_progress (bool):
            Whether to display a `tqdm` progress bar over catalogue sources.
        **phs_corr:
            Optional keyword arguments forwarded to `bloodmoon.mask.count`
            (e.g., mask-SDDplane relative rotation corrections).

    Returns:
        Mapping `{srcID: metrics}` where each inner dictionary stores fitted sky
        shifts (`[mm]`), true and residuals angular coords (`[deg]`, `[arcmin]`),
        true/fitted/cross-correlation peak counts, relative and sigma-normalised count
        residuals, and peak SNR.
    """
    out_dmap: dict[str, dict[str, float]] = {}
    src_list = ctg.DLdata[(ctg.DLdata['ID'] != '-1')]  # exclude CXB

    # filter CXB (same for all sources) and create detector image to only filter for
    # target source photons once (needed in loop for shadowgram and true counts);
    # total detector image is CXB + SRC for each SRC in list
    exclude_srcs: list[CoordEquatorial] = [
        CoordEquatorial(ra, dec) for ra, dec in zip(src_list['RA'], src_list['DEC'])
    ]
    cxb = ds.filter_data(sdl.DLdata, E_min=None, E_max=None, coords=exclude_srcs)
    cxb_detector, _ = count(camera, cxb, **phs_corr)

    loop = zip(src_list['NAME'], src_list['RA'], src_list['DEC'])
    loop = tqdm(loop, total=len(src_list), desc="Sky-field Analysis") if log_progress else loop

    for srcID, ra, dec in loop:
        if log_progress: loop.set_description_str(f'ID: {srcID.upper()}')
        
        # filter for source + CAI operations
        src_coords = CoordEquatorial(ra, dec)
        src_phs = select_source_photons(src_coords, sdl.DLdata, verbose=False)
        src_detector, _ = count(camera, src_phs, **phs_corr)

        detector = src_detector + cxb_detector
        skymap = decode(camera, detector)
        varmap = variance(camera, detector)

        # fit source params from PSF
        src_pos = equatorial2pos(sdl, camera, *src_coords)
        src_peak = find_boxmax(skymap, src_pos, boxsize=2 * camera.upscale_f.x + 1)

        try:
            pars, pcov, *_ = src_fitter(
                skymap=skymap,
                arg_sky=src_peak,
                weights=np.sqrt(np.clip(varmap, a_min=1.0, a_max=None)),
            )
        except Exception as e:
            print(f"{type(e).__name__} for src {srcID}: {e}")
            continue

        # compute out vals
        sx_opt, sy_opt, cts_opt = pars
        tx_opt, ty_opt = map(lambda x: shift2angle(camera, x), (sx_opt, sy_opt))

        tx_true, ty_true = equatorial2angle(sdl, camera, *src_coords)
        cts_true = src_detector.sum()
        
        cts_peak, var_peak = skymap[*src_peak], varmap[*src_peak]
        peak_sigma = pow(var_peak, 0.5)
        tot_sigma = pow(var_peak + pcov[-1, -1], 0.5)

        out_dmap[srcID] = {
            'shiftX_opt [mm]': sx_opt,
            'shiftY_opt [mm]': sy_opt,

            'angleX [deg]': tx_true,
            'angleY [deg]': ty_true,
            'DangleX [arcmin]': (tx_opt - tx_true) * 60,
            'DangleY [arcmin]': (ty_opt - ty_true) * 60,

            'true cts': cts_true,
            'optim cts': cts_opt,
            'Dcts [%]': (cts_opt - cts_true) * 100 / cts_true,
            'D_Dcts [%]': tot_sigma * 100 / cts_true,
            'Dcts [sigma]': (cts_opt - cts_true) / tot_sigma,

            'cc peak cts': cts_peak,
            'cc Dcts [%]': (cts_peak - cts_true) * 100 / cts_true,
            'cc Dcts [sigma]': (cts_peak - cts_true) / peak_sigma,

            'SNR': cts_peak / peak_sigma,
        }
        for a in out_dmap[srcID]:
            out_dmap[srcID][a] = float(out_dmap[srcID][a])

    return out_dmap


def analyse_camgeom(
    in_out_fpaths: tuple[str, str],
    camera: CodedMaskCamera,
    energy_band: tuple[Optional[float], Optional[float]],
    vignetting: bool | Callable[[CodedMaskCamera, NDArray, float, float], NDArray],
    psfy: bool | Callable[[CodedMaskCamera, NDArray], NDArray],
    camID: str = 'cam1a',
    psf_crp_xyoff: tuple[int, int] = (0, 0),
    log_progress: bool = True,
    src_fitter_kws: Optional[dict[str, Any]] = None,
    phs_corr: Optional[dict[str, Any]] = None,
) -> None:
    """
    Runs end-to-end geometric benchmarking for a single camera configuration.

    Loads the simulated source catalogue and photon event list for `camID` within
    `energy_band`, fits catalogued sources and saves output log as a CSV file.

    Args:
        in_out_fpaths (tuple[str, str]):
            Tuple `(simpath, outpath)` pointing to data and output directories.
        camera (CodedMaskCamera):
            Coded-mask camera model defining geometry and binning.
        energy_band (tuple[Optional[float], Optional[float]]):
            `(E_min, E_max)` energy selection bounds in keV.
        vignetting (bool | Callable[[CodedMaskCamera, NDArray, float, float], NDArray]):
            Enables/disables vignetting or supplies a custom vignetting model
            passed to `bloodmoon.optim.model_sky`.
        psfy (bool | Callable[[CodedMaskCamera, NDArray], NDArray]):
            Enables/disables detector spatial resolution modeling or supplies a
            custom PSF blurring callable. When truthy, loads `*reconstructed*.fits`;
            otherwise loads `*detected*.fits`.
        camID (str = `'cam1a'`):
            Analysed LEM-X camera identifier.
        psf_crp_xyoff (tuple[int, int] = (0, 0)):
            `(x_off, y_off)` pixel padding around the nominal PSF crop box.
        log_progress (bool = True):
            Whether to show a per-source `tqdm` progress bar.
        src_fitter_kws (Optional[dict[str, Any]] = None):
            Optional extra keyword arguments forwarded to `fitter`
            (e.g., `cam_coding_power`, `abs_sigma`, `use_cached`, `verbose`).
        phs_corr (Optional[dict[str, Any]] = None):
            Optional keyword arguments forwarded to `bloodmoon.mask.count`
            (e.g., mask-SDDplane relative rotation corrections).

    Returns:
        None. Writes `<simname>_<dataset>_<Emin>-<Emax>keV_upx<X>upy<Y>.csv` to `outpath`.
    """
    simpath, outpath = map(Path, in_out_fpaths)
    E_min, E_max = energy_band
    dataset = 'reconstructed' if psfy else 'detected'

    fitter_kws = dict(
        camera=camera,
        vignetting=vignetting, 
        psfy=psfy,
        psf_crp_xyoff=psf_crp_xyoff,
        **(src_fitter_kws or {}),
    )
    src_fitter = partial(fitter, **fitter_kws)

    ctg = ds.get_catalogue(check_and_pick(simpath, f'{camID}/*sources*.fits'))
    sdl = ds.get_data(check_and_pick(simpath, f'{camID}/*{dataset}*.fits'), E_min=E_min, E_max=E_max)

    src_dmap = fit_src_in_skygrid(
        camera=camera,
        sdl=sdl,
        ctg=ctg,
        src_fitter=src_fitter,
        log_progress=log_progress,
        **(phs_corr or {}),
    )
    src_df = srcdmap_to_df(src_dmap)

    upx, upy = camera.upscale_f
    out_fname = f'{simpath.name}_{dataset}_{E_min or 2.0}-{E_max or 50.0}keV_upx{upx}upy{upy}.csv'
    outpath.mkdir(parents=True, exist_ok=True)
    save_to_csv(src_df, outpath / out_fname)

    return


# end