"""
Script for sky-field spectroscopy reconstruction performed with IROS.
"""

from pathlib import Path
from functools import lru_cache, partial
from typing import Any, Callable, NamedTuple, Optional

import numpy as np
from numpy.typing import NDArray
from astropy.io.fits import FITS_rec
from scipy.optimize import least_squares
from tqdm import tqdm

from bloodmoon.coords import pos2shift
from bloodmoon.mask import CodedMaskCamera, codedmask
from bloodmoon.mask import count, variance
from bloodmoon.io import simulation_files
from bloodmoon.optim import model_sky
from bloodmoon.types import CoordEquatorial
import darksun as ds
from darksun.analyze import catalogue_comparison
from darksun.data import Log, DataLoader, CatalogueLoader
from darksun.types import Source

from IROSrec.iros.optim import iros_singleCAM
from IROSrec.iros.procedure import run_IROS


#  ------   energy band schedulers   ------

type EnergyRange = tuple[float, float]
type EnergySchedule = dict[int, EnergyRange]

def build_eband_scheduler(emin: float, emax: float, ebins: float) -> EnergySchedule:
    """Defines a linear schedule for the energy bands to analyse."""
    if (emin > emax) or (emax - emin < ebins):
        raise ValueError('Invalid energy band boundary values.')
     
    nruns = int((emax - emin) / ebins)
    schedule = {run: (float(emin), float(emin + run * ebins)) for run in range(1, nruns + 1)}
    return schedule

def build_eband_custom_scheduler(e_start: float, ebins: float | tuple[float, ...]) -> EnergySchedule:
    """Defines a custom energy bands schedule with given `ebins` size, from `e_start`."""
    ebins_ = (ebins,) if isinstance(ebins, (int, float)) else ebins
    schedule = {
        run: (float(e_start), float(e_start + cumbin)) for run, cumbin in enumerate(np.cumsum(ebins_), start=1)
    }
    return schedule


# ------   photon list operations   ------

# NOTE: from `camgeom`
def get_source_coords(sourceID: str, catalogue: CatalogueLoader) -> CoordEquatorial:
    """Extracts the source RA/Dec coords from catalogue."""
    data = ds.benchmarking.source_catalogue_data(sourceID, catalogue.DLdata)
    return CoordEquatorial(data['RA'], data['DEC'])

def select_eband_phs(photons: FITS_rec, eband: EnergyRange) -> FITS_rec:
    """Filters the input photon list in the given energy band."""
    E_min, E_max = eband
    return ds.filter_data(photons, E_min=E_min, E_max=E_max, coords=None)


# ------   config source optimiser for IROS   ------

# NOTE: from `camgeom`, adapted for IROS and (maybe) closer to actual final version
class OptResult(NamedTuple):
    """
    Optimisation results.

    Attributes:
        params (NDArray): Optimised parameters array.
        covar (NDArray): Optimised parameters covariance matrix.
        chi2 (float): Reduced fit chi-square factor.
        status (int): Fit out status.
    """
    params: NDArray
    covar: NDArray
    chi2: float
    status: int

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

def config_fitter(
    camera: CodedMaskCamera,
    vignetting: bool | Callable[[CodedMaskCamera, NDArray, float, float], NDArray],
    psfy: bool | Callable[[CodedMaskCamera, NDArray], NDArray],
    weights: Optional[NDArray] = None,
    psf_crp_xyoff: tuple[int, int] = (0, 0),
    cam_coding_power: float = 0.85,
    abs_sigma: bool = False,
    use_cached: bool = True,
    verbose: bool = False,
) -> Callable[[tuple[int, int], NDArray, NDArray], Source]:
    """
    Configures IROS source parameters' fitter.
    """
    def optimiser(
        arg_sky: tuple[int, int],
        skymap: NDArray,
    ) -> OptResult:
        """Performs the optimisation of the source candidate params."""
        # process source PSF (crop + flattening for optimised fit performance)
        rows, cols = ds.crop_source_psf(camera, arg_sky, *psf_crp_xyoff)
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

    def fitter(
        arg_sky: tuple[int, int],
        skymap: NDArray,
        snrmap: NDArray,
    ) -> Source:
        """Performs single point-like source PSF and parameters fit procedure."""
        try:
            result: OptResult = optimiser(
                arg_sky=arg_sky,
                skymap=skymap,
            )
        except Exception as e:
            raise RuntimeError(f"Optimization failed: {str(e)}") from e
        
        snr = float(snrmap[*arg_sky])
        return Source(*result.params, snr)
    
    return fitter


# ------   define operations for IROS runs   ------

def perform_IROS(
    camera: CodedMaskCamera,
    detector: NDArray,
    max_iterations: int,
    camID: str | None = None,
    **iros_kwargs,
) -> Log:
    """Runs the IROS procedure and stores optimised sources params."""
    loop = iros_singleCAM(camera, detector, max_iterations, **iros_kwargs)
    log, _ = run_IROS(camera, loop, camID)
    return log

def run_IROS_spectr_rec(
    camera: CodedMaskCamera,
    sdl: DataLoader,
    schedule: EnergySchedule,
    catalogue: CatalogueLoader,
    max_iterations: int,
    screening: bool = True,
    save_to: str | None = None,
    src_fitter_kws: Optional[dict[str, Any]] = None,
    **iros_kwargs,
) -> dict[EnergyRange, Log]:
    """Performs the spectroscopic IROS reconstruction in the specified energy bands."""
    out: dict[EnergyRange, Log] = {}

    fitter_factory = dict(
        camera=camera,
        vignetting=iros_kwargs.get('vignetting', True), 
        psfy=iros_kwargs.get('psfy', True),
        **(src_fitter_kws or {}),
    )
    src_fitter_setup = partial(config_fitter, **fitter_factory)

    rec_loop = tqdm(list(schedule.items()))
    for runID, eband in rec_loop:
        rec_loop.set_description(f'Run {runID} | {eband} keV')

        phs = select_eband_phs(sdl.DLdata, eband)
        detector, _ = count(camera, phs)
        varmap = variance(camera, detector)

        src_fitter = src_fitter_setup(weights=np.sqrt(np.clip(varmap, a_min=1.0, a_max=None)))
        log = perform_IROS(
            camera, detector, max_iterations, varmap=varmap, fitter=src_fitter, **iros_kwargs
        )
        log = catalogue_comparison(log, catalogue, sdl, camera, screening=screening)

        out[eband] = log

    if save_to is not None:
        ds.handle.save_pickle(out, save_to)

    return out


"""
                ⣿⣿⣿⠟⠛⠛⠻⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⡟⢋⣩⣉⢻⣿
                ⣿⣿⣿⠀⣿⣶⣕⣈⠹⠿⠿⠿⠿⠟⠛⣛⢋⣰⠣⣿⣿⠀⣿⣿
                ⣿⣿⣿⡀⣿⣿⣿⣧⢻⣿⣶⣷⣿⣿⣿⣿⣿⣿⠿⠶⡝⠀⣿⣿
                ⣿⣿⣿⣷⠘⣿⣿⣿⢏⣿⣿⣋⣀⣈⣻⣿⣿⣷⣤⣤⣿⡐⢿⣿
                ⣿⣿⣿⣿⣆⢩⣝⣫⣾⣿⣿⣿⣿⡟⠿⠿⠦⠀⠸⠿⣻⣿⡄⢻
                ⣿⣿⣿⣿⣿⡄⢻⣿⣿⣿⣿⣿⣿⣿⣿⣶⣶⣾⣿⣿⣿⣿⠇⣼
                ⣿⣿⣿⣿⣿⣿⡄⢿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⡟⣰⣿
                ⣿⣿⣿⣿⣿⣿⠇⣼⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⢀⣿⣿
                ⣿⣿⣿⣿⣿⠏⢰⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⢸⣿⣿
                ⣿⣿⣿⣿⠟⣰⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⠀⣿⣿
                ⣿⣿⣿⠋⣴⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⡄⣿⣿
                ⣿⣿⠋⣼⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⡇⢸⣿
                ⣿⠏⣼⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿ ⢸
"""


def run(
    maskfile: str,
    data_dpath: str,
    camID: str,
    dataset: str,
    schedule: EnergySchedule,
    max_iterations: int,
    save_to: str,
    cmc_kws: Optional[dict] = None,
    sdl_kws: Optional[dict] = None,
    src_fitter_kws: Optional[dict] = None,
    iros_kws: Optional[dict] = None,
    procedure_kws: Optional[dict] = None,
) -> None:

    if Path(save_to).is_file():
        raise FileExistsError('IROS spectra reconstruction already performed!')

    wfm: CodedMaskCamera = codedmask(maskfile, **(cmc_kws or {}))

    filepaths: dict[str, dict[str, Path]] = simulation_files(data_dpath)
    ctg: CatalogueLoader = ds.get_catalogue(filepaths[camID]['sources'])

    retain = ['gx5-1', 'gx349+2', 'gx17+2']
    exc_crds = [
        get_source_coords(srcID, ctg) for srcID in np.unique(ctg.DLdata['ID']) if srcID not in retain
    ]

    sdl: DataLoader = ds.get_data(filepaths[camID][dataset], coords=exc_crds, **(sdl_kws or {}))

    run_kws = {
        **(procedure_kws or {}),
        **(iros_kws or {}),
    }
    _ = run_IROS_spectr_rec(
        camera=wfm,
        sdl=sdl,
        schedule=schedule,
        catalogue=ctg,
        max_iterations=max_iterations,
        save_to=save_to,
        src_fitter_kws=src_fitter_kws,
        **run_kws,
    )
    return
    

if __name__ == '__main__':

    # BASE_PATH: str = "/mnt/dbb8f47e-da06-47bf-8ef5-038092af70f7/Edos_Magnificent_Manor/PhD_AASS/Coding/IROS_Data"
    # SIM_PATH: str = f"{BASE_PATH}/Simulations"
    # OUT_RESULTS_PATH: str = '/mnt/dbb8f47e-da06-47bf-8ef5-038092af70f7/Edos_Magnificent_Manor/PhD_AASS/IROS_paper'

    BASE_PATH: str = "/mnt/d/PhD_AASS/Coding/Images_fits"
    SIM_PATH = OUT_RESULTS_PATH = BASE_PATH


    # MASK_FITS: str = "mask_NTHT_20260129_CORRECTED.fits"
    MASK_FITS: str = "mask_NTHT_20250725.fits"
    UPS_FINE, UPS_COARSE = 2, 1
    HIDE_BULK_ELS_Y: float = 1.5   # [mm]

    SKYFIELD: str = "GalacticCentre"
    DATA_FITS: str = "galctr_rxte-sax_mask_050_1040x17_2-50keV_1ks_mask25"

    ID_CAMERA: str = 'cam1a'
    DATASET: str = 'detected'

    MAX_ITERS: int = 3


    # NOTE: tmp ------------------------------------------------------------
    SAVE_TO: str = "3src_spectr_rec_wIROS_detected_1ks_2-10keV_mask25"

    emax = 10.0
    erange = np.arange(2.0, 50.0, 0.5)
    schedule = [(float(e), 50.0) for e in erange if e <= emax]
    schedule = {runID: eband for runID, eband in enumerate(schedule, start=1)}
    sdl_kws = {}

    # SAVE_TO: str = "SCOX1_spectr_rec_wIROS_detected_1ks_2-20keV_mask25"
    # schedule: EnergySchedule = build_eband_scheduler(2, 20.0, 0.5)
    # sdl_kws = dict(E_min=2, E_max=20.0)
    # NOTE: tmp ------------------------------------------------------------

    cmc_kws = dict(
        upscale_x=UPS_FINE, upscale_y=UPS_COARSE, hide_bulk_els_y=HIDE_BULK_ELS_Y
    )
    # sdl_kws = dict(E_min=EMIN, E_max=EMAX, coords=None)

    src_fitter_kws = dict(psf_crp_xyoff=(2 + UPS_FINE, 5 * UPS_COARSE), verbose=True)
    iros_kws = dict(vignetting=True, psfy=DATASET=='reconstructed')

    procedure_kws = dict(screening=True)
    run(
        maskfile=f"{SIM_PATH}/{MASK_FITS}",
        data_dpath=f"{SIM_PATH}/{SKYFIELD}/{DATA_FITS}",
        camID=ID_CAMERA,
        dataset=DATASET,
        schedule=schedule,
        max_iterations=MAX_ITERS,
        save_to=f"{OUT_RESULTS_PATH}/{SAVE_TO}.pickle",
        cmc_kws=cmc_kws,
        sdl_kws=sdl_kws,
        src_fitter_kws=src_fitter_kws,
        iros_kws=iros_kws,
        procedure_kws=procedure_kws,
    )


# end