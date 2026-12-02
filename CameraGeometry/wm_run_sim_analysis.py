"""
Script for the analysis of WISEMAN simulation concerning LEM-X camera geometry.
"""

import os

# avoid BLAS / OpenMP thread oversubscription from scipy
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(var, "1")

from pathlib import Path
from functools import lru_cache, partial
import multiprocessing
from typing import Any, Callable, Optional

import numpy as np
from numpy.typing import NDArray
from tqdm import tqdm
from scipy.ndimage import gaussian_filter
from scipy.signal import convolve

from bloodmoon.mask import CodedMaskCamera, codedmask
from camgeom.opers import select_sims
from camgeom.simstudy import analyse_camgeom

# ------   helpers ------

_WORKER_STATE_DMAP: dict[str, Any] = {}

def _init_worker_objs(
    camera_factory: Callable[[], CodedMaskCamera],
    energy_band: tuple[Optional[float], Optional[float]],
    vignetting: bool | Callable[[CodedMaskCamera, NDArray, float, float], NDArray],
    psfy: bool | Callable[[CodedMaskCamera, NDArray], NDArray],
    log_progress: bool,
    kwargs: dict[str, Any],
) -> None:
    _WORKER_STATE_DMAP['camera'] = camera_factory()
    _WORKER_STATE_DMAP['energy_band'] = energy_band
    _WORKER_STATE_DMAP['vignetting'] = vignetting
    _WORKER_STATE_DMAP['psfy'] = psfy
    _WORKER_STATE_DMAP['log_progress'] = log_progress
    _WORKER_STATE_DMAP['kwargs'] = kwargs
    return


# ------   analysis   ------

def single_run_analyser(in_out_fpaths: tuple[str, str]) -> None:
    """Runs single analysis for LEM-X camera geometry."""
    analyse_camgeom(
        in_out_fpaths=in_out_fpaths,
        camera=_WORKER_STATE_DMAP['camera'],
        energy_band=_WORKER_STATE_DMAP['energy_band'],
        vignetting=_WORKER_STATE_DMAP['vignetting'],
        psfy=_WORKER_STATE_DMAP['psfy'],
        log_progress=_WORKER_STATE_DMAP['log_progress'],
        **_WORKER_STATE_DMAP['kwargs'],
    )
    return

def analyse_geomsims(
    sims: list[tuple[str, str]],
    energy_band: tuple[Optional[float], Optional[float]],
    camera_factory: Callable[[], CodedMaskCamera],
    vignetting: bool | Callable[[CodedMaskCamera, NDArray, float, float], NDArray] = True,
    psfy: bool | Callable[[CodedMaskCamera, NDArray], NDArray] = True,
    log_progress: bool = True,
    n_workers: int = 4,
    **kwargs,
) -> None:
    """
    Runs LEM-X coded-mask camera performance analysis given the
    list of data and target output CSV database directory paths.
    """
    n_workers = (
        max(1, min(n_workers, multiprocessing.cpu_count() - 1))
        if len(sims) > 1 else 1
    )
    print(f'Starting analysis on {n_workers} core(s)...')

    if n_workers == 1:
        camera = camera_factory()
        for sim in tqdm(sims, desc='Camera Analysis'):
            analyse_camgeom(
                in_out_fpaths=sim,
                camera=camera,
                energy_band=energy_band,
                vignetting=vignetting,
                psfy=psfy,
                log_progress=log_progress,
                **kwargs,
            )
    else:
        ctx = multiprocessing.get_context('spawn')
        with ctx.Pool(
            processes=n_workers,
            initializer=_init_worker_objs,
            initargs=(camera_factory, energy_band, vignetting, psfy, log_progress, kwargs),
        ) as pool:
            list(
                tqdm(
                    pool.imap_unordered(single_run_analyser, sims),
                    total=len(sims),
                    desc='Camera Analysis',
                )
            )
    print('Analysis complete!')
    return


# ------   SDD spatial resolution kernel   ------

@lru_cache(maxsize=1)
def _psfy_kernel_cached(camera: CodedMaskCamera) -> NDArray:
    """Cached SDD resolution kernel."""
    gauss_kws = {"mode": 'constant', "cval": 0.0}
    alpha, beta, sigma = 0.28, 0.60, 0.1

    px_ydim = camera.specs.mask_deltay / camera.upscale_f.y
    slit_dim = camera.specs.slit_deltay
    x = np.linspace(-slit_dim, slit_dim, int(2 * slit_dim / px_ydim) + 1)

    modsec = 1.0 / np.cosh(np.abs(x / alpha) ** beta)
    psfy = gaussian_filter(modsec, sigma, **gauss_kws)
    psfy = psfy / np.sum(psfy)
    return psfy.reshape(len(x), -1)

def psfy_for_crab(camera: CodedMaskCamera, shadowgram: NDArray) -> NDArray:
    """Models SDD spatial resolution correction, calibrated for point-like Crab in [2, 50] keV."""
    kernel = _psfy_kernel_cached(camera)
    return convolve(shadowgram, kernel, mode="same")
    



if __name__ == '__main__':

    basepath: str = '/mnt/dbb8f47e-da06-47bf-8ef5-038092af70f7/Edos_Magnificent_Manor/PhD_AASS/Coding/IROS_Data'
    mask_fpath: str = f'{basepath}/Simulations/mask_NTHT_20260129_CORRECTED.fits'
    sims_parent: str = f'{basepath}/Simulations/CameraGeometry'
    sims_out: str = f'{basepath}/Outputs/OutCameraGeometry'

    # basepath: str = '/mnt/d/PhD_AASS/Coding/Images_fits'
    # mask_fpath: str = f'{basepath}/mask_NTHT_20260129_CORRECTED.fits'
    # sims_parent: str = f'{basepath}/CamGeom'
    # sims_out: str = f'{basepath}/OutputCamGeom'

    # - pars ----------------------------------------------------------------------------------------
    energy_band = (2.0, 50.0)     # [keV]

    UPS_FINE, UPS_COARSE = 5, 1
    hide_bulk_els_y = 1.5         # [mm] 

    # wfm: CodedMaskCamera = codedmask(mask_fpath, 5, 1, hide_bulk_els_y=1.5)
    get_wfm: Callable[[], CodedMaskCamera] = partial(
        codedmask, mask_fpath, UPS_FINE, UPS_COARSE, hide_bulk_els_y=hide_bulk_els_y
    )

    # - sim/output filepaths ------------------------------------------------------------------------
    sims: list[tuple[str, str]] = []

    # ---------   BASELINE   ---------
    # field = 'baseline'
    # simpaths = select_sims(f"{sims_parent}/{field}")
    # sims += [
    #     (p, Path(f"{sims_out}/{field}")) for p in simpaths
    # ]

    # ---------   MASK   ---------
    # - ROTATIONS
    # field = 'mask_rots/mask_y_rots'
    # simpaths = select_sims(f"{sims_parent}/{field}")
    # sims += [
    #     (p, Path(f"{sims_out}/{field}")) for p in simpaths
    # ]
    # field = 'mask_rots/mask_z_rots'
    # simpaths = select_sims(f"{sims_parent}/{field}")
    # sims += [
    #     (p, Path(f"{sims_out}/{field}")) for p in simpaths
    # ]

    # - PLATE WARPING
    # field = 'mask_warps/mask_y_warps'
    # simpaths = select_sims(f"{sims_parent}/{field}", pattern='*y_warps*')
    # sims += [
    #     (p, Path(f"{sims_out}/{field}")) for p in simpaths
    # ]

    # - PLATE DEFORMATIONS
    # field = 'mask_expans/mask_x_expans'
    # simpaths = select_sims(f"{sims_parent}/{field}")
    # sims += [
    #     (p, Path(f"{sims_out}/{field}")) for p in simpaths
    # ]


    # ---------   DETECTOR PLANE   ---------
    # - DEFORMATIONS
    # vals: list[float] = [25.0, 50.0, 75.0, 100.0]  # [micron]
    # for val in vals:
    #     field = f'sdd_plane_deforms/sdd_x_plane_deforms/x_plane_deforms_{val}micron'
    #     simpaths = select_sims(f"{sims_parent}/{field}")
    #     sims += [
    #         (p, Path(f"{sims_out}/{field}")) for p in simpaths
    #     ]

    # - IN-PLANE SDD ROTATIONS
    vals: list[float] = [1.0, 2.0, 3.0, 4.0]  # [arcmin]
    for val in vals:
        field = f'sdd_plane_inrots/sdd_z_plane_inrots/z_plane_inrots_{val}arcmin'
        simpaths = select_sims(f"{sims_parent}/{field}")
        sims += [
            (p, Path(f"{sims_out}/{field}")) for p in simpaths
        ]

    # print(len(sims), [p[-1].name for p in sims])
    # exit()

    # - analyse camera geometry sims ----------------------------------------------------------------
    analyse_geomsims(
        sims=sims,
        energy_band=energy_band,
        camera_factory=get_wfm,
        n_workers=4,
        #
        psfy=True,                                      # NOTE: seems to be better with std SDDres somehow .-.
        psf_crp_xyoff=(2 + UPS_FINE, 5 * UPS_COARSE),
        log_progress=False,
        src_fitter_kws=None,
        phs_corr=None,
    )

    # # - analyse camera geometry sims | mask-SDDplane Rots Corrections -------------------------------
    # wfm = get_wfm()
    # vals: list[float] = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]  # [arcmin]

    # sims_strp = [str(s[0].name) for s in sims]
    # loop = tqdm(enumerate(sims_strp), desc='CamGeom - RotCorrs')

    # for idx, s in loop:
    #     for val in vals:
    #         if str(val) in s:
    #             loop.set_description_str(f'R: {val} arcmin')
    #             c_angle = -val / 60 # [deg]
    #             phs_corr = dict(
    #                 rot_angle=(0.0, 0.0, c_angle),
    #                 offset_xy=(0.0, 0.0),
    #                 centre=(0.0, 0.0),
    #             )
    #             analyse_camgeom(
    #                 in_out_fpaths=sims[idx],
    #                 camera=wfm,
    #                 energy_band=energy_band,
    #                 vignetting=True,
    #                 psfy=False,
    #                 log_progress=True,
    #                 psf_crp_xyoff=(2 + UPS_FINE, 5 * UPS_COARSE),
    #                 phs_corr=phs_corr,
    #             )


# end