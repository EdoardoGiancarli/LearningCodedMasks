"""
Data visualisation.
"""

from typing import Any, Iterable, Optional, Sequence
import warnings
from pathlib import Path
import copy

import numpy as np
from numpy.typing import NDArray, ArrayLike
import matplotlib as mpl
from matplotlib.patches import Rectangle
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import matplotlib.pyplot as plt

from bloodmoon.coords import shift2angle
from bloodmoon.mask import CodedMaskCamera


__all__ = [
    ...,
]


RCPARAMS = {
    'font.family': 'sans-serif',
    'axes.formatter.limits': (-3, 3),
    'savefig.bbox': 'tight',
    'savefig.dpi': 350,
}
mpl.rcParams.update(RCPARAMS)


def make_fig(nrows: int = 1, ncols: int = 1, **kwargs) -> tuple[Figure, Axes | NDArray]:
    """Generates plt figure layout."""
    fig, axs = plt.subplots(nrows=nrows, ncols=ncols, **kwargs)
    axs = axs.ravel()
    return fig, axs

def config_labels(
    ax: Axes,
    title: str | None,
    xlabel: str | None,
    ylabel: str | None,
) -> None:
    """
    Configures labels and titles for the specified Axes.

    Args:
        ax (Axes): Plot Axes object to configure.
        title (str | None): Plot title.
        xlabel (str | None): Label for the x-axis.
        ylabel (str | None): Label for the y-axis.
    """
    ax.set_title(
        label=title or '', fontsize=PLOTPARAMS['title_fs'],
        pad=PLOTPARAMS['title_pad'], fontweight=PLOTPARAMS['label_fw'],
    )
    ax.set_xlabel(
        xlabel=xlabel or '', fontsize=PLOTPARAMS['label_fs'], fontweight=PLOTPARAMS['label_fw'],
    )
    ax.set_ylabel(
        ylabel=ylabel or '', fontsize=PLOTPARAMS['label_fs'], fontweight=PLOTPARAMS['label_fw'],
    )
    return

def set_fig_darkbkg(
    facecolor: str = '#120E16',
    txt_color: str = "#FFFFFF",
) -> None:
    """
    Configures figure facecolor for figures with dark bkg.
    """
    plt.style.use('dark_background')
    updated_rc = {
        'figure.facecolor': facecolor,
        'axes.facecolor': facecolor,
        'savefig.facecolor': facecolor,
    }
    mpl.rcParams.update(updated_rc)
    PLOTPARAMS['txt_color'] = txt_color
    return None

"""                               
                                             █████████████                     
                                        ███████  ░░░░  ███████                 
                                      ████       ░░░░       ████               
                                    ████░░     ░░░░░░░░     ░░████             
                                    ██  ░░░░░░░░░░░░░░░░░░░░░░  ██             
                                  ████    ░░░░░        ░░░░░    ████           
                                  ████    ░░░░░        ░░░░░    ████           
                                  ██      ░░░             ░░      ██           
                                  ██      ░░░             ░░      ██           
                                  ██    ░░░░░             ░░░░    ██           
                                  ██░░░░░░░░░░░        ░░░░░░░░░░░██           
                                  ██░░░░██████████████████████░░░░██           
                                  ████████     ██    ██     ████████           
                                  ████████     ██    ██     ████████           
                                    ████       ██    ██       ████             
                          ██████████████                      ██               
                       ███████      █████████████████████████████              
                       ███████      █████████████████████████████              
                       ███          █████████████████████████████████████     
                       ███          ██████    ██████   █████           ▒████   
                       ███████      ██████    ██████   █████    ██████   ▒███ 
                          ████      ██████    ██████   █████    ██████   ▒███ 
                          ████      ██████    ██████   █████    ██████   ▒███ 
                          ████      ██████    ██████   █████           ▒████
                          ████      ██████    ██████   █████    █████████
                    ██████████      ████████          ██████    ██████ 
                    ███                   ████████████████████████████            
                    ███                   ██████            
                    ████████████████████████████                        
"""




# end