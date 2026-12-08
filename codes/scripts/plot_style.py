"""Figure style shared by the figure scripts (from the setup and style cells of the project's figure notebook).
Figures are written to <repo>/figures."""
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA = REPO/'data'/'tables'
OUT = REPO/'figures'
OUT.mkdir(exist_ok=True)
SAVE_DPI = 200

plt.rcParams.update(mpl.rcParamsDefault)
plt.rcParams['text.usetex'] = False
plt.rcParams['mathtext.rm'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['font.family'] = 'serif'
BLUE, ORANGE, AQUA, VIOLET, GOLD, ROSE = '#2a78d6', '#eb6834', '#1baf7a', '#7b5cd6', '#c99a06', '#d6457a'
INK, INK2, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df', '#fcfcfb'
plt.rcParams.update({
    'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
    'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'font.size': 11, 'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'lines.linewidth': 2,
})


def read(path, numeric=False):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    return [{k: float(v) for k, v in r.items()} for r in rows] if numeric else rows


def save(fig, name):
    fig.savefig(OUT/name, dpi=SAVE_DPI, bbox_inches='tight')
    print('saved', OUT/name)
