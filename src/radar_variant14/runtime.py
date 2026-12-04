"""Настройка графиков и вывод текстового отчета."""
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import OUT_DIR

T_START = time.time()
LOG = []
warnings.filterwarnings("ignore", message="Mean of empty slice")
plt.rcParams.update({"font.size": 10, "figure.dpi": 130, "axes.grid": True,
                     "grid.alpha": 0.3})


def log(message=""):
    print(message, flush=True)
    LOG.append(str(message))


def savefig(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    log(f"   [??????? ????????: {name}]")
