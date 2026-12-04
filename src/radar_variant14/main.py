"""Выполнение расчетов и сохранение результатов."""

import os
import time

import numpy as np

from .config import (
    OUT_DIR,
    SEED,
)

from .runtime import (
    LOG,
    T_START,
    log,
)

from .reports import (
    calc_report,
    checks_report,
)

from .experiments import (
    base_model,
    modernization,
    n_experiment,
    pd_experiment,
    two_targets_experiment,
)

from .tracking import (
    tracking,
)

def main():
    rng = np.random.default_rng(SEED)
    calc_report()
    checks_report()
    base_model(rng)
    pd_experiment(rng)
    n_experiment(rng)
    two_targets_experiment(rng)
    modernization(rng)
    tracking(rng)
    log(f"Готово за {time.time()-T_START:.0f} с. Рисунки и results.txt: {OUT_DIR}")
    with open(os.path.join(OUT_DIR, "results.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG))
