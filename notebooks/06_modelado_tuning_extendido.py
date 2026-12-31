import sys, time, numpy as np, polars as pl
from joblib import Parallel, delayed
import importlib
_t = importlib.import_module("05_modelado_tuning")
FEATURES, FOLDS, un_fold, evaluar = _t.FEATURES, _t.FOLDS, _t.un_fold, _t.evaluar
conj = "saldos_previos_sin_vaciado"; cols = FEATURES[conj]
g = pl.read_parquet("data/gold/features.parquet")
d = {s: g.filter(pl.col("split") == s) for s in ["train", "valid", "test"]}
tr = d["train"]; st, y = tr["step"].to_numpy(), tr["isFraud"].to_numpy()
X = tr.select(cols).to_numpy().astype("float64")
grid = [(16, 50), (20, 50), (12, 20), (16, 20), (20, 20), (12, 10), (16, 10)]
t0 = time.time()
res = np.array(Parallel(n_jobs=4)(delayed(un_fold)("arbol", cols, p, f, st, X, y)
               for p in grid for f in range(3))).reshape(len(grid), 3)
for p, r in zip(grid, res):
    print(p, round(float(r.mean()), 4), [round(float(v), 4) for v in r], flush=True)
print(f"({time.time()-t0:.0f}s)")
