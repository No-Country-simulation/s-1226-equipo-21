"""Ajuste de hiperparámetros con validación cruzada TEMPORAL dentro de train.

Folds de ventana creciente sobre `step` (train = steps 1-323):
  fold 1: entrena 1-80   -> valida 81-161
  fold 2: entrena 1-161  -> valida 162-242
  fold 3: entrena 1-242  -> valida 243-323
Se elige por AUC-PR promedio de los 3 folds. Valid y test NO se usan para elegir
hiperparámetros: solo para informar el resultado final (umbral elegido en valid).

Entra: data/gold/features.parquet.  Sale: tuning_resultados.csv y tuning_final.csv.
"""
import itertools
import sys
import time

import numpy as np
import polars as pl
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
FEATURES = {
    "sin_saldos": ["amount", "is_transfer", "hour_of_day", "dest_prev_tx", "dest_is_new"],
    "saldos_previos_sin_vaciado": [
        "amount", "is_transfer", "hour_of_day", "dest_prev_tx", "dest_is_new",
        "oldbalanceOrg", "oldbalanceDest", "orig_balance_zero", "dest_balance_zero"],
}
GRID_ARBOL = list(itertools.product([6, 8, 10, 12], [50, 200, 500]))   # (max_depth, min_samples_leaf)
GRID_LOG = [0.01, 0.1, 1.0, 10.0]                                      # C
INICIAL = {"arbol": (6, 200), "logistica": 1.0}
FOLDS = [(80, 161), (161, 242), (242, 323)]  # (fin de train, fin de validación) en step
ASIM = ["amount", "dest_prev_tx", "oldbalanceOrg", "oldbalanceDest", "ratio_amount_oldOrg"]


def log1p_(x):
    return np.log1p(np.clip(x, 0, None))


def hora_(x):
    a = 2 * np.pi * x / 24
    return np.hstack([np.sin(a), np.cos(a)])


def construir(nombre, cols, params):
    if nombre == "arbol":
        d, leaf = params
        return Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("clf", DecisionTreeClassifier(max_depth=d, min_samples_leaf=leaf,
                                                        class_weight="balanced", random_state=SEED))])
    ix = {c: i for i, c in enumerate(cols)}
    lg = [ix[c] for c in cols if c in ASIM]
    hr = [ix[c] for c in cols if c == "hour_of_day"]
    rs = [ix[c] for c in cols if c not in ASIM and c != "hour_of_day"]
    pasos = []
    if lg:
        pasos.append(("log", Pipeline([("imp", SimpleImputer(strategy="median")),
                                       ("l", FunctionTransformer(log1p_)),
                                       ("sc", StandardScaler())]), lg))
    if hr:
        pasos.append(("h", FunctionTransformer(hora_), hr))
    if rs:
        pasos.append(("r", "passthrough", rs))
    return Pipeline([("pre", ColumnTransformer(pasos)),
                     ("clf", LogisticRegression(C=params, class_weight="balanced",
                                                max_iter=500, random_state=SEED))])


def un_fold(nombre, cols, params, fold, steps, X, y):
    fin_tr, fin_va = FOLDS[fold]
    tr, va = steps <= fin_tr, (steps > fin_tr) & (steps <= fin_va)
    m = construir(nombre, cols, params).fit(X[tr], y[tr])
    return average_precision_score(y[va], m.predict_proba(X[va])[:, 1])


def f1_umbral(yv, sv):
    p, r, t = precision_recall_curve(yv, sv)
    return float(t[int(np.argmax(2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)))])


def rec_prec(y_, pred):
    vp = int(((pred == 1) & (y_ == 1)).sum())
    return vp / max(int(y_.sum()), 1), vp / max(int(pred.sum()), 1)


def top1(y_, s, frac=0.01):
    k = max(int(len(s) * frac), 1)
    return float(y_[np.argsort(-s)[:k]].sum() / max(int(y_.sum()), 1))


def evaluar(nombre, cols, params, d):
    X = {s: d[s].select(cols).to_numpy().astype("float64") for s in ["train", "valid", "test"]}
    y = {s: d[s]["isFraud"].to_numpy() for s in ["train", "valid", "test"]}
    m = construir(nombre, cols, params).fit(X["train"], y["train"])
    sv, st = m.predict_proba(X["valid"])[:, 1], m.predict_proba(X["test"])[:, 1]
    u = f1_umbral(y["valid"], sv)
    out = {}
    for s, sc in [("valid", sv), ("test", st)]:
        r, p = rec_prec(y[s], (sc >= u).astype(int))
        out[s] = dict(AUC_PR=round(average_precision_score(y[s], sc), 4),
                      AUC_ROC=round(roc_auc_score(y[s], sc), 4),
                      recall=round(r, 4), precision=round(p, 4), recall_top1=round(top1(y[s], sc), 4))
    return out


if __name__ == "__main__":
    g = pl.read_parquet("data/gold/features.parquet")
    d = {s: g.filter(pl.col("split") == s) for s in ["train", "valid", "test"]}
    tr = d["train"]
    steps, ytr = tr["step"].to_numpy(), tr["isFraud"].to_numpy()
    filas_cv, filas_fin = [], []
    # Uso: python tuning_hiperparametros.py [conjunto] [modelo]  (sin argumentos: todo)
    sel_conj = sys.argv[1] if len(sys.argv) > 1 else None
    sel_mod = sys.argv[2] if len(sys.argv) > 2 else None
    for conj, cols in FEATURES.items():
        if sel_conj and conj != sel_conj:
            continue
        Xtr = tr.select(cols).to_numpy().astype("float64")
        for nombre, grid in [("arbol", GRID_ARBOL), ("logistica", GRID_LOG)]:
            if sel_mod and nombre != sel_mod:
                continue
            t0 = time.time()
            res = Parallel(n_jobs=3)(
                delayed(un_fold)(nombre, cols, p, f, steps, Xtr, ytr)
                for p in grid for f in range(len(FOLDS)))
            res = np.array(res).reshape(len(grid), len(FOLDS))
            for p, r in zip(grid, res):
                filas_cv.append({"features": conj, "modelo": nombre, "params": str(p),
                                 "AUC_PR_cv": round(float(r.mean()), 4),
                                 "folds": str([round(float(v), 4) for v in r])})
            mejor = grid[int(np.argmax(res.mean(axis=1)))]
            print(f"[{conj}/{nombre}] mejor={mejor} cv={res.mean(axis=1).max():.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
            for etiqueta, p in [("inicial", INICIAL[nombre]), ("ajustado", mejor)]:
                o = evaluar(nombre, cols, p, d)
                for s in ["valid", "test"]:
                    filas_fin.append({"features": conj, "modelo": nombre, "version": etiqueta,
                                      "params": str(p), "split": s, **o[s]})
    sufijo = "_".join(a for a in [sel_conj, sel_mod] if a)
    sufijo = f"_{sufijo}" if sufijo else ""
    pl.DataFrame(filas_cv, infer_schema_length=None).write_csv(f"tuning_resultados{sufijo}.csv")
    fin = pl.DataFrame(filas_fin, infer_schema_length=None)
    fin.write_csv(f"tuning_final{sufijo}.csv")
    with pl.Config(tbl_rows=60, tbl_cols=12, tbl_width_chars=220):
        print(fin.filter(pl.col("split") == "test"))
    print("LISTO", flush=True)
