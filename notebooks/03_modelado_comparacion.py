"""Comparación: {regresión logística, árbol} x {sin_saldos, con_saldos_previos}.

Entra: data/gold/features.parquet (lo genera `python -m fraud_detection.run_pipeline gold`).
Sale:  tabla impresa + resultados_comparacion.csv.

Reglas que respeta:
  - Todo se ajusta SOLO con train (imputación, escalado, modelo).
  - El umbral se elige SOLO en valid. Test se mira una vez.
  - Se reporta recall a presupuesto fijo (top 1 % de filas) porque la tasa de
    fraude cambia entre splits y un umbral fijo no se traslada bien.
Se puede correr de a celdas en VS Code (# %%) o completo con `python comparacion_modelos.py`.
"""

# %% Imports y datos
import numpy as np
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    from fraud_detection.schemas import FEATURE_SETS
except ImportError:  # por si se corre fuera del repo
    FEATURE_SETS = {
        "sin_saldos": ["amount", "is_transfer", "hour_of_day", "dest_prev_tx", "dest_is_new"],
        "con_saldos_previos": [
            "amount", "is_transfer", "hour_of_day", "dest_prev_tx", "dest_is_new",
            "oldbalanceOrg", "oldbalanceDest", "ratio_amount_oldOrg",
            "is_emptying_account", "orig_balance_zero", "dest_balance_zero",
        ],
    }

# Variante de control: con_saldos_previos SIN las señales de "cuenta vaciada".
# En PaySim todo fraude vacía la cuenta de origen (monto == saldo previo) y ninguna
# transacción legítima lo hace; con esa señal el modelo "resuelve" el dataset (AUC-PR ~ 1.0).
# Es un artefacto del simulador, no un patrón que se vaya a repetir en la realidad.
FEATURE_SETS["saldos_previos_sin_vaciado"] = [
    c for c in FEATURE_SETS["con_saldos_previos"]
    if c not in ("is_emptying_account", "ratio_amount_oldOrg")
]

TARGET = "isFraud"
BASELINE = "isFlaggedFraud"
PRESUPUESTO = 0.01  # revisar como máximo el 1 % de las filas con mayor score
SEED = 42

gold = pl.read_parquet("data/gold/features.parquet")
partes = {s: gold.filter(pl.col("split") == s) for s in ["train", "valid", "test"]}
y = {s: d[TARGET].to_numpy() for s, d in partes.items()}
print({s: (d.height, int(y[s].sum())) for s, d in partes.items()})

# %% Preprocesamiento (el árbol no necesita escalar; la logística sí)
ASIMETRICAS = ["amount", "dest_prev_tx", "oldbalanceOrg", "oldbalanceDest", "ratio_amount_oldOrg"]


def con_log1p(x):
    return np.log1p(np.clip(x, 0, None))


def hora_circular(x):
    ang = 2 * np.pi * x / 24
    return np.hstack([np.sin(ang), np.cos(ang)])


def preproceso_logistica(cols):
    log_cols = [c for c in cols if c in ASIMETRICAS]
    hora = ["hour_of_day"] if "hour_of_day" in cols else []
    resto = [c for c in cols if c not in log_cols + hora]
    ix = {c: i for i, c in enumerate(cols)}  # posiciones (la entrada es un array)
    log_cols, hora, resto = [[ix[c] for c in g] for g in (log_cols, hora, resto)]
    pasos = []
    if log_cols:
        pasos.append((
            "log", Pipeline([
                ("imp", SimpleImputer(strategy="median")),  # ratio nulo si oldbalanceOrg == 0
                ("log", FunctionTransformer(con_log1p)),
                ("sc", StandardScaler()),
            ]), log_cols,
        ))
    if hora:
        pasos.append(("hora", FunctionTransformer(hora_circular), hora))
    if resto:
        pasos.append(("resto", "passthrough", resto))
    return ColumnTransformer(pasos)


def modelo(nombre, cols):
    if nombre == "logistica":
        return Pipeline([
            ("pre", preproceso_logistica(cols)),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=500, random_state=SEED)),
        ])
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=200, class_weight="balanced", random_state=SEED)),
    ])


# %% Métricas
def umbral_en_valid(y_valid, score_valid):
    """Umbral que maximiza F1 en valid (elegir acá y nunca en test)."""
    p, r, t = precision_recall_curve(y_valid, score_valid)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[int(np.argmax(f1))])


def recall_precision(y_true, marcadas):
    vp = int(((marcadas == 1) & (y_true == 1)).sum())
    return vp / max(int(y_true.sum()), 1), vp / max(int(marcadas.sum()), 1)


def recall_a_presupuesto(y_true, score, frac=PRESUPUESTO):
    k = max(int(len(score) * frac), 1)
    top = np.argsort(-score)[:k]
    return float(y_true[top].sum() / max(int(y_true.sum()), 1))


# %% Entrenar y evaluar
filas = []
for conjunto, cols in FEATURE_SETS.items():
    X = {s: d.select(cols).to_numpy().astype("float64") for s, d in partes.items()}
    for nombre in ["logistica", "arbol"]:
        m = modelo(nombre, cols).fit(X["train"], y["train"])
        sc = {s: m.predict_proba(X[s])[:, 1] for s in ["valid", "test"]}
        umbral = umbral_en_valid(y["valid"], sc["valid"])
        for s in ["valid", "test"]:
            marcadas = (sc[s] >= umbral).astype(int)
            rec, prec = recall_precision(y[s], marcadas)
            filas.append({
                "features": conjunto, "modelo": nombre, "split": s,
                "AUC_PR": round(average_precision_score(y[s], sc[s]), 4),
                "AUC_ROC": round(roc_auc_score(y[s], sc[s]), 4),
                "umbral(valid)": round(umbral, 4),
                "recall": round(rec, 4), "precision": round(prec, 4),
                f"recall@top{int(PRESUPUESTO*100)}%": round(recall_a_presupuesto(y[s], sc[s]), 4),
            })

# Línea de base: la regla del simulador (isFlaggedFraud)
for s in ["valid", "test"]:
    rec, prec = recall_precision(y[s], partes[s][BASELINE].to_numpy())
    filas.append({"features": "-", "modelo": "regla_simulador", "split": s,
                  "recall": round(rec, 4), "precision": round(prec, 4)})

res = pl.DataFrame(filas, infer_schema_length=None)
with pl.Config(tbl_rows=40, tbl_cols=12, tbl_width_chars=200):
    print(res)
res.write_csv("resultados_comparacion.csv")
