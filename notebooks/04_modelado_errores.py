"""Análisis de errores del mejor modelo realista (árbol, saldos_previos_sin_vaciado).

Entra: data/gold/features.parquet.   Sale: tablas impresas + errores_test.csv.
Responde: ¿qué fraudes se escapan (FN)?, ¿qué legítimas se marcan de más (FP)?,
¿qué hace el árbol?, ¿en qué segmentos falla?
"""

# %% Entrenar el árbol y puntuar test
import numpy as np
import polars as pl
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

COLS = ["amount", "is_transfer", "hour_of_day", "dest_prev_tx", "dest_is_new",
        "oldbalanceOrg", "oldbalanceDest", "orig_balance_zero", "dest_balance_zero"]
g = pl.read_parquet("data/gold/features.parquet")
part = {s: g.filter(pl.col("split") == s) for s in ["train", "valid", "test"]}
X = {s: d.select(COLS).to_numpy().astype("float64") for s, d in part.items()}
y = {s: d["isFraud"].to_numpy() for s, d in part.items()}

m = Pipeline([("imp", SimpleImputer(strategy="median")),
              ("clf", DecisionTreeClassifier(max_depth=6, min_samples_leaf=200,
                                             class_weight="balanced", random_state=42))])
m.fit(X["train"], y["train"])
sv, st = m.predict_proba(X["valid"])[:, 1], m.predict_proba(X["test"])[:, 1]
p, r, t = precision_recall_curve(y["valid"], sv)
umbral = float(t[int(np.argmax(2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)))])
print(f"umbral (valid) = {umbral:.4f}")

test = part["test"].with_columns(pl.Series("score", st)).with_columns(
    (pl.col("score") >= umbral).cast(pl.Int8).alias("pred")
).with_columns(
    pl.when((pl.col("isFraud") == 1) & (pl.col("pred") == 1)).then(pl.lit("TP"))
    .when((pl.col("isFraud") == 1) & (pl.col("pred") == 0)).then(pl.lit("FN"))
    .when((pl.col("isFraud") == 0) & (pl.col("pred") == 1)).then(pl.lit("FP"))
    .otherwise(pl.lit("TN")).alias("resultado")
)
cfg = pl.Config(tbl_rows=40, tbl_cols=14, tbl_width_chars=220)

# %% A. Matriz de confusión y perfil de aciertos / errores
print("\n== A. Resultados en test ==")
with cfg:
    print(test.group_by("resultado").len().sort("resultado"))
    perfil = (test.filter(pl.col("resultado") != "TN").group_by("resultado").agg(
        pl.len().alias("n"),
        pl.col("amount").median().alias("monto_mediana"),
        pl.col("is_transfer").mean().round(3).alias("%transfer"),
        pl.col("dest_is_new").mean().round(3).alias("%dest_nuevo"),
        pl.col("dest_prev_tx").median().alias("dest_prev_mediana"),
        pl.col("dest_balance_zero").mean().round(3).alias("%saldoDest0"),
        pl.col("orig_balance_zero").mean().round(3).alias("%saldoOrig0"),
        pl.col("oldbalanceOrg").median().alias("saldoOrig_mediana"),
        pl.col("score").median().round(3).alias("score_mediana"),
    ).sort("resultado"))
    print(perfil)

# %% B. Fraudes que NO vacían la cuenta (los difíciles), en todo Gold
print("\n== B. Fraudes sin vaciado (todo Gold) ==")
dif = g.filter((pl.col("isFraud") == 1) & (pl.col("is_emptying_account") == 0))
with cfg:
    print(dif.group_by("split").len().sort("split"))
    print(dif.group_by("is_transfer").agg(
        pl.len().alias("n"), pl.col("amount").median().alias("monto_mediana"),
        pl.col("orig_balance_zero").sum().alias("saldoOrig_cero")))

# %% C. Recall por segmento (test)
print("\n== C. Recall por segmento (test) ==")
test = test.with_columns((pl.col("hour_of_day") // 6).alias("tramo_hora_relativa"))
for seg in ["is_transfer", "dest_is_new", "dest_balance_zero", "orig_balance_zero", "tramo_hora_relativa"]:
    with cfg:
        print(test.group_by(seg).agg(
            pl.col("isFraud").sum().alias("fraudes"),
            ((pl.col("isFraud") == 1) & (pl.col("pred") == 1)).sum().alias("detectados"),
            ((pl.col("isFraud") == 0) & (pl.col("pred") == 1)).sum().alias("falsos_positivos"),
        ).with_columns((pl.col("detectados") / pl.col("fraudes")).round(3).alias("recall"))
         .sort(seg))

# %% D. Falsos positivos con más score
print("\n== D. 15 falsos positivos con más score (test) ==")
with cfg:
    print(test.filter(pl.col("resultado") == "FP").sort("score", descending=True).head(15)
          .select("tx_id", "step", "score", "amount", "is_transfer", "dest_prev_tx",
                  "oldbalanceOrg", "oldbalanceDest"))

# %% E. Qué usa el árbol
print("\n== E. Importancia de variables ==")
imp = sorted(zip(COLS, m.named_steps["clf"].feature_importances_), key=lambda x: -x[1])
for c, v in imp:
    print(f"{c:20s} {v:.3f}")
print("\n== Reglas del árbol (primeros 3 niveles) ==")
print(export_text(m.named_steps["clf"], feature_names=COLS, max_depth=3))

# %% Guardar errores
(pl.concat([test.filter(pl.col("resultado") == "FN"),
            test.filter(pl.col("resultado") == "FP").sort("score", descending=True).head(500)])
 .write_csv("errores_test.csv"))
print("guardado errores_test.csv")
