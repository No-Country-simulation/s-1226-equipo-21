"""Experimento: ¿la actividad reciente del destino mejora el paquete `sin_saldos`?

Resultado y lectura: docs/features_destino.md. Las variables NO se agregaron a
Gold; este script queda para poder repetir la medición.

Necesita scikit-learn además de las dependencias del proyecto, y haber corrido
antes el pipeline (usa Silver y Gold):

    python -m pip install scikit-learn
    python notebooks/02_features_destino.py

Tarda unos minutos. Qué hace:
    1. Calcula cuatro variables candidatas del destino, solo con horas anteriores.
    2. Mide cuánto cambian entre splits (PSI, sin usar la etiqueta).
    3. Compara `sin_saldos` contra `sin_saldos` + candidatas en las cuatro
       ventanas de tiempo de train + valid.
    4. Mide una sola vez en test, con el umbral fijado en valid.
"""

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier

from fraud_detection import evaluation as ev
from fraud_detection.config import GOLD_FILE, SILVER_FILE
from fraud_detection.schemas import FEATURE_SETS, GOLD_TARGET

VENTANA = 24  # horas
FPR = 0.001  # 1 falsa alarma cada 1.000 legítimas
CANDIDATAS = ["dest_tx_24h", "dest_amount_24h", "dest_amount_prev", "dest_hours_since_last"]
PAQUETES = {
    "sin_saldos": FEATURE_SETS["sin_saldos"],
    "sin_saldos + destino": [*FEATURE_SETS["sin_saldos"], *CANDIDATAS],
}
MODELOS = {
    # La configuración que el equipo eligió para el árbol sin saldos.
    "árbol 10/50": lambda: DecisionTreeClassifier(
        max_depth=10, min_samples_leaf=50, class_weight="balanced", random_state=0
    ),
    "boosting": lambda: HistGradientBoostingClassifier(
        max_iter=200, class_weight="balanced", early_stopping=False, random_state=0
    ),
}


def actividad_del_destino(silver: pl.DataFrame, ventana: int = VENTANA) -> pl.DataFrame:
    """Por (destino, step): qué recibió el destino en steps estrictamente anteriores.

    Lo que pasa en la misma hora no entra, porque dentro de un step no se conoce
    el orden real. Se calcula con todos los tipos de transacción y sin saldos.
    """
    por_step = (
        silver.group_by("nameDest", "step")
        .agg(pl.len().cast(pl.Int64).alias("_n"), pl.col("amount").sum().alias("_monto"))
        .with_columns(pl.col("step").cast(pl.Int64).alias("_hora"))
        .sort("nameDest", "_hora")
    )
    # closed="left": la ventana es [hora - ventana, hora), sin la hora actual.
    en_ventana = por_step.rolling(
        index_column="_hora", period=f"{ventana}i", closed="left", group_by="nameDest"
    ).agg(
        pl.col("_n").sum().alias("dest_tx_24h"),
        pl.col("_monto").sum().alias("dest_amount_24h"),
    )
    return por_step.join(en_ventana, on=["nameDest", "_hora"], how="left").select(
        "nameDest",
        "step",
        pl.col("dest_tx_24h").fill_null(0),
        pl.col("dest_amount_24h").fill_null(0.0),
        pl.col("_monto")
        .cum_sum()
        .shift(1)
        .over("nameDest")
        .fill_null(0.0)
        .alias("dest_amount_prev"),
        # nulo si el destino no recibió nada en horas anteriores
        (pl.col("_hora") - pl.col("_hora").shift(1).over("nameDest")).alias(
            "dest_hours_since_last"
        ),
    )


def matriz(df: pl.DataFrame, columnas: list[str]) -> np.ndarray:
    """Los nulos ("nunca recibió antes") pasan a -1, un valor fuera del rango real."""
    return df.select(pl.col(c).cast(pl.Float64).fill_null(-1.0) for c in columnas).to_numpy()


def puntuar(modelo, train: pl.DataFrame, otro: pl.DataFrame, columnas: list[str]) -> np.ndarray:
    modelo.fit(matriz(train, columnas), train[GOLD_TARGET].to_numpy())
    return modelo.predict_proba(matriz(otro, columnas))[:, 1]


def main() -> None:
    silver = pl.read_parquet(SILVER_FILE, columns=["tx_id", "step", "amount", "nameDest"])
    extra = silver.join(actividad_del_destino(silver), on=["nameDest", "step"], how="left")
    df = pl.read_parquet(GOLD_FILE).join(extra.select("tx_id", *CANDIDATAS), on="tx_id")

    print("== 1. Estabilidad entre splits (PSI contra train, sin etiquetas) ==")
    columnas = [*FEATURE_SETS["sin_saldos"], *CANDIDATAS]
    for columna, valores in ev.estabilidad_features(df, columnas)["psi_vs_train"].items():
        print(f"  {columna:24} valid {valores['valid']:.3f} | test {valores['test']:.3f}")

    print("\n== 2. Cuatro ventanas de tiempo dentro de train + valid ==")
    print("  modelo       paquete                fold  AUC-PR  recall a fpr 0,1%")
    for fold in ev.folds_temporales(df, n_folds=4):
        train, valid = ev.partir_fold(df, fold)
        y = valid[GOLD_TARGET].to_numpy()
        for nombre_modelo, crear in MODELOS.items():
            for paquete, cols in PAQUETES.items():
                score = puntuar(crear(), train, valid, cols)
                umbral = ev.umbral_para_fpr(y, score, FPR)
                recall = ev.metricas_a_umbral(y, score, umbral)["recall"]
                auc = average_precision_score(y, score)
                print(
                    f"  {nombre_modelo:12} {paquete:22} {fold['fold']}     {auc:.3f}   {recall:.3f}"
                )

    print("\n== 3. Test, una sola vez (umbral fijado en valid) ==")
    print("  modelo       paquete                AUC-PR  recall  fpr %   precisión  alertas/1000")
    train = df.filter(pl.col("split") == "train")
    valid = df.filter(pl.col("split") == "valid")
    test = df.filter(pl.col("split") == "test")
    for nombre_modelo, crear in MODELOS.items():
        for paquete, cols in PAQUETES.items():
            modelo = crear().fit(matriz(train, cols), train[GOLD_TARGET].to_numpy())
            score_valid = modelo.predict_proba(matriz(valid, cols))[:, 1]
            score_test = modelo.predict_proba(matriz(test, cols))[:, 1]
            umbral = ev.umbral_para_fpr(valid[GOLD_TARGET], score_valid, FPR)
            m = ev.metricas_a_umbral(test[GOLD_TARGET], score_test, umbral)
            auc = average_precision_score(test[GOLD_TARGET].to_numpy(), score_test)
            print(
                f"  {nombre_modelo:12} {paquete:22} {auc:.3f}   {m['recall']:.3f}   "
                f"{100 * m['fpr']:.3f}   {m['precision']:.3f}      {m['alertas_por_1000']:.2f}"
            )


if __name__ == "__main__":
    main()
