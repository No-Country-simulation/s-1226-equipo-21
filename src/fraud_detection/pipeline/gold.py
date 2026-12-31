"""Gold: datos listos para que los Data Scientists entrenen y evalúen.

Entra:  data/silver/transactions.parquet
Sale:   data/gold/features.parquet  +  reports/gold_report.json

Decisiones que aplica (con su origen en el EDA, notebooks/01_eda_silver.ipynb):
    - Solo TRANSFER y CASH_OUT: concentran el 100% del fraude (8.213 de 8.213).
    - Sin las 16 filas con amount == 0: son todas fraude cancelado por el
      simulador (artefacto). Se descartan y quedan contadas en el reporte.
    - Ninguna columna POSTERIOR a la transacción llega a Gold (newbalanceOrig,
      newbalanceDest ni errores de balance calculados con ellas).
    - Sin nameOrig / nameDest crudos: son identificadores, el modelo los memorizaría.
    - isFlaggedFraud viaja como línea de base, NUNCA como feature.
    - Split temporal por VOLUMEN de filas (no por % de steps), cortando siempre
      entre steps: la tasa de fraude por step no es estable.

Pasos:
    1. Leer Silver.
    2. Historial del destino (con TODAS las transacciones, solo hacia atrás).
    3. Filtrar tipos y filas con amount == 0.
    4. Crear features (fila por fila).
    5. Asignar split temporal.
    6. Validar con Pandera.
    7. Guardar Parquet + reporte.
"""

import json
from datetime import datetime, timezone

import pandera.errors as pa_errors
import polars as pl

from fraud_detection.config import (
    FEATURE_PSI_WARN,
    GOLD_FILE,
    GOLD_REPORT,
    SILVER_FILE,
    SPLIT_RATE_WARN_RATIO,
    SPLIT_TRAIN_FRAC,
    SPLIT_VALID_FRAC,
)
from fraud_detection.evaluation import estabilidad_features
from fraud_detection.schemas import (
    FEATURE_SETS,
    GOLD_BASELINE_COLUMN,
    GOLD_COLUMNS,
    GOLD_TARGET,
    GOLD_TRANSACTION_TYPES,
    SPLITS,
    gold_schema,
)

# Tolerancia para decir que el monto "es igual" al saldo (diferencia de centavos).
_TOLERANCIA_VACIADO = 0.01

_COLUMNAS_SILVER = [
    "tx_id",
    "step",
    "type",
    "amount",
    "nameDest",
    "oldbalanceOrg",
    "oldbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]


def leer_silver(ruta=SILVER_FILE) -> pl.DataFrame:
    """Paso 1: lee solo las columnas que Gold necesita (las post-transacción no se leen)."""
    if not ruta.exists():
        raise FileNotFoundError(
            f"No existe {ruta}. Correr primero: python -m fraud_detection.run_pipeline silver"
        )
    return pl.read_parquet(ruta, columns=_COLUMNAS_SILVER).sort("tx_id")


def agregar_historial_destino(df: pl.DataFrame) -> pl.DataFrame:
    """Paso 2: cuántas transacciones recibió antes la cuenta destino.

    Se calcula sobre TODAS las transacciones (antes de filtrar tipos), mirando
    solo hacia atrás en el tiempo (orden de tx_id): no usa información futura.
    El EDA mostró que los destinatarios nuevos tienen casi el doble de tasa de
    fraude (2,42% vs 1,33%). Contar sobre todo el dataset ("aparece una sola
    vez en total") sería leakage, porque mira el futuro.
    """
    return df.sort("tx_id").with_columns(
        (pl.col("tx_id").cum_count().over("nameDest") - 1).cast(pl.Int32).alias("dest_prev_tx")
    )


def filtrar(df: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Paso 3: deja TRANSFER/CASH_OUT y saca amount == 0. Devuelve qué se sacó."""
    tipos = pl.col("type").cast(pl.String).is_in(GOLD_TRANSACTION_TYPES)
    fuera_de_tipo = df.filter(~tipos)
    en_tipo = df.filter(tipos)
    monto_cero = en_tipo.filter(pl.col("amount") == 0)
    resultado = en_tipo.filter(pl.col("amount") > 0)

    conteos = {
        "filas_silver": df.height,
        "descartadas_por_tipo": fuera_de_tipo.height,
        "fraudes_descartados_por_tipo": int(fuera_de_tipo["isFraud"].sum()),
        "descartadas_por_amount_cero": monto_cero.height,
        "fraudes_descartados_por_amount_cero": int(monto_cero["isFraud"].sum()),
        "filas_gold": resultado.height,
    }
    return resultado, conteos


def crear_features(df: pl.DataFrame) -> pl.DataFrame:
    """Paso 4: features calculadas fila por fila, con datos previos a la transacción."""
    old_org = pl.col("oldbalanceOrg")
    return df.with_columns(
        (pl.col("type").cast(pl.String) == "TRANSFER").cast(pl.Int8).alias("is_transfer"),
        # Misma definición que el EDA. Supuesto: el step 1 es la hora 0 del día
        # (PaySim no documenta a qué hora empieza la simulación).
        ((pl.col("step") - 1) % 24).cast(pl.Int8).alias("hour_of_day"),
        (pl.col("dest_prev_tx") == 0).cast(pl.Int8).alias("dest_is_new"),
        pl.when(old_org > 0)
        .then(pl.col("amount") / old_org)
        .otherwise(None)
        .alias("ratio_amount_oldOrg"),
        ((old_org > 0) & ((pl.col("amount") - old_org).abs() <= _TOLERANCIA_VACIADO))
        .cast(pl.Int8)
        .alias("is_emptying_account"),
        (old_org == 0).cast(pl.Int8).alias("orig_balance_zero"),
        (pl.col("oldbalanceDest") == 0).cast(pl.Int8).alias("dest_balance_zero"),
    )


def asignar_split(
    df: pl.DataFrame,
    train_frac: float = SPLIT_TRAIN_FRAC,
    valid_frac: float = SPLIT_VALID_FRAC,
) -> pl.DataFrame:
    """Paso 5: train / valid / test por volumen acumulado de filas, en orden de step.

    Un step entero va siempre a un solo split (nunca se parte una hora en dos).
    Se decide por la fracción de filas acumulada ANTES de ese step.
    """
    por_step = (
        df.group_by("step")
        .agg(pl.len().alias("n"))
        .sort("step")
        .with_columns(((pl.col("n").cum_sum() - pl.col("n")) / pl.col("n").sum()).alias("_inicio"))
        .with_columns(
            pl.when(pl.col("_inicio") < train_frac)
            .then(pl.lit("train"))
            .when(pl.col("_inicio") < train_frac + valid_frac)
            .then(pl.lit("valid"))
            .otherwise(pl.lit("test"))
            .alias("split")
        )
        .select("step", "split")
    )
    return df.join(por_step, on="step", how="left")


def seleccionar_columnas(df: pl.DataFrame) -> pl.DataFrame:
    """Deja solo el contrato de Gold, en orden (ni nameDest ni type llegan)."""
    return df.select(GOLD_COLUMNS).sort("tx_id")


def validar(df: pl.DataFrame) -> pl.DataFrame:
    """Paso 6: si Gold no cumple el contrato, no se escribe nada."""
    try:
        gold_schema.validate(df, lazy=True)
    except pa_errors.SchemaErrors as exc:
        raise ValueError(
            "[gold] La validación de esquema falló. No se escribe nada.\n"
            f"{exc.failure_cases}"
        ) from exc

    # Ningún step puede quedar repartido entre dos splits.
    if df.group_by("step").agg(pl.col("split").n_unique().alias("k"))["k"].max() > 1:
        raise ValueError("[gold] Hay steps repartidos entre splits.")
    return df


def resumen_splits(df: pl.DataFrame) -> dict:
    """Filas, fraudes, tasa y rango de steps por split (para que DS vea qué evalúa)."""
    filas = (
        df.group_by("split")
        .agg(
            pl.len().alias("filas"),
            pl.col(GOLD_TARGET).sum().alias("fraudes"),
            pl.col("step").min().alias("step_min"),
            pl.col("step").max().alias("step_max"),
            pl.col("step").n_unique().alias("steps"),
            pl.col(GOLD_BASELINE_COLUMN).sum().alias("marcadas_por_la_regla"),
        )
        .to_dicts()
    )
    por_split = {f["split"]: f for f in filas}
    resumen = {}
    for nombre in SPLITS:
        f = por_split.get(nombre)
        if f is None:
            resumen[nombre] = {"filas": 0, "fraudes": 0}
            continue
        resumen[nombre] = {
            "filas": int(f["filas"]),
            "fraudes": int(f["fraudes"]),
            "tasa_fraude_pct": round(100 * int(f["fraudes"]) / int(f["filas"]), 4),
            "rango_step": [int(f["step_min"]), int(f["step_max"])],
            # Volumen y fraude por hora: muestran POR QUÉ cambia la tasa entre splits.
            "steps": int(f["steps"]),
            "filas_por_step": round(int(f["filas"]) / int(f["steps"]), 1),
            "fraudes_por_step": round(int(f["fraudes"]) / int(f["steps"]), 2),
            "marcadas_por_la_regla": int(f["marcadas_por_la_regla"]),
        }
    return resumen


def comparar_tasas(splits: dict, umbral: float = SPLIT_RATE_WARN_RATIO) -> dict:
    """Compara la tasa de fraude entre splits y avisa si difieren demasiado.

    Entra el resultado de `resumen_splits`. La precisión y el PR-AUC dependen de
    la tasa de fraude: el mismo modelo, con el mismo umbral, da valores distintos
    en dos splits con tasas distintas. Si la razón entre la tasa más alta y la
    más baja llega a `umbral`, esas métricas no se pueden comparar entre splits
    (ver docs/evaluacion_split.md).
    """
    tasas = {
        nombre: s["fraudes"] / s["filas"]
        for nombre, s in splits.items()
        if s.get("filas", 0) > 0 and s.get("fraudes", 0) > 0
    }
    sin_fraude = [
        nombre for nombre, s in splits.items() if s.get("filas", 0) > 0 and s["fraudes"] == 0
    ]

    base = tasas.get("train")
    razon_vs_train = (
        {nombre: round(t / base, 2) for nombre, t in tasas.items() if nombre != "train"}
        if base
        else {}
    )

    comparacion = {
        "razon_vs_train": razon_vs_train,
        "razon_max_min": None,
        "split_tasa_max": None,
        "split_tasa_min": None,
        "splits_sin_fraude": sin_fraude,
        "umbral_aviso": umbral,
    }
    if len(tasas) >= 2:
        alto = max(tasas, key=tasas.get)
        bajo = min(tasas, key=tasas.get)
        comparacion["razon_max_min"] = round(tasas[alto] / tasas[bajo], 2)
        comparacion["split_tasa_max"] = alto
        comparacion["split_tasa_min"] = bajo

    razon = comparacion["razon_max_min"]
    comparacion["aviso"] = bool(sin_fraude) or (razon is not None and razon >= umbral)
    return comparacion


def _escribir_parquet(df: pl.DataFrame, destino=GOLD_FILE) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_suffix(".parquet.tmp")
    df.write_parquet(tmp, compression="zstd")
    tmp.replace(destino)


def _escribir_reporte(reporte: dict, destino=GOLD_REPORT) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8")


def construir_gold(silver: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Pasos 2 a 6 sin tocar disco (es lo que prueban los tests)."""
    df = agregar_historial_destino(silver)
    df, conteos = filtrar(df)
    df = crear_features(df)
    df = asignar_split(df)
    df = seleccionar_columnas(df)
    validar(df)
    return df, conteos


def run() -> None:
    print("[gold] 1/7 leyendo Silver...")
    silver = leer_silver()

    print("[gold] 2-6/7 historial del destino, filtros, features, split y validación...")
    df, conteos = construir_gold(silver)

    print("[gold] 7/7 escribiendo Parquet y reporte...")
    _escribir_parquet(df)

    splits = resumen_splits(df)
    comparacion = comparar_tasas(splits)
    todas_las_features = list(dict.fromkeys(c for cols in FEATURE_SETS.values() for c in cols))
    estabilidad = estabilidad_features(df, todas_las_features, umbral=FEATURE_PSI_WARN)
    reporte = {
        **conteos,
        "tipos_incluidos": GOLD_TRANSACTION_TYPES,
        "fraudes_en_gold": int(df[GOLD_TARGET].sum()),
        "split_fracciones": {"train": SPLIT_TRAIN_FRAC, "valid": SPLIT_VALID_FRAC},
        "splits": splits,
        "comparacion_tasas": comparacion,
        "estabilidad_features": estabilidad,
        "feature_sets": FEATURE_SETS,
        "columna_linea_de_base": GOLD_BASELINE_COLUMN,
        "target": GOLD_TARGET,
        "columnas": df.columns,
        "archivo_salida": str(GOLD_FILE),
        "generado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "validacion": "ok",
    }
    _escribir_reporte(reporte)

    print(
        f"[gold] Listo: {reporte['filas_gold']:,} filas · "
        f"{reporte['fraudes_en_gold']:,} fraudes · "
        f"descartadas {reporte['descartadas_por_tipo']:,} por tipo y "
        f"{reporte['descartadas_por_amount_cero']} por amount 0"
    )
    for nombre, s in reporte["splits"].items():
        if s["filas"]:
            print(
                f"[gold]   {nombre:5}: {s['filas']:>9,} filas · {s['fraudes']:>5,} fraudes · "
                f"{s['tasa_fraude_pct']}% · steps {s['rango_step'][0]}-{s['rango_step'][1]}"
            )
        else:
            print(f"[gold]   {nombre:5}: VACÍO")
    if comparacion["aviso"]:
        if comparacion["razon_max_min"] is not None:
            print(
                f"[gold] AVISO: la tasa de fraude de {comparacion['split_tasa_max']} es "
                f"{comparacion['razon_max_min']} veces la de {comparacion['split_tasa_min']} "
                f"(umbral {comparacion['umbral_aviso']})."
            )
        for nombre in comparacion["splits_sin_fraude"]:
            print(f"[gold] AVISO: el split {nombre} no tiene ningún fraude.")
        print(
            "[gold]        No comparar precisión ni PR-AUC entre splits. "
            "Ver docs/evaluacion_split.md"
        )
    if estabilidad["inestables"]:
        print(
            f"[gold] AVISO: features que cambian entre splits (PSI >= {FEATURE_PSI_WARN}): "
            + ", ".join(estabilidad["inestables"])
        )
        print("[gold]        Pueden rendir distinto en test. Ver docs/features_destino.md")
    else:
        print(f"[gold] Estabilidad: ninguna feature llega a PSI {FEATURE_PSI_WARN} contra train.")
    print(f"[gold] Reporte: {GOLD_REPORT}")


if __name__ == "__main__":
    run()
