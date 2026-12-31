"""Silver: tipos explícitos, validación, medición, orden por step, tx_id y Parquet.

Regla de la capa: los datos son los mismos que en Bronze. Acá NO se crean
features, NO se eliminan columnas y NO se borran filas. Las anomalías
(`amount == 0`, duplicados) se **cuentan** y se reportan; la decisión de qué
hacer con ellas es del equipo, no de Data Engineering.

Pasos:
    1. Leer el CSV con tipos explícitos.
    2. Validar el esquema con Pandera (si falla, el pipeline se detiene).
    3. Medir anomalías sin borrar nada.
    4. Ordenar por `step` (orden temporal, determinístico).
    5. Crear `tx_id` después de ordenar.
    6. Guardar en Parquet (escritura atómica).
    7. Escribir el reporte de calidad.
"""

import json
from datetime import datetime, timezone

import pandera.errors as pa_errors
import polars as pl

from fraud_detection.config import (
    BRONZE_CSV,
    SILVER_FILE,
    SILVER_REPORT,
)
from fraud_detection.schemas import (
    BRONZE_COLUMNS,
    BRONZE_DTYPES,
    TRANSACTION_TYPES,
    silver_schema,
)

# Columna temporal para que el orden sea reproducible (ver _ordenar_y_numerar).
_ORDEN_ORIGINAL = "_orden_original"


def leer_bronze(ruta=BRONZE_CSV) -> pl.DataFrame:
    """Paso 1: lee el CSV de Bronze con los tipos declarados en schemas.py."""
    if not ruta.exists():
        raise FileNotFoundError(
            f"No existe {ruta}. Correr primero: python -m fraud_detection.run_pipeline bronze"
        )
    return pl.read_csv(ruta, schema_overrides=BRONZE_DTYPES)


def validar(df: pl.DataFrame) -> pl.DataFrame:
    """Paso 2: valida el esquema. Si algo no cumple, corta el pipeline."""
    try:
        silver_schema.validate(df, lazy=True)
    except pa_errors.SchemaErrors as exc:
        raise ValueError(
            "[silver] La validación de esquema falló. No se escribe nada.\n"
            f"{exc.failure_cases}"
        ) from exc
    return df


def medir_calidad(df: pl.DataFrame) -> dict:
    """Paso 3: cuenta anomalías y métricas de referencia. No borra ni modifica nada."""
    total = df.height
    nulos = {col: int(df[col].null_count()) for col in BRONZE_COLUMNS}
    fraudes = int(df["isFraud"].sum())
    marcadas_por_regla = int(df["isFlaggedFraud"].sum())

    # Dos números distintos y ambos útiles:
    #   filas_en_grupo_duplicado: cuántas filas tienen al menos otra idéntica.
    #   copias_extra: cuántas filas sobrarían si se dedujera (total - distintas).
    filas_en_grupo_duplicado = int(df.is_duplicated().sum())
    copias_extra = total - int(df.n_unique())

    # Desglose por tipo: cuántas transacciones y cuántos fraudes hay en cada una.
    # Es el dato que define si el modelo puede mirar solo algunos tipos (decisión
    # del equipo) y el que muestra dónde se concentra el fraude.
    por_tipo = (
        df.group_by("type")
        .agg(
            pl.len().alias("transacciones"),
            pl.col("isFraud").sum().alias("fraudes"),
        )
        .sort("type")
        .to_dicts()
    )

    # Las filas anómalas de amount == 0, miradas de cerca: ¿son fraude?
    cero = df.filter(pl.col("amount") == 0)

    return {
        "filas_leidas": total,
        "columnas": BRONZE_COLUMNS,
        "nulos_por_columna": nulos,
        "nulos_totales": sum(nulos.values()),
        "filas_amount_cero": int(cero.height),
        "filas_amount_cero_fraude": int(cero["isFraud"].sum()),
        "filas_amount_cero_por_tipo": {
            fila["type"]: int(fila["filas"])
            for fila in cero.group_by("type").agg(pl.len().alias("filas")).sort("type").to_dicts()
        },
        "filas_en_grupo_duplicado": filas_en_grupo_duplicado,
        "copias_extra_si_se_deduplicara": copias_extra,
        "fraudes": fraudes,
        "tasa_fraude_pct": round(100 * fraudes / total, 4) if total else 0.0,
        "marcadas_por_la_regla": marcadas_por_regla,
        "fraudes_detectados_por_la_regla": int(
            df.filter((pl.col("isFraud") == 1) & (pl.col("isFlaggedFraud") == 1)).height
        ),
        "fraudes_no_vistos_por_la_regla": int(
            df.filter((pl.col("isFraud") == 1) & (pl.col("isFlaggedFraud") == 0)).height
        ),
        "transacciones_por_tipo": {f["type"]: int(f["transacciones"]) for f in por_tipo},
        "fraudes_por_tipo": {f["type"]: int(f["fraudes"]) for f in por_tipo},
        "tasa_fraude_por_tipo_pct": {
            f["type"]: round(100 * int(f["fraudes"]) / int(f["transacciones"]), 4)
            for f in por_tipo
            if f["transacciones"]
        },
        "tipos_con_fraude": [f["type"] for f in por_tipo if int(f["fraudes"]) > 0],
        "rango_step": [int(df["step"].min()), int(df["step"].max())],
    }


def ordenar_y_numerar(df: pl.DataFrame) -> pl.DataFrame:
    """Pasos 4 y 5: ordena por `step` y recién después asigna `tx_id` (1, 2, 3...).

    El orden original desempata dentro de un mismo `step`, así el `tx_id` es
    siempre el mismo si se vuelve a correr el pipeline sobre el mismo CSV.
    """
    return (
        df.with_row_index(_ORDEN_ORIGINAL)
        .sort(["step", _ORDEN_ORIGINAL])
        .drop(_ORDEN_ORIGINAL)
        .with_row_index("tx_id", offset=1)
        .with_columns(
            pl.col("tx_id").cast(pl.Int64),
            pl.col("type").cast(pl.Enum(TRANSACTION_TYPES)),
        )
        .select(["tx_id", *BRONZE_COLUMNS])
    )


def _escribir_parquet(df: pl.DataFrame, destino=SILVER_FILE) -> None:
    """Paso 6: escritura atómica (igual criterio que Bronze)."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_suffix(".parquet.tmp")
    df.write_parquet(tmp, compression="zstd")
    tmp.replace(destino)


def _escribir_reporte(reporte: dict, destino=SILVER_REPORT) -> None:
    """Paso 7: el reporte de calidad que usa el resto del equipo para decidir."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8")


def run() -> None:
    print("[silver] 1/7 leyendo Bronze con tipos explícitos...")
    df = leer_bronze()

    print("[silver] 2/7 validando esquema con Pandera...")
    validar(df)

    print("[silver] 3/7 midiendo calidad (sin borrar filas)...")
    reporte = medir_calidad(df)

    print("[silver] 4-5/7 ordenando por step y asignando tx_id...")
    df = ordenar_y_numerar(df)

    print("[silver] 6/7 escribiendo Parquet...")
    _escribir_parquet(df)

    reporte["filas_escritas"] = df.height
    reporte["archivo_salida"] = str(SILVER_FILE)
    reporte["generado_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    reporte["validacion"] = "ok"

    print("[silver] 7/7 escribiendo reporte de calidad...")
    _escribir_reporte(reporte)

    print(
        f"[silver] Listo: {reporte['filas_escritas']:,} filas · "
        f"{reporte['tasa_fraude_pct']}% de fraude · "
        f"{reporte['filas_amount_cero']} con amount 0 · "
        f"{reporte['filas_en_grupo_duplicado']} en grupos duplicados"
    )
    print(f"[silver] Fraude concentrado en: {', '.join(reporte['tipos_con_fraude'])}")
    print(
        f"[silver] La regla detecta {reporte['fraudes_detectados_por_la_regla']} "
        f"de {reporte['fraudes']} fraudes"
    )
    print(f"[silver] Reporte: {SILVER_REPORT}")


if __name__ == "__main__":
    run()
