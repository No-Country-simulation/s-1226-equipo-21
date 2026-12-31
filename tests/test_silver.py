"""Tests de Silver con un CSV chico de juguete (no necesita el dataset de Kaggle)."""

import polars as pl
import pytest

from fraud_detection.pipeline import silver
from fraud_detection.schemas import BRONZE_COLUMNS

FILAS = [
    # step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig,
    # nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud
    (3, "PAYMENT", 100.0, "C1", 500.0, 400.0, "M1", 0.0, 0.0, 0, 0),
    (1, "TRANSFER", 300000.0, "C2", 300000.0, 0.0, "C3", 0.0, 0.0, 1, 1),
    (1, "CASH_OUT", 8000.0, "C4", 9000.0, 1000.0, "C5", 0.0, 8000.0, 1, 0),
    (2, "PAYMENT", 0.0, "C6", 10.0, 10.0, "M2", 0.0, 0.0, 0, 0),
    (2, "PAYMENT", 0.0, "C6", 10.0, 10.0, "M2", 0.0, 0.0, 0, 0),  # duplicado exacto
]


def _df() -> pl.DataFrame:
    return pl.DataFrame(FILAS, schema=BRONZE_COLUMNS, orient="row").with_columns(
        pl.col("step").cast(pl.Int32),
        pl.col("isFraud").cast(pl.Int8),
        pl.col("isFlaggedFraud").cast(pl.Int8),
    )


def test_valida_un_dataframe_correcto():
    assert silver.validar(_df()).height == 5


def test_rechaza_un_tipo_de_transaccion_desconocido():
    malo = _df().with_columns(pl.lit("CRYPTO").alias("type"))
    with pytest.raises(ValueError):
        silver.validar(malo)


def test_rechaza_amount_negativo():
    malo = _df().with_columns(
        pl.when(pl.col("amount") == 100.0).then(-1.0).otherwise(pl.col("amount")).alias("amount")
    )
    with pytest.raises(ValueError):
        silver.validar(malo)


def test_el_reporte_cuenta_sin_borrar():
    r = silver.medir_calidad(_df())
    assert r["filas_leidas"] == 5
    assert r["nulos_totales"] == 0
    assert r["filas_amount_cero"] == 2
    assert r["filas_en_grupo_duplicado"] == 2
    assert r["copias_extra_si_se_deduplicara"] == 1
    assert r["fraudes"] == 2
    assert r["fraudes_detectados_por_la_regla"] == 1
    assert r["fraudes_no_vistos_por_la_regla"] == 1


def test_el_reporte_desglosa_el_fraude_por_tipo():
    r = silver.medir_calidad(_df())
    assert r["transacciones_por_tipo"] == {"CASH_OUT": 1, "PAYMENT": 3, "TRANSFER": 1}
    assert r["fraudes_por_tipo"] == {"CASH_OUT": 1, "PAYMENT": 0, "TRANSFER": 1}
    assert r["tipos_con_fraude"] == ["CASH_OUT", "TRANSFER"]
    assert r["tasa_fraude_por_tipo_pct"]["PAYMENT"] == 0.0


def test_el_reporte_mira_de_cerca_las_filas_con_monto_cero():
    r = silver.medir_calidad(_df())
    assert r["filas_amount_cero"] == 2
    assert r["filas_amount_cero_fraude"] == 0
    assert r["filas_amount_cero_por_tipo"] == {"PAYMENT": 2}


def test_tx_id_se_asigna_despues_de_ordenar():
    out = silver.ordenar_y_numerar(_df())
    assert out.columns == ["tx_id", *BRONZE_COLUMNS]
    assert out["tx_id"].to_list() == [1, 2, 3, 4, 5]
    assert out["step"].to_list() == sorted(out["step"].to_list())
    # el tx_id 1 es la primera fila del step más chico
    assert out.row(0, named=True)["nameOrig"] == "C2"


def test_ordenar_es_reproducible():
    a = silver.ordenar_y_numerar(_df())
    b = silver.ordenar_y_numerar(_df())
    assert a.equals(b)


def test_no_se_pierden_ni_se_agregan_filas():
    entrada = _df()
    salida = silver.ordenar_y_numerar(entrada)
    assert salida.height == entrada.height
    assert salida.drop("tx_id").with_columns(pl.col("type").cast(pl.String)).sort(
        BRONZE_COLUMNS
    ).equals(entrada.sort(BRONZE_COLUMNS))
