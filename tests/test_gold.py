"""Tests de Gold con un Silver chico de juguete (no necesita el dataset de Kaggle)."""

import polars as pl
import pytest

from fraud_detection.pipeline import gold
from fraud_detection.schemas import FEATURE_SETS, GOLD_COLUMNS, TRANSACTION_TYPES

FILAS = [
    # tx_id, step, type, amount, nameDest, oldbalanceOrg, oldbalanceDest, isFraud, isFlaggedFraud
    (1, 1, "PAYMENT", 100.0, "M1", 500.0, 0.0, 0, 0),
    (2, 1, "TRANSFER", 300000.0, "C9", 300000.0, 0.0, 1, 1),  # vacía la cuenta
    (3, 2, "CASH_IN", 50.0, "C9", 10.0, 0.0, 0, 0),  # tipo fuera de Gold, pero C9 ya recibió
    (4, 2, "CASH_OUT", 8000.0, "C9", 0.0, 500.0, 0, 0),  # saldo origen 0 -> ratio nulo
    (5, 3, "CASH_OUT", 0.0, "C7", 100.0, 0.0, 1, 0),  # amount 0 -> se descarta
    (6, 3, "TRANSFER", 1000.0, "C8", 5000.0, 200.0, 0, 0),
    (7, 4, "CASH_OUT", 2000.0, "C8", 3000.0, 0.0, 0, 0),
    (8, 5, "TRANSFER", 700.0, "C6", 700.0, 0.0, 1, 0),
    (9, 6, "CASH_OUT", 900.0, "C5", 1000.0, 0.0, 0, 0),
    (10, 25, "TRANSFER", 400.0, "C4", 800.0, 0.0, 0, 0),  # step 25 -> hora 0
]
COLS = [
    "tx_id", "step", "type", "amount", "nameDest",
    "oldbalanceOrg", "oldbalanceDest", "isFraud", "isFlaggedFraud",
]


def _silver() -> pl.DataFrame:
    return pl.DataFrame(FILAS, schema=COLS, orient="row").with_columns(
        pl.col("tx_id").cast(pl.Int64),
        pl.col("step").cast(pl.Int32),
        pl.col("type").cast(pl.Enum(TRANSACTION_TYPES)),
        pl.col("isFraud").cast(pl.Int8),
        pl.col("isFlaggedFraud").cast(pl.Int8),
    )


def _gold() -> pl.DataFrame:
    df, _ = gold.construir_gold(_silver())
    return df


def _fila(df: pl.DataFrame, tx_id: int) -> dict:
    return df.filter(pl.col("tx_id") == tx_id).row(0, named=True)


def test_respeta_el_contrato_de_columnas():
    assert _gold().columns == GOLD_COLUMNS


def test_no_llegan_columnas_post_transaccion_ni_identificadores():
    cols = set(_gold().columns)
    for prohibida in ["newbalanceOrig", "newbalanceDest", "nameOrig", "nameDest", "type"]:
        assert prohibida not in cols


def test_isflaggedfraud_no_esta_en_ningun_conjunto_de_features():
    for features in FEATURE_SETS.values():
        assert "isFlaggedFraud" not in features
        assert "isFraud" not in features
        assert "tx_id" not in features


def test_filtra_tipos_y_amount_cero_y_cuenta_lo_descartado():
    df, conteos = gold.construir_gold(_silver())
    assert set(df["tx_id"].to_list()) == {2, 4, 6, 7, 8, 9, 10}
    assert conteos["descartadas_por_tipo"] == 2
    assert conteos["fraudes_descartados_por_tipo"] == 0
    assert conteos["descartadas_por_amount_cero"] == 1
    assert conteos["fraudes_descartados_por_amount_cero"] == 1
    assert conteos["filas_gold"] == 7


def test_historial_del_destino_solo_mira_hacia_atras():
    df = _gold()
    # C9 recibe en tx 2 (primera vez), tx 3 (CASH_IN, fuera de Gold) y tx 4.
    assert _fila(df, 2)["dest_prev_tx"] == 0
    assert _fila(df, 2)["dest_is_new"] == 1
    assert _fila(df, 4)["dest_prev_tx"] == 2  # cuenta también el CASH_IN previo
    assert _fila(df, 4)["dest_is_new"] == 0
    assert _fila(df, 7)["dest_prev_tx"] == 1


def test_features_de_saldo():
    df = _gold()
    vacia = _fila(df, 2)
    assert vacia["is_emptying_account"] == 1
    assert vacia["ratio_amount_oldOrg"] == pytest.approx(1.0)
    sin_saldo = _fila(df, 4)
    assert sin_saldo["ratio_amount_oldOrg"] is None
    assert sin_saldo["orig_balance_zero"] == 1
    assert sin_saldo["dest_balance_zero"] == 0
    assert _fila(df, 6)["is_emptying_account"] == 0


def test_hour_of_day_y_is_transfer():
    df = _gold()
    assert _fila(df, 2)["hour_of_day"] == 0  # step 1
    assert _fila(df, 10)["hour_of_day"] == 0  # step 25
    assert _fila(df, 6)["hour_of_day"] == 2  # step 3
    assert _fila(df, 2)["is_transfer"] == 1
    assert _fila(df, 4)["is_transfer"] == 0


def test_split_es_temporal_y_no_parte_steps():
    df = _gold()
    rangos = df.group_by("split").agg(
        pl.col("step").min().alias("lo"), pl.col("step").max().alias("hi")
    )
    r = {f["split"]: (f["lo"], f["hi"]) for f in rangos.to_dicts()}
    assert set(r) == {"train", "valid", "test"}
    assert r["train"][1] < r["valid"][0]
    assert r["valid"][1] < r["test"][0]
    assert df.group_by("step").agg(pl.col("split").n_unique())["split"].max() == 1


def test_es_reproducible():
    assert _gold().equals(_gold())


def test_rechaza_un_gold_que_no_cumple_el_contrato():
    malo = _gold().with_columns(pl.lit("otro").alias("split"))
    with pytest.raises(ValueError):
        gold.validar(malo)
