"""Tests de evaluación con datos de juguete (no necesita el dataset de Kaggle)."""

import polars as pl
import pytest

from fraud_detection import evaluation


def _gold_de_juguete() -> pl.DataFrame:
    """12 steps de desarrollo (10 train + 2 valid) y 3 de test, 2 filas por step."""
    filas = []
    for step in range(1, 16):
        split = "train" if step <= 10 else "valid" if step <= 12 else "test"
        filas.append({"step": step, "split": split, "isFraud": 1 if step % 4 == 0 else 0})
        filas.append({"step": step, "split": split, "isFraud": 0})
    return pl.DataFrame(filas)


def test_folds_son_ventanas_crecientes_y_el_ultimo_es_el_split_actual():
    folds = evaluation.folds_temporales(_gold_de_juguete(), n_folds=3)
    # El bloque mide lo mismo que valid (2 steps).
    assert [f["valid_steps"] for f in folds] == [[7, 8], [9, 10], [11, 12]]
    assert [f["train_steps"] for f in folds] == [[1, 6], [1, 8], [1, 10]]
    assert [f["train_filas"] for f in folds] == [12, 16, 20]
    assert all(f["valid_filas"] == 4 for f in folds)
    # Hay fraude en los steps 4, 8 y 12.
    assert [f["valid_fraudes"] for f in folds] == [1, 0, 1]
    assert folds[0]["valid_tasa_fraude"] == pytest.approx(0.25)


def test_los_folds_nunca_usan_test():
    df = _gold_de_juguete()
    for fold in evaluation.folds_temporales(df, n_folds=3):
        train, valid = evaluation.partir_fold(df, fold)
        assert train["step"].max() < valid["step"].min()
        assert valid["step"].max() <= 12
        assert "test" not in set(train["split"]) | set(valid["split"])
        assert train.height == fold["train_filas"]
        assert valid.height == fold["valid_filas"]


def test_folds_con_tamano_de_bloque_explicito():
    folds = evaluation.folds_temporales(_gold_de_juguete(), n_folds=2, steps_por_bloque=3)
    assert [f["valid_steps"] for f in folds] == [[7, 9], [10, 12]]


def test_folds_rechaza_pedir_mas_steps_de_los_que_hay():
    with pytest.raises(ValueError):
        evaluation.folds_temporales(_gold_de_juguete(), n_folds=6, steps_por_bloque=2)
    with pytest.raises(ValueError):
        evaluation.folds_temporales(_gold_de_juguete(), n_folds=0)


def test_umbral_para_fpr_respeta_el_objetivo():
    y = [0] * 10 + [1] * 2
    score = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.85, 0.99]
    # 20% de 10 legítimas = 2 falsos positivos aceptados (0.95 y 0.9).
    umbral = evaluation.umbral_para_fpr(y, score, 0.20)
    assert umbral == pytest.approx(0.8)
    m = evaluation.metricas_a_umbral(y, score, umbral)
    assert m["fpr"] == pytest.approx(0.2)
    assert m["recall"] == pytest.approx(1.0)
    # Con objetivo 0 no se acepta ningún falso positivo.
    sin_fp = evaluation.umbral_para_fpr(y, score, 0.0)
    assert evaluation.metricas_a_umbral(y, score, sin_fp)["fpr"] == 0


def test_umbral_para_fpr_con_empates_no_supera_el_objetivo():
    y = [0] * 10 + [1]
    score = [0.5] * 10 + [0.9]  # todas las legítimas empatadas
    umbral = evaluation.umbral_para_fpr(y, score, 0.30)
    assert evaluation.metricas_a_umbral(y, score, umbral)["fpr"] == 0


def test_metricas_a_umbral():
    y = pl.Series([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    score = pl.Series([0.9, 0.2, 0.8, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    m = evaluation.metricas_a_umbral(y, score, 0.5)
    assert m["filas"] == 10
    assert m["fraudes"] == 2
    assert m["tasa_fraude"] == pytest.approx(0.2)
    assert m["alertas"] == 2
    assert m["alertas_por_1000"] == pytest.approx(200)
    assert m["recall"] == pytest.approx(0.5)
    assert m["fpr"] == pytest.approx(1 / 8)
    assert m["precision"] == pytest.approx(0.5)


def test_metricas_sin_alertas_o_sin_fraude_dan_none():
    assert evaluation.metricas_a_umbral([0, 1], [0.1, 0.2], 0.9)["precision"] is None
    assert evaluation.metricas_a_umbral([0, 0], [0.1, 0.2], 0.15)["recall"] is None


def test_rechaza_entradas_invalidas():
    with pytest.raises(ValueError):
        evaluation.metricas_a_umbral([0, 1], [0.1], 0.5)  # largos distintos
    with pytest.raises(ValueError):
        evaluation.metricas_a_umbral([0, 2], [0.1, 0.2], 0.5)  # y fuera de 0/1
    with pytest.raises(ValueError):
        evaluation.metricas_a_umbral([0, 1], [0.1, None], 0.5)  # score nulo
    with pytest.raises(ValueError):
        evaluation.umbral_para_fpr([1, 1], [0.1, 0.2], 0.01)  # sin legítimas
    with pytest.raises(ValueError):
        evaluation.umbral_para_fpr([0, 1], [0.1, 0.2], 1.0)


def test_la_precision_cambia_con_la_tasa_de_fraude_aunque_el_modelo_sea_el_mismo():
    # Tasas reales de valid y test en Gold (corrida del 30/12/2026).
    valid = evaluation.precision_esperada(0.80, 0.001, 560 / 410437)
    test = evaluation.precision_esperada(0.80, 0.001, 3997 / 408064)
    assert valid == pytest.approx(0.522, abs=0.001)
    assert test == pytest.approx(0.888, abs=0.001)
    assert evaluation.precision_esperada(0.0, 0.0, 0.01) is None


def test_psi_es_cero_si_las_distribuciones_son_iguales():
    valores = list(range(100))
    assert evaluation.psi(valores, valores) == pytest.approx(0.0)
    assert evaluation.psi(valores, valores * 3) == pytest.approx(0.0)


def test_psi_crece_cuando_la_distribucion_se_corre():
    referencia = list(range(100))
    poco = evaluation.psi(referencia, [v + 5 for v in referencia])
    mucho = evaluation.psi(referencia, [v + 60 for v in referencia])
    assert 0 < poco < 0.25 < mucho


def test_psi_cuenta_el_cambio_en_la_proporcion_de_nulos():
    referencia = [1.0, 2.0, 3.0, 4.0] * 25
    con_nulos = [1.0, 2.0, 3.0, 4.0] * 15 + [None] * 40
    assert evaluation.psi(referencia, con_nulos) > 0.25


def test_psi_funciona_con_variables_binarias():
    assert evaluation.psi([0, 1] * 50, [0, 1] * 20) == pytest.approx(0.0)
    assert evaluation.psi([0] * 90 + [1] * 10, [0] * 50 + [1] * 50) > 0.25


def test_estabilidad_features_marca_solo_la_que_cambia():
    df = pl.DataFrame(
        {
            "split": ["train"] * 100 + ["valid"] * 100 + ["test"] * 100,
            "estable": list(range(100)) * 3,
            "cambia": list(range(100)) + list(range(100)) + [v + 80 for v in range(100)],
        }
    )
    r = evaluation.estabilidad_features(df, ["estable", "cambia"])
    assert r["inestables"] == ["cambia"]
    assert r["psi_vs_train"]["estable"] == {"valid": 0.0, "test": 0.0}
    assert r["psi_vs_train"]["cambia"]["valid"] == 0.0
    assert r["psi_vs_train"]["cambia"]["test"] >= r["umbral_aviso"]
