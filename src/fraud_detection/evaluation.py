"""Evaluación: medir un modelo sin que la tasa de fraude de cada split engañe.

Por qué existe este módulo (detalle y números en docs/evaluacion_split.md):
el split temporal de Gold deja a test con una tasa de fraude varias veces mayor
que la de train y valid. La precisión y el PR-AUC dependen de esa tasa, así que
no sirven para comparar splits ni para fijar umbrales. Acá están las
herramientas que sí se pueden comparar:

    - folds_temporales / partir_fold: validación con ventanas de tiempo
      crecientes dentro de train + valid. Test no se toca nunca.
    - umbral_para_fpr: umbral fijado por tasa de falsos positivos.
    - metricas_a_umbral: recall, falsos positivos, alertas y precisión, siempre
      junto a la tasa de fraude del conjunto donde se midieron.
    - precision_esperada: qué precisión corresponde a otra tasa de fraude.
    - psi / estabilidad_features: cuánto cambia una variable entre train y los
      otros splits, sin usar la etiqueta.

Convenciones:
    - Una transacción es ALERTA si `score > umbral` (mayor estricto).
    - Todas las tasas son fracciones entre 0 y 1 (0.002 = 0,2%).
    - `y` y `score` pueden ser Series de Polars, listas o arrays de NumPy.
"""

import math

import polars as pl

from fraud_detection.schemas import GOLD_TARGET

# Splits que se pueden usar para elegir modelo y umbrales. Test queda afuera.
SPLITS_DESARROLLO = ["train", "valid"]


def folds_temporales(
    df: pl.DataFrame,
    n_folds: int = 4,
    steps_por_bloque: int | None = None,
) -> list[dict]:
    """Define folds con ventana de tiempo creciente dentro de train + valid.

    Los últimos `n_folds` bloques de `steps_por_bloque` horas son, de a uno, el
    bloque de validación. Cada fold entrena con TODO lo anterior a su bloque:

        fold 1: entrena [inicio ... bloque 1)   valida bloque 1
        fold 2: entrena [inicio ... bloque 2)   valida bloque 2
        ...

    Por defecto el bloque mide lo mismo que el split `valid` de Gold, así el
    último fold es exactamente el train/valid actual y los anteriores muestran
    cuánto varía la métrica de una ventana a otra.

    Devuelve una lista de diccionarios con los rangos de step (inclusivos) y el
    tamaño de cada parte. Para obtener los datos de un fold, usar `partir_fold`.
    """
    desarrollo = df.filter(pl.col("split").is_in(SPLITS_DESARROLLO))
    por_step = (
        desarrollo.group_by("step")
        .agg(pl.len().alias("filas"), pl.col(GOLD_TARGET).sum().alias("fraudes"))
        .sort("step")
    )
    steps = por_step["step"].to_list()

    if steps_por_bloque is None:
        steps_por_bloque = desarrollo.filter(pl.col("split") == "valid")["step"].n_unique()
        if steps_por_bloque == 0:
            raise ValueError("No hay filas con split 'valid': indicar steps_por_bloque.")
    if n_folds < 1 or steps_por_bloque < 1:
        raise ValueError("n_folds y steps_por_bloque tienen que ser 1 o más.")
    if n_folds * steps_por_bloque >= len(steps):
        raise ValueError(
            f"{n_folds} folds de {steps_por_bloque} steps necesitan más de "
            f"{n_folds * steps_por_bloque} steps y train + valid tiene {len(steps)}."
        )

    folds = []
    for k in range(n_folds):
        inicio = len(steps) - (n_folds - k) * steps_por_bloque
        fin = inicio + steps_por_bloque  # exclusivo
        previo = por_step[:inicio]
        bloque = por_step[inicio:fin]
        valid_filas = int(bloque["filas"].sum())
        valid_fraudes = int(bloque["fraudes"].sum())
        folds.append(
            {
                "fold": k + 1,
                "train_steps": [int(steps[0]), int(steps[inicio - 1])],
                "valid_steps": [int(steps[inicio]), int(steps[fin - 1])],
                "train_filas": int(previo["filas"].sum()),
                "train_fraudes": int(previo["fraudes"].sum()),
                "valid_filas": valid_filas,
                "valid_fraudes": valid_fraudes,
                "valid_tasa_fraude": valid_fraudes / valid_filas,
            }
        )
    return folds


def partir_fold(df: pl.DataFrame, fold: dict) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Devuelve (train, valid) de un fold de `folds_temporales`. Nunca incluye test."""
    desarrollo = df.filter(pl.col("split").is_in(SPLITS_DESARROLLO))
    train = desarrollo.filter(pl.col("step").is_between(*fold["train_steps"]))
    valid = desarrollo.filter(pl.col("step").is_between(*fold["valid_steps"]))
    return train, valid


def _preparar(y, score) -> tuple[pl.Series, pl.Series]:
    """Convierte a Series y revisa que `y` sea 0/1 y que `score` no tenga huecos."""
    y = pl.Series("y", y).cast(pl.Int8)
    score = pl.Series("score", score).cast(pl.Float64)
    if y.len() != score.len():
        raise ValueError(f"y tiene {y.len()} valores y score tiene {score.len()}.")
    if y.len() == 0:
        raise ValueError("No hay datos para evaluar.")
    if y.null_count() or not y.is_in([0, 1]).all():
        raise ValueError("y solo puede tener 0 y 1.")
    if score.null_count() or score.is_nan().any():
        raise ValueError("score tiene valores nulos o NaN.")
    return y, score


def umbral_para_fpr(y, score, fpr_objetivo: float) -> float:
    """Umbral que deja pasar, como mucho, `fpr_objetivo` de falsos positivos.

    `fpr_objetivo` es la fracción de transacciones LEGÍTIMAS que se acepta
    marcar como alerta (0.001 = 1 de cada 1.000). A diferencia de la precisión,
    esa fracción no depende de cuánto fraude haya en el split.

    Ojo: sí puede moverse si las transacciones legítimas cambian de un período
    a otro (en PaySim, los montos legítimos de valid tienen una cola más larga
    que los de train y test). Por eso el umbral se fija en validación y el fpr
    se vuelve a medir en cada split con `metricas_a_umbral`.

    Se usa con `score > umbral`. Con empates en el score, la tasa real de
    falsos positivos queda igual o por debajo del objetivo, nunca por encima.
    """
    if not 0 <= fpr_objetivo < 1:
        raise ValueError("fpr_objetivo tiene que estar entre 0 y 1 (sin incluir 1).")
    y, score = _preparar(y, score)
    legitimas = score.filter(y == 0).sort(descending=True)
    if legitimas.len() == 0:
        raise ValueError("No hay transacciones legítimas para fijar el umbral.")
    permitidos = int(fpr_objetivo * legitimas.len())  # falsos positivos aceptados
    return float(legitimas[permitidos])


def metricas_a_umbral(y, score, umbral: float) -> dict:
    """Métricas de un umbral, junto a la tasa de fraude del conjunto evaluado.

    - recall: fracción del fraude que queda en alerta.
    - fpr: fracción de las legítimas que queda en alerta (falsos positivos).
    - alertas_por_1000: carga de trabajo para quien revisa.
    - precision: fracción de las alertas que son fraude. DEPENDE de
      `tasa_fraude`: no comparar entre conjuntos con tasas distintas.

    Una métrica sin denominador (por ejemplo, precisión sin alertas) vale None.
    """
    y, score = _preparar(y, score)
    alerta = score > umbral
    filas = y.len()
    fraudes = int(y.sum())
    legitimas = filas - fraudes
    alertas = int(alerta.sum())
    verdaderos = int((alerta & (y == 1)).sum())
    falsos = alertas - verdaderos
    return {
        "umbral": umbral,
        "filas": filas,
        "fraudes": fraudes,
        "tasa_fraude": fraudes / filas,
        "alertas": alertas,
        "alertas_por_1000": 1000 * alertas / filas,
        "recall": verdaderos / fraudes if fraudes else None,
        "fpr": falsos / legitimas if legitimas else None,
        "precision": verdaderos / alertas if alertas else None,
    }


def precision_esperada(recall: float, fpr: float, tasa_fraude: float) -> float | None:
    """Precisión que corresponde a un recall y un fpr dados, con otra tasa de fraude.

    Sirve para llevar un resultado de un split a la tasa de otro. Ejemplo: con
    recall 0.80 y fpr 0.001, la precisión es 0.52 si la tasa de fraude es 0,14%
    y 0.89 si es 0,98%. El modelo es el mismo; solo cambió cuánto fraude hay.
    """
    for nombre, valor in (("recall", recall), ("fpr", fpr), ("tasa_fraude", tasa_fraude)):
        if not 0 <= valor <= 1:
            raise ValueError(f"{nombre} tiene que estar entre 0 y 1.")
    verdaderos = recall * tasa_fraude
    falsos = fpr * (1 - tasa_fraude)
    return verdaderos / (verdaderos + falsos) if verdaderos + falsos else None


def psi(referencia, otro, bins: int = 10) -> float:
    """Cuánto cambia la distribución de una variable entre dos conjuntos (PSI).

    Population Stability Index: 0 si las dos distribuciones son iguales, y crece
    cuanto más distintas son. Como guía habitual: menos de 0.10 es estable, entre
    0.10 y 0.25 hay un cambio moderado y más de 0.25 un cambio fuerte.

    No usa la etiqueta de fraude, así que se puede calcular también sobre test.
    Los cortes son los deciles de `referencia`; los nulos cuentan como un grupo
    aparte, porque que cambie la proporción de nulos también es un cambio.
    """
    a = pl.Series("x", referencia).cast(pl.Float64)
    b = pl.Series("x", otro).cast(pl.Float64)
    if a.len() == 0 or b.len() == 0:
        raise ValueError("No hay datos para comparar.")
    validos = a.drop_nulls()
    cortes = sorted({validos.quantile(i / bins, interpolation="linear") for i in range(1, bins)})
    cortes = pl.Series("cortes", cortes, dtype=pl.Float64)

    def proporciones(s: pl.Series) -> list[float]:
        grupo = cortes.search_sorted(s.drop_nulls(), side="right")
        conteos = [0] * (cortes.len() + 2)  # el último grupo es el de los nulos
        for fila in grupo.value_counts().iter_rows():
            conteos[fila[0]] = fila[1]
        conteos[-1] = s.null_count()
        return [max(c / s.len(), 1e-6) for c in conteos]

    return sum(
        (q - p) * math.log(q / p) for p, q in zip(proporciones(a), proporciones(b), strict=True)
    )


def estabilidad_features(df: pl.DataFrame, columnas: list[str], umbral: float = 0.25) -> dict:
    """PSI de cada columna en valid y en test, tomando train como referencia.

    Una variable que cambia mucho entre train y test puede mejorar el resultado
    en validación y empeorarlo en test (ver docs/features_destino.md). Devuelve
    el PSI por columna y la lista de las que llegan a `umbral` en algún split.
    """
    partes = {nombre: df.filter(pl.col("split") == nombre) for nombre in ("train", "valid", "test")}
    if partes["train"].height == 0:
        raise ValueError("No hay filas de train para usar como referencia.")
    por_columna = {}
    for columna in columnas:
        por_columna[columna] = {
            nombre: round(psi(partes["train"][columna], partes[nombre][columna]), 4)
            for nombre in ("valid", "test")
            if partes[nombre].height > 0
        }
    inestables = [
        c for c, valores in por_columna.items() if any(v >= umbral for v in valores.values())
    ]
    return {"umbral_aviso": umbral, "psi_vs_train": por_columna, "inestables": inestables}
