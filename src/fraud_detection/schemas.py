"""Esquemas de validación (Pandera) y tipos explícitos de cada capa.

Acá vive la *única* definición de cómo son los datos: qué columnas hay, de qué
tipo y qué valores son aceptables. Silver lee el CSV con estos tipos y después
valida con el esquema; si algo no cumple, el pipeline se detiene.
"""

import pandera.polars as pa
import polars as pl

# Los 5 tipos de transacción que documenta PaySim.
TRANSACTION_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

# Las 11 columnas del CSV original, en orden, con su tipo explícito.
# No se deja que Polars adivine: si el CSV cambia, queremos que falle acá y no
# que cada persona del equipo lea tipos distintos.
# `type` se lee como texto y recién se convierte a Enum después de validar, para
# que un valor inesperado dé un error claro de Pandera en vez de romper la lectura.
BRONZE_DTYPES: dict[str, pl.DataType] = {
    "step": pl.Int32,
    "type": pl.String,
    "amount": pl.Float64,
    "nameOrig": pl.String,
    "oldbalanceOrg": pl.Float64,
    "newbalanceOrig": pl.Float64,
    "nameDest": pl.String,
    "oldbalanceDest": pl.Float64,
    "newbalanceDest": pl.Float64,
    "isFraud": pl.Int8,
    "isFlaggedFraud": pl.Int8,
}

BRONZE_COLUMNS = list(BRONZE_DTYPES)

# Esquema de validación de Silver (sobre las 11 columnas originales).
# strict="filter" no se usa: queremos que sobren o falten columnas sea un error.
silver_schema = pa.DataFrameSchema(
    {
        "step": pa.Column(pl.Int32, pa.Check.ge(1), nullable=False),
        "type": pa.Column(pl.String, pa.Check.isin(TRANSACTION_TYPES), nullable=False),
        "amount": pa.Column(pl.Float64, pa.Check.ge(0), nullable=False),
        "nameOrig": pa.Column(pl.String, nullable=False),
        "oldbalanceOrg": pa.Column(pl.Float64, pa.Check.ge(0), nullable=False),
        "newbalanceOrig": pa.Column(pl.Float64, pa.Check.ge(0), nullable=False),
        "nameDest": pa.Column(pl.String, nullable=False),
        "oldbalanceDest": pa.Column(pl.Float64, pa.Check.ge(0), nullable=False),
        "newbalanceDest": pa.Column(pl.Float64, pa.Check.ge(0), nullable=False),
        "isFraud": pa.Column(pl.Int8, pa.Check.isin([0, 1]), nullable=False),
        "isFlaggedFraud": pa.Column(pl.Int8, pa.Check.isin([0, 1]), nullable=False),
    },
    strict=True,  # ni una columna de más ni una de menos
    ordered=True,  # y en el orden esperado
    name="silver_transactions",
)


# ---------------------------------------------------------------------------
# Gold
# ---------------------------------------------------------------------------

# Tipos donde está el 100% del fraude (silver_quality.json + EDA). Gold solo
# conserva estos; el resto se aprueba por regla de negocio fuera del modelo.
GOLD_TRANSACTION_TYPES = ["CASH_OUT", "TRANSFER"]

SPLITS = ["train", "valid", "test"]

# Conjuntos de features. Los Data Scientists entrenan con uno u otro y comparan.
# Ninguno usa saldos POSTERIORES a la transacción (newbalance*), que ni siquiera
# se copian a Gold. El conjunto "con_saldos_previos" usa oldbalanceOrg y
# oldbalanceDest, que la descripción oficial de PaySim también advierte no usar:
# por eso es un conjunto aparte (decisión #2 en docs/decisiones.md).
FEATURE_SETS: dict[str, list[str]] = {
    "sin_saldos": [
        "amount",
        "is_transfer",
        "hour_of_day",
        "dest_prev_tx",
        "dest_is_new",
    ],
    "con_saldos_previos": [
        "amount",
        "is_transfer",
        "hour_of_day",
        "dest_prev_tx",
        "dest_is_new",
        "oldbalanceOrg",
        "oldbalanceDest",
        "ratio_amount_oldOrg",
        "is_emptying_account",
        "orig_balance_zero",
        "dest_balance_zero",
    ],
}

# Columnas que NO son features: identificación, split, línea de base y target.
GOLD_META_COLUMNS = ["tx_id", "step", "split"]
GOLD_BASELINE_COLUMN = "isFlaggedFraud"  # la regla actual; solo para comparar
GOLD_TARGET = "isFraud"

GOLD_COLUMNS = [
    *GOLD_META_COLUMNS,
    *FEATURE_SETS["con_saldos_previos"],
    GOLD_BASELINE_COLUMN,
    GOLD_TARGET,
]

gold_schema = pa.DataFrameSchema(
    {
        "tx_id": pa.Column(pl.Int64, unique=True, nullable=False),
        "step": pa.Column(pl.Int32, pa.Check.ge(1), nullable=False),
        "split": pa.Column(pl.String, pa.Check.isin(SPLITS), nullable=False),
        "amount": pa.Column(pl.Float64, pa.Check.gt(0), nullable=False),
        "is_transfer": pa.Column(pl.Int8, pa.Check.isin([0, 1]), nullable=False),
        "hour_of_day": pa.Column(pl.Int8, pa.Check.in_range(0, 23), nullable=False),
        "dest_prev_tx": pa.Column(pl.Int32, pa.Check.ge(0), nullable=False),
        "dest_is_new": pa.Column(pl.Int8, pa.Check.isin([0, 1]), nullable=False),
        "oldbalanceOrg": pa.Column(pl.Float64, pa.Check.ge(0), nullable=False),
        "oldbalanceDest": pa.Column(pl.Float64, pa.Check.ge(0), nullable=False),
        # nulo cuando oldbalanceOrg == 0 (no se puede dividir); ver orig_balance_zero
        "ratio_amount_oldOrg": pa.Column(pl.Float64, pa.Check.gt(0), nullable=True),
        "is_emptying_account": pa.Column(pl.Int8, pa.Check.isin([0, 1]), nullable=False),
        "orig_balance_zero": pa.Column(pl.Int8, pa.Check.isin([0, 1]), nullable=False),
        "dest_balance_zero": pa.Column(pl.Int8, pa.Check.isin([0, 1]), nullable=False),
        "isFlaggedFraud": pa.Column(pl.Int8, pa.Check.isin([0, 1]), nullable=False),
        "isFraud": pa.Column(pl.Int8, pa.Check.isin([0, 1]), nullable=False),
    },
    strict=True,
    ordered=True,
    name="gold_features",
)
