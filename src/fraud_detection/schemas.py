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
