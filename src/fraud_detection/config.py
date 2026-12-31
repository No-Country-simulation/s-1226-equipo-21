"""Rutas y constantes del proyecto, definidas en un solo lugar."""

from pathlib import Path

# Raíz del repo: src/fraud_detection/config.py -> subir 2 niveles
ROOT = Path(__file__).resolve().parents[2]

# Capas de datos
DATA_DIR = ROOT / "data"
BRONZE_DIR = DATA_DIR / "bronze"
SILVER_DIR = DATA_DIR / "silver"
GOLD_DIR = DATA_DIR / "gold"

REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"

# Archivos de cada capa
BRONZE_CSV = BRONZE_DIR / "paysim.csv"
SILVER_FILE = SILVER_DIR / "transactions.parquet"
GOLD_FILE = GOLD_DIR / "features.parquet"
PREDICTIONS_FILE = GOLD_DIR / "predictions.parquet"
SILVER_REPORT = REPORTS_DIR / "silver_quality.json"
GOLD_REPORT = REPORTS_DIR / "gold_report.json"

# Split temporal de Gold: fracción de FILAS (no de steps) para train y valid;
# el resto va a test. Se corta por volumen porque la tasa de fraude por step
# no es estable (ver EDA: notebooks/01_eda_silver.ipynb).
SPLIT_TRAIN_FRAC = 0.70
SPLIT_VALID_FRAC = 0.15

# Aviso de Gold: si la tasa de fraude de un split es al menos este múltiplo de
# la de otro, el reporte lo marca. Con tasas tan distintas, la precisión y el
# PR-AUC no se pueden comparar entre splits (ver docs/evaluacion_split.md).
SPLIT_RATE_WARN_RATIO = 2.0

# Aviso de Gold: una feature cuyo PSI contra train llega a este valor en valid o
# en test cambió mucho de distribución (ver docs/features_destino.md).
FEATURE_PSI_WARN = 0.25

# Fuente
KAGGLE_DATASET = "ealaxi/paysim1"


def ensure_dirs() -> None:
    """Crea las carpetas de trabajo si no existen."""
    for d in (BRONZE_DIR, SILVER_DIR, GOLD_DIR, REPORTS_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)
