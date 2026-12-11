"""Bronze: descarga PaySim desde Kaggle y guarda el CSV crudo, sin modificarlo.

- Idempotente: si el CSV ya existe, no vuelve a descargar.
- Escritura atómica: copia a un .tmp y recién al final lo renombra,
  así nunca queda un CSV a medio copiar si se corta el proceso.
- Deja un _metadata.json con el origen y la fecha (trazabilidad).
"""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import kagglehub

from fraud_detection.config import BRONZE_CSV, BRONZE_DIR, KAGGLE_DATASET

METADATA_FILE = BRONZE_DIR / "_metadata.json"


def _find_csv(folder: Path) -> Path:
    """Busca el único CSV dentro de la carpeta que descargó kagglehub."""
    csvs = list(folder.rglob("*.csv"))
    if len(csvs) != 1:
        raise FileNotFoundError(f"Se esperaba 1 CSV en {folder} y se encontraron {len(csvs)}")
    return csvs[0]


def run(force: bool = False) -> Path:
    """Descarga el dataset si no existe en Bronze y devuelve la ruta del CSV."""
    if BRONZE_CSV.exists() and BRONZE_CSV.stat().st_size > 0 and not force:
        print(f"[bronze] {BRONZE_CSV.name} ya existe. No se descarga de nuevo.")
        return BRONZE_CSV

    print(f"[bronze] Descargando '{KAGGLE_DATASET}' desde Kaggle...")
    download_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    source_csv = _find_csv(download_dir)

    tmp_file = BRONZE_CSV.with_suffix(".csv.tmp")
    shutil.copy2(source_csv, tmp_file)
    tmp_file.replace(BRONZE_CSV)

    size_mb = BRONZE_CSV.stat().st_size / 1_000_000
    metadata = {
        "source": f"https://www.kaggle.com/datasets/{KAGGLE_DATASET}",
        "original_filename": source_csv.name,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "size_mb": round(size_mb, 1),
    }
    METADATA_FILE.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"[bronze] Listo: {BRONZE_CSV} ({size_mb:.1f} MB)")
    return BRONZE_CSV

if __name__ == "__main__":
    run()