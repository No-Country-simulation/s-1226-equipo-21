"""Ejecuta el pipeline completo o una etapa.

Uso:
    python -m fraud_detection.run_pipeline            # bronze -> silver -> gold
    python -m fraud_detection.run_pipeline silver     # una sola etapa
"""

import sys

from fraud_detection.config import ensure_dirs
from fraud_detection.pipeline import bronze, gold, score, silver

STAGES = {"bronze": bronze.run, "silver": silver.run, "gold": gold.run, "score": score.run}
DEFAULT = ["bronze", "silver", "gold"]


def main(args: list[str]) -> None:
    ensure_dirs()
    for name in args or DEFAULT:
        if name not in STAGES:
            sys.exit(f"Etapa desconocida: {name}. Opciones: {', '.join(STAGES)}")
        print(f"==> {name}")
        STAGES[name]()


if __name__ == "__main__":
    main(sys.argv[1:])
