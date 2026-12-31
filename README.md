# Detección de Fraude Transaccional — Pipeline de datos

Proyecto de NoCountry: sistema que clasifica transacciones de una fintech en
**Aprobada**, **Revisión manual** o **Bloqueada**, y explica el motivo principal de cada alerta.

Este repositorio contiene el pipeline de datos (rol: Data Engineer).

## Arquitectura

```
Kaggle (ealaxi/paysim1)
  │ bronze  → CSV crudo, sin modificar
  ▼
data/bronze/paysim.csv
  │ silver  → tipos, validación, tx_id, reporte de calidad
  ▼
data/silver/transactions.parquet
  │ gold    → features acordadas + split temporal
  ▼
data/gold/features.parquet → modelo (DS) → data/gold/predictions.parquet → dashboard
```

## Stack

Python · Polars · Pandera · DuckDB · Parquet · pytest · ruff

## Cómo correrlo

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Mac/Linux: source .venv/bin/activate
pip install -e ".[dev]"

python -m fraud_detection.run_pipeline          # pipeline completo
python -m fraud_detection.run_pipeline silver   # una etapa
pytest                                          # tests
ruff check .                                    # linter
```

## Estructura

```
├── src/fraud_detection/   # código del pipeline (paquete instalable)
│   ├── config.py          # rutas y constantes
│   ├── schemas.py         # validaciones Pandera
│   ├── run_pipeline.py    # punto de entrada
│   ├── evaluation.py      # ventanas de tiempo, umbrales y métricas para evaluar
│   └── pipeline/          # bronze, silver, gold, score
├── tests/                 # tests automáticos
├── data/                  # bronze / silver / gold (no versionado)
├── docs/                  # diccionario de datos y decisiones
├── notebooks/             # EDA
├── reports/               # reportes de calidad
├── models/                # artefactos del modelo
└── dashboard/             # app del dashboard
```

## Documentación

- [Diccionario de datos](docs/data_dictionary.md)
- [Decisiones y supuestos](docs/decisiones.md)
- [Evaluación: el split temporal y cómo medir el modelo](docs/evaluacion_split.md)
- [Variables de actividad del destino: qué aportan](docs/features_destino.md)
