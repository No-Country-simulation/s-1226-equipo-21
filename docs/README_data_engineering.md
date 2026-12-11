# Data Engineering — Bitácora y decisiones

**Rol:** Data Engineer
**Última actualización:** 08/12/2026

Este documento explica **qué hice, en qué orden y por qué**, para que cualquiera del equipo
pueda entender la base del proyecto, reproducirla en su computadora y saber qué viene después.

---

## 1. Resumen rápido

| Qué | Estado |
|---|---|
| Elección del dataset (PaySim) | ✅ Hecho |
| Arquitectura del pipeline (Bronze → Silver → Gold) | ✅ Definida |
| Estructura del repositorio + entorno + `.gitignore` | ✅ Hecho y subido a `main` |
| Estrategia de ramas (`main` / `develop` / `feature/*`) | ✅ Definida |
| **Bronze**: descarga automática desde Kaggle | 🔄 En curso (rama `feature/bronze`) |
| Silver: limpieza, validación y reporte de calidad | ⏳ Próximo |
| Gold: features + split temporal | ⏳ Después del EDA |
| Score: predicciones para el dashboard | ⏳ Cuando exista el modelo |

---

## 2. Cómo levantar el proyecto en tu computadora

Requisitos: Python 3.10 o superior y Git.

```powershell
git clone <URL-del-repo>
cd s-1226-equipo-21

python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Mac / Linux

python -m pip install -e ".[dev]"
pytest                            # tiene que dar: 2 passed
```

En VS Code: `Ctrl + Shift + P` → **Python: Select Interpreter** → elegir el de `.venv`.

### Problemas comunes que ya nos pasaron

| Error | Causa | Solución |
|---|---|---|
| `neither 'setup.py' nor 'pyproject.toml' found` | Estás en una carpeta que no es la raíz del repo (por ejemplo, el zip se descomprimió en una subcarpeta) | Ubicarte en la carpeta donde está `pyproject.toml` |
| `Fatal error in launcher: Unable to create process...` | El `.venv` se creó en otra ruta y se movió. Los entornos virtuales **no se pueden mover** | Borrar `.venv` y crearlo de nuevo |
| Al apretar ▶ en un archivo no pasa nada | El archivo define funciones pero no las ejecuta | Usar `python -m fraud_detection.run_pipeline <etapa>` |

> Tip: usar `python -m pip` en lugar de `pip` asegura que se use el pip del entorno activo.

---

## 3. Por qué PaySim y no IEEE-CIS

Fuente: <https://www.kaggle.com/datasets/ealaxi/paysim1>

- Simula operaciones de **billetera digital** (`TRANSFER`, `CASH_OUT`, etc.), que es el contexto del desafío.
- Tiene el **desbalance** que pide el desafío (menos del 1% de fraude).
- Sus columnas tienen **nombres de negocio entendibles** (`amount`, `type`, saldos), lo que facilita
  que el dashboard explique las alertas a un analista no técnico. IEEE-CIS tiene cientos de
  columnas anonimizadas, difíciles de explicar.

### ⚠️ Advertencia importante del dataset

La descripción oficial de PaySim aclara que las transacciones fraudulentas fueron **canceladas por
el simulador**, y que por eso **no deben usarse** estas 4 columnas para detectar fraude:

`oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`

Si se usan sin pensarlo, el modelo puede mostrar un recall altísimo que **no es real** (*data leakage*).
**Esto es una decisión del equipo** (ver sección 8), no la tomo sola desde Data Engineering.

Ojo con los nombres: es `oldbalanceOrg` (sin "i") pero `newbalanceOrig` (con "i").

---

## 4. Arquitectura del pipeline

```
Kaggle (ealaxi/paysim1)
   │  bronze  → descarga y copia el CSV, SIN modificarlo
   ▼
data/bronze/paysim.csv
   │  silver  → tipos, validación, tx_id, orden por step, reporte de calidad
   ▼
data/silver/transactions.parquet     ← Data Analysts consultan acá (DuckDB)
   │  gold    → features acordadas + columna split + isFraud
   ▼
data/gold/features.parquet           ← Data Scientists entrenan acá
   │  (DS) modelo + umbrales + SHAP
   │  score   → aplica el modelo a todas las transacciones
   ▼
data/gold/predictions.parquet        ← el dashboard lee esto + Silver (unidos por tx_id)
```

### Por qué cada capa

| Capa | Qué contiene | Por qué existe |
|---|---|---|
| **Bronze** | El CSV original, intacto | Si algo sale mal después, siempre se puede reconstruir todo desde acá sin volver a descargar |
| **Silver** | Datos limpios y validados, en Parquet | Una sola versión confiable de los datos para todo el equipo. Parquet es más rápido y liviano que CSV |
| **Gold** | Features listas para el modelo + split | Todas las features definidas **en un solo lugar**, y todos evalúan sobre el **mismo** test |
| **Score** | Predicciones con categoría y motivo | Es lo que consume el dashboard |

### Decisiones de diseño clave

- **`tx_id` en Silver:** PaySim no trae un ID de transacción. Sin un ID no se pueden unir las
  predicciones con la transacción original, y el dashboard no podría explicar *esa* alerta.
- **Features solo en Gold:** Silver son "los datos tal cual son"; Gold son "las features que
  acordamos". Si una feature se define en dos lugares, cada cambio hay que hacerlo dos veces.
- **Split temporal (por `step`) definido una sola vez en Gold:** si cada DS hace su propio corte,
  las métricas no se pueden comparar. Además, un corte aleatorio usaría información "del futuro".
- **Sin FastAPI por ahora:** el desafío pide un **dashboard**. Un scoring por lotes que genera
  `predictions.parquet` alcanza para el MVP y la demo. La API se suma solo si sobra tiempo.
- **Sin muestra estratificada:** con DuckDB se puede consultar el Parquet completo sin llenar la RAM.
- **Sin herramientas extra** (orquestadores, colas, cloud) hasta tener Silver y Gold andando en local.

---

## 5. Estructura del repositorio

```
s-1226-equipo-21/
├── pyproject.toml          # dependencias y configuración (estándar actual de Python)
├── README.md               # descripción general del proyecto
├── .gitignore              # excluye datos, .venv y credenciales
├── src/fraud_detection/    # código del pipeline, como paquete instalable
│   ├── config.py           # rutas y constantes en UN solo lugar
│   ├── schemas.py          # validaciones (Pandera)
│   ├── run_pipeline.py     # punto de entrada: corre todo o una etapa
│   └── pipeline/
│       ├── bronze.py
│       ├── silver.py
│       ├── gold.py
│       └── score.py
├── tests/                  # tests automáticos (pytest)
├── docs/                   # diccionario de datos, decisiones y esta bitácora
├── data/bronze|silver|gold # NO se sube a GitHub
├── notebooks/              # EDA
├── reports/                # reportes de calidad
├── models/                 # artefactos del modelo
└── dashboard/              # app del dashboard
```

### Por qué esta estructura

- **Código en `src/` como paquete:** se importa igual desde scripts, tests y notebooks, sin
  errores de imports según desde dónde se ejecute.
- **`pyproject.toml`:** reúne dependencias, versión de Python, linter y tests en un solo archivo.
- **`config.py`:** si cambia una carpeta, se corrige en un solo lugar y no en cada script.
- **Un solo comando para correr el pipeline:** cualquiera del equipo lo ejecuta igual.
- **Tests y linter desde el día 1** (`pytest`, `ruff`).
- Los módulos se llaman `bronze.py` y no `01_bronze.py` porque en Python un módulo que empieza
  con número no se puede importar. El orden lo define `run_pipeline.py`.

### Stack

| Herramienta | Para qué |
|---|---|
| Python | Lenguaje del proyecto |
| kagglehub | Descarga oficial del dataset desde Kaggle |
| Polars | Procesamiento rápido de millones de filas |
| Pandera | Validación de esquema (tipos, nulos, rangos) |
| DuckDB | Consultas SQL sobre Parquet sin cargar todo en memoria |
| Parquet | Formato de almacenamiento columnar, liviano y rápido |
| pytest / ruff | Tests y calidad de código |

---

## 6. ¿Por qué los datos no están en GitHub?

El dataset tiene ~6,3 millones de filas y pesa varios cientos de MB: GitHub no lo acepta y,
además, no es buena práctica versionar datos.

**Lo que se versiona es el código que descarga los datos.** Cada persona clona el repo, corre un
comando y obtiene exactamente los mismos datos en su computadora:

```
GitHub (código) ──clone──► tu PC ──bronze──► Kaggle ──► data/bronze/paysim.csv
                                                         (queda solo en tu PC)
```

El `.gitignore` excluye `data/` (salvo los `.gitkeep`, que mantienen la estructura de carpetas),
`.venv/`, `kaggle.json` y `.env`.

---

## 7. Etapa Bronze (en curso)

Archivo: `src/fraud_detection/pipeline/bronze.py`

```powershell
python -m fraud_detection.run_pipeline bronze
```

| Característica | Qué hace | Por qué |
|---|---|---|
| **Idempotente** | Si el CSV ya existe, no descarga de nuevo | Correrlo 10 veces da el mismo resultado que correrlo una vez |
| **Busca el CSV automáticamente** | No depende del nombre original del archivo | El nombre que trae Kaggle es largo y podría cambiar |
| **Escritura atómica** | Copia a un `.tmp` y recién al final lo renombra | Si se corta a la mitad, no queda un CSV roto que parezca válido |
| **`_metadata.json`** | Guarda origen, nombre original, fecha y tamaño | Trazabilidad: se sabe de dónde y cuándo salió el dato |

### Credenciales de Kaggle

Si la descarga da error 401 o 403:

1. kaggle.com → foto de perfil → **Settings** → **API** → **Create New Token**.
2. Guardar el `kaggle.json` en `C:\Users\<usuario>\.kaggle\kaggle.json`
   (Mac/Linux: `~/.kaggle/kaggle.json`).
3. **Nunca subir ese archivo a GitHub** (ya está en el `.gitignore`).

> kagglehub guarda además una copia en caché (`~/.cache/kagglehub`). Si falta espacio, se puede
> borrar esa caché una vez que exista `data/bronze/paysim.csv`.

---

## 8. Decisiones pendientes (necesito al equipo)

| # | Tema | Con quién | Por qué importa |
|---|---|---|---|
| 1 | ¿Usamos las 4 columnas de saldo? Opción sugerida: entrenar con y sin ellas y comparar el recall | Data Scientists | Riesgo de *data leakage* (ver sección 3) |
| 2 | ¿El 100% del fraude está en `TRANSFER` y `CASH_OUT`? Si filtramos, el dashboard tiene que mostrar los otros tipos como "Aprobada por regla" | Data Analysts | Define qué filas entran al modelo |
| 3 | ¿Qué hacemos con las filas con `amount == 0`? Silver las va a **contar**, no a borrar | Data Analysts | Decisión de negocio, no técnica |
| 4 | Definición exacta de features (`is_night`, ratio monto/saldo, cuenta vaciada, destino `C`/`M`) | Data Analysts + Data Scientists | `is_night` es un **supuesto**: el dataset no documenta a qué hora empieza el `step` 1 |
| 5 | `isFlaggedFraud` se excluye de las features y se usa solo para comparar contra la regla existente | Data Scientists | Es la marca de la regla del simulador, no un dato del cliente |

Las decisiones que se tomen se registran en [`docs/decisiones.md`](decisiones.md).

---

## 9. Contrato de datos entre roles

Para que cada uno pueda trabajar sin esperar al otro, acordamos **qué archivo entrega cada rol**:

**Data Engineering → Data Scientists:** `data/gold/features.parquet`

| Columna | Descripción |
|---|---|
| `tx_id` | ID para unir con Silver |
| `step` | Trazabilidad temporal |
| `split` | `train` / `valid` / `test`, por rangos de `step` |
| features acordadas | Calculadas fila por fila |
| `isFraud` | Variable objetivo |

> Regla: cualquier escalado, encoding o SMOTE se ajusta **solo con `train`**.

**Data Scientists → Dashboard:** en `models/`

- `model.joblib`
- `feature_list.json` (orden exacto de las features)
- `thresholds.json` (umbrales para Aprobada / Revisión manual / Bloqueada)
- `metrics.json` (precision, recall y AUC-ROC sobre `test`)

**Score → Dashboard:** `data/gold/predictions.parquet`
con `tx_id`, `score`, `category`, `top_factor`, `top_factor_text`.

---

## 10. Flujo de trabajo con Git

```
main        ← versión estable (solo entra por Pull Request)
 └── develop      ← integración del trabajo del equipo
      └── feature/<tarea>   ← cada tarea en su propia rama
```

```powershell
git checkout develop
git pull
git checkout -b feature/mi-tarea
# ... trabajo ...
git add .
git commit -m "feat(silver): validación de esquema"
git push -u origin feature/mi-tarea
# luego abrir un Pull Request hacia develop en GitHub
```

Antes de cada commit, revisar con `git status` que **no** aparezcan `.venv/`, archivos `.csv`
ni `kaggle.json`.

---

## 11. Próximos pasos

1. Terminar y verificar **Bronze** (descarga + idempotencia) → PR a `develop`.
2. **Silver:** tipos explícitos, validación con Pandera, `tx_id`, orden por `step` y
   `reports/silver_quality.json` (filas, nulos, `amount == 0`, duplicados, % de fraude).
3. Completar `docs/data_dictionary.md` con las 11 columnas.
4. Con los resultados de Silver, cerrar las decisiones pendientes de la sección 8.
5. **Gold**, después del EDA de los Data Analysts.
