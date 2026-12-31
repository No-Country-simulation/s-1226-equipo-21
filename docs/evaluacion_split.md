# Evaluación: qué pasa con el split temporal y cómo medir el modelo

**Fecha:** 30/12/2026
**Datos:** corrida completa del pipeline sobre PaySim, rama `feature/gold`
**Decisiones relacionadas:** #10, #14, #15 y #16 en [`decisiones.md`](decisiones.md)

Este documento explica un hallazgo sobre el split de Gold, por qué afecta la forma de
evaluar el modelo y qué cambia en el código para tenerlo en cuenta.

---

## 1. Resumen

- El split temporal por volumen deja a **test con 5,25 veces la tasa de fraude de train**
  (0,98% contra 0,19%) y 7,18 veces la de valid.
- El split **no está mal**: sigue siendo temporal y no usa información del futuro. Lo que
  cambia es cómo hay que leer las métricas.
- La **precisión y el PR-AUC dependen de la tasa de fraude**. No sirven para comparar valid
  contra test ni para fijar los umbrales de Aprobada / Revisión manual / Bloqueada.
- Gold ahora **avisa** de esta diferencia, y hay un módulo nuevo (`evaluation.py`) para
  evaluar con ventanas de tiempo y umbrales por falsos positivos.
- `features.parquet` **no cambia**: mismas filas, mismas columnas, mismo split.

---

## 2. Qué encontramos

Salida de `python -m fraud_detection.run_pipeline` sobre el dataset completo:

| Split | Filas | Steps | Fraudes | Tasa de fraude | Filas por step | Fraudes por step |
|---|---|---|---|---|---|---|
| train | 1.951.892 (70,5%) | 1–323 (323) | 3.640 (44,4%) | 0,1865% | 6.043 | 11,27 |
| valid | 410.437 (14,8%) | 324–377 (54) | 560 (6,8%) | 0,1364% | 7.601 | 10,37 |
| test | 408.064 (14,7%) | 378–743 (366) | 3.997 (48,8%) | 0,9795% | 1.115 | 10,92 |

Las dos últimas columnas explican todo:

- El **fraude llega a ritmo constante**: alrededor de 11 casos por hora en los tres splits.
- Las **operaciones legítimas no**: en el período de test hay menos de una quinta parte de
  las filas por hora que en train.

Como el corte se hace por cantidad de filas, test necesita 366 horas para juntar su 15%.
En esas horas entra casi la mitad del fraude del dataset.

---

## 3. Por qué importa

### La precisión cambia aunque el modelo sea el mismo

La precisión se puede escribir en función del recall, de la tasa de falsos positivos (fpr)
y de la tasa de fraude:

```
precisión = recall × tasa / (recall × tasa + fpr × (1 − tasa))
```

Ejemplo con valores supuestos (recall 0,80 y fpr 0,001, es decir 1 falso positivo cada
1.000 legítimas) y las tasas reales de cada split:

| Split | Tasa de fraude | Precisión |
|---|---|---|
| valid | 0,1364% | 52,2% |
| test | 0,9795% | 88,8% |

El modelo y el umbral son los mismos. La precisión sube casi 37 puntos solo porque en test
hay más fraude para encontrar. Lo mismo le pasa al PR-AUC.

### Valid es una ventana muy corta

- Son 54 horas (2,25 días) y 560 fraudes. Un recall de 0,80 medido ahí tiene un margen de
  ±3,3 puntos (intervalo de 95%, aproximación normal).
- Además, valid no se parece del todo al resto. El percentil 99 del monto de las
  transacciones legítimas es 4.760.989 en valid, contra 2.212.214 en train y 2.449.154
  en test.

Ejemplo medido, usando solo `amount` como score: el umbral que da 1% de falsos positivos
en valid (monto mayor a 4.761.603,96) da 0,33% en train y 0,19% en test. Un umbral
ajustado sobre dos días puede no significar lo mismo en otro período.

---

## 4. Qué cambia en el código

| Archivo | Cambio |
|---|---|
| `src/fraud_detection/config.py` | Nueva constante `SPLIT_RATE_WARN_RATIO = 2.0` |
| `src/fraud_detection/pipeline/gold.py` | `resumen_splits` agrega `steps`, `filas_por_step` y `fraudes_por_step`. Nueva función `comparar_tasas`. El reporte suma la clave `comparacion_tasas` y la consola muestra un aviso |
| `src/fraud_detection/evaluation.py` | Módulo nuevo (ver sección 5) |
| `tests/test_gold.py` | 4 tests nuevos |
| `tests/test_evaluation.py` | 10 tests nuevos |

Con esto `pytest` pasa de 21 a 35 tests.

Al correr Gold, después de las líneas de cada split aparece:

```
[gold] AVISO: la tasa de fraude de test es 7.18 veces la de valid (umbral 2.0).
[gold]        No comparar precisión ni PR-AUC entre splits. Ver docs/evaluacion_split.md
```

Y en `reports/gold_report.json`:

```json
"comparacion_tasas": {
  "razon_vs_train": {"valid": 0.73, "test": 5.25},
  "razon_max_min": 7.18,
  "split_tasa_max": "test",
  "split_tasa_min": "valid",
  "splits_sin_fraude": [],
  "umbral_aviso": 2.0,
  "aviso": true
}
```

**Lo que no cambia:** `construir_gold` no se tocó. `data/gold/features.parquet` sale
idéntico, así que nada de lo que ya se haya hecho sobre Gold queda invalidado.

---

## 5. Cómo evaluar: `fraud_detection.evaluation`

Convenciones del módulo: una transacción es alerta si `score > umbral`, y todas las tasas
son fracciones entre 0 y 1.

| Función | Para qué |
|---|---|
| `folds_temporales(df, n_folds=4)` | Define ventanas de tiempo crecientes dentro de train + valid. Test no se usa nunca |
| `partir_fold(df, fold)` | Devuelve `(train, valid)` de un fold |
| `umbral_para_fpr(y, score, fpr_objetivo)` | Umbral que deja pasar como mucho esa fracción de falsos positivos |
| `metricas_a_umbral(y, score, umbral)` | Recall, fpr, alertas cada 1.000, precisión y la tasa de fraude del conjunto |
| `precision_esperada(recall, fpr, tasa_fraude)` | La fórmula de la sección 3, para llevar un resultado a otra tasa de fraude |

### Las ventanas de tiempo

Con los valores por defecto, cada bloque de validación mide lo mismo que el valid actual
(54 horas) y el último fold es exactamente el train/valid de Gold:

| Fold | Entrena con steps | Valida con steps | Filas de validación | Fraudes | Tasa de fraude |
|---|---|---|---|---|---|
| 1 | 1–161 | 162–215 | 448.743 | 576 | 0,1284% |
| 2 | 1–215 | 216–269 | 355.520 | 599 | 0,1685% |
| 3 | 1–269 | 270–323 | 370.976 | 611 | 0,1647% |
| 4 | 1–323 | 324–377 | 410.437 | 560 | 0,1364% |

Dentro de train + valid la tasa de fraude es parecida entre bloques, así que los cuatro
resultados se pueden promediar y comparar. Si un modelo gana en un fold y pierde en otros,
la diferencia era ruido.

### Ejemplo de uso

`modelo` es cualquier clasificador con `fit` y `predict_proba` (por ejemplo, de
scikit-learn o LightGBM). `FPR` es la fracción de legítimas que se acepta marcar.

```python
import polars as pl

from fraud_detection import evaluation as ev
from fraud_detection.config import GOLD_FILE
from fraud_detection.schemas import FEATURE_SETS, GOLD_TARGET

df = pl.read_parquet(GOLD_FILE)
features = FEATURE_SETS["sin_saldos"]
FPR = 0.001  # 1 falso positivo cada 1.000 legítimas

# 1) Elegir modelo: recall a falsos positivos fijos, en varias ventanas de tiempo
for fold in ev.folds_temporales(df, n_folds=4):
    train, valid = ev.partir_fold(df, fold)
    modelo.fit(train[features].to_numpy(), train[GOLD_TARGET].to_numpy())
    score = modelo.predict_proba(valid[features].to_numpy())[:, 1]
    umbral = ev.umbral_para_fpr(valid[GOLD_TARGET], score, FPR)
    m = ev.metricas_a_umbral(valid[GOLD_TARGET], score, umbral)
    print(fold["fold"], round(m["recall"], 3), round(m["alertas_por_1000"], 2))

# 2) Con el modelo elegido: el umbral se fija en valid y test se mide UNA sola vez
train = df.filter(pl.col("split") == "train")
valid = df.filter(pl.col("split") == "valid")
test = df.filter(pl.col("split") == "test")

modelo.fit(train[features].to_numpy(), train[GOLD_TARGET].to_numpy())
score_valid = modelo.predict_proba(valid[features].to_numpy())[:, 1]
score_test = modelo.predict_proba(test[features].to_numpy())[:, 1]

umbral = ev.umbral_para_fpr(valid[GOLD_TARGET], score_valid, FPR)
print(ev.metricas_a_umbral(test[GOLD_TARGET], score_test, umbral))
```

Con `con_saldos_previos`, `ratio_amount_oldOrg` tiene nulos (cuando el saldo de origen es 0)
que pasan a `NaN`: hay que usar un modelo que los acepte o definir cómo imputarlos.

Al reportar el resultado de test, incluir siempre `tasa_fraude` y `fpr` junto al recall y
la precisión. El fpr medido en test puede diferir del objetivo fijado en valid.

---

## 6. Un ejemplo real sin modelo: la regla de vaciado de cuenta

Para probar el módulo se usó como "modelo" la columna `is_emptying_account` de Gold
(1 si el monto es igual al saldo de origen). El resultado, por split:

| Split | Fraudes | Detectados | Falsos positivos | Recall | Alertas cada 1.000 |
|---|---|---|---|---|---|
| train | 3.640 | 3.567 | 0 | 97,99% | 1,83 |
| valid | 560 | 555 | 0 | 99,11% | 1,35 |
| test | 3.997 | 3.896 | 0 | 97,47% | 9,55 |

Dos lecturas:

1. **Sobre el split.** Es la misma regla, con casi el mismo recall, y en test genera cinco
   veces más alertas cada 1.000 transacciones que en train. La carga de trabajo de quien
   revisa depende del período, no solo del modelo.

2. **Sobre los saldos.** Una regla de una línea detecta 8.018 de los 8.197 fraudes de Gold
   (97,82%) sin un solo falso positivo en 2.770.393 transacciones. En comparación,
   `isFlaggedFraud` detecta 16. Esto no es una señal de negocio: es cómo PaySim simula el
   fraude (intenta vaciar la cuenta) y las operaciones legítimas (en este dataset ninguna
   coincide con el saldo). Es esperable que cualquier modelo entrenado con
   `con_saldos_previos` dé métricas casi perfectas por este motivo.

---

## 7. Decisiones que quedan para el equipo

| Tema | Propuesta | Quién |
|---|---|---|
| Línea de base | Sumar la regla de vaciado de cuenta junto a `isFlaggedFraud`. Si el modelo no le gana, no aporta | DS |
| Resultado principal | Presentar `sin_saldos` como el resultado del modelo y `con_saldos_previos` como cota superior, explicando el punto 2 de la sección 6 | DS |
| Umbrales de las tres categorías | Fijarlos por falsos positivos o por alertas cada 1.000, no por precisión. Falta definir los valores | DS + negocio |
| Métricas de `metrics.json` | Agregar recall a fpr fijo, alertas cada 1.000 y la tasa de fraude del split | DS |
| Dashboard | Mostrar la tasa de fraude del período junto a las métricas | Dashboard |

---

## 8. Cómo reproducir estos números

```bash
python -m pip install -e ".[dev]"
pytest                                    # 35 passed
python -m fraud_detection.run_pipeline    # imprime los splits y el aviso
```

Los números de las secciones 2 y 4 salen de la consola y de `reports/gold_report.json`.
Los de las secciones 5 y 6 salen de aplicar las funciones de `evaluation.py` sobre
`data/gold/features.parquet`.
