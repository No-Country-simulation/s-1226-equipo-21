# Modelado de detección de fraude: qué se hizo, hallazgos y decisiones

Equipo 21, simulación NoCountry: sistema de detección de fraude transaccional (PaySim). Informe del trabajo de modelado de Julieta (dupla con regresión logística y árbol de decisión), al 30 de diciembre de 2026.

## 1. Alcance

Este informe cubre **solo el modelado**: cómo se planteó, qué se entrenó y evaluó, qué resultados dio y qué se decidió o falta decidir.

- **Insumo de otros roles:** los datos de entrada (Gold) los construyó el Data Engineer.
- **Fuera de este informe:** el trabajo de la otra dupla de Data Science (boosting), el EDA de los analistas y el dashboard.

## 2. Resumen

- El mejor modelo es un **árbol de decisión ajustado** (profundidad 16, hoja mínima 10) con saldos previos y sin las columnas que marcan la cuenta vaciada. En test llega a **AUC-PR 0,85, recall 71,6 % y precisión 93,7 %**, con el umbral elegido en valid. Con los hiperparámetros iniciales daba recall 45 %.
- Ese recall supera el criterio de éxito (> 70 %) en test, pero **no en valid** (67,7 %), así que el margen es corto.
- **Advertencia:** el árbol mejora porque, siendo más profundo, aproxima mejor la señal de cuenta vaciada con `oldbalanceOrg` y `amount` (89 % de su importancia). El 71,6 % sigue apoyándose en un patrón propio del simulador.
- Con la variable `is_emptying_account` los modelos dan AUC-PR de 1,00, pero es un artefacto de PaySim: todo fraude vacía la cuenta de origen y ninguna transacción legítima lo hace.
- La regresión logística no mejora con el ajuste (mejor caso: recall 27 %), porque no puede expresar "monto igual al saldo" con las variables disponibles.
- La tasa de fraude cambia entre splits (0,19 % en train, 0,14 % en valid, 0,98 % en test), así que un umbral fijado en valid no se traslada bien a test.
- Hay decisiones abiertas para el equipo (sección 8).

## 3. Qué se hizo en el modelado, de principio a fin

1. **Planteo del enfoque.** Se propuso entrenar dos modelos en paralelo con el mismo split y la misma evaluación, comparar tres variantes de saldos (todas las columnas, ninguna, solo las previas) y elegir el modelo final con criterios definidos de antemano. La dupla decidió trabajar con **regresión logística y árbol de decisión**.
2. **Datos de modelado.** Se generó Gold con los datos reales (rama `feature/gold`, commit `4e86e6d`; después se fusionó en `main` y, según `docs/evaluacion_split.md`, `features.parquet` no cambió) y se verificó el contrato: columnas, cantidad de filas y fraudes, y el split por tiempo (sección 4).
3. **Diseño de la evaluación.** Se fijaron reglas para no filtrar información (todo se ajusta con train, el umbral se elige en valid y test se mira una vez) y métricas adecuadas al desbalance: AUC-PR, recall, precisión y recall@top1 % (sección 5).
4. **Preprocesamiento a medida de cada modelo.** Para la logística: imputación de nulos, `log1p` y escalado en variables asimétricas, hora en seno y coseno. Para el árbol: solo imputación.
5. **Entrenamiento y comparación con hiperparámetros iniciales.** Dos modelos por tres conjuntos de features (`notebooks/03_modelado_comparacion.py`), medidos en valid y test, más la línea de base de la regla del simulador (sección 6).
6. **Control del resultado perfecto.** Con `con_saldos_previos` el AUC-PR dio 1,00. Se investigó la causa (señal de cuenta vaciada) y se agregó la variante de control `saldos_previos_sin_vaciado` (hallazgo 7.1).
7. **Análisis de errores del árbol inicial.** Se estudió qué fraudes pierde y qué falsas alarmas genera (`notebooks/04_modelado_errores.py`). Con eso se corrigió la conclusión del paso anterior: la variante de control es parcial (hallazgo 7.3).
8. **Ajuste de hiperparámetros.** Búsqueda con validación cruzada temporal dentro de train, sin usar valid ni test para elegir (`notebooks/05_modelado_tuning.py` y `notebooks/06_modelado_tuning_extendido.py`, sección 5). El árbol mejora mucho; la logística, poco (hallazgo 7.4).
9. **Documentación.** Se dejaron los resultados, los hallazgos y las decisiones abiertas con una propuesta para cada una (secciones 7 y 8).

**Qué no se hizo todavía:** agregar features nuevas, comparar con boosting, guardar los archivos del contrato (`model.joblib`, `feature_list.json`, `thresholds.json`, `metrics.json`). Los resultados salen de una corrida en una copia de trabajo aparte, sobre el Gold del commit `4e86e6d`.

## 4. Datos de entrada: Gold

Gold es el archivo `data/gold/features.parquet`. Sus decisiones, tomadas por ingeniería, que afectan al modelado:

- Solo `TRANSFER` y `CASH_OUT` (el resto no tiene fraude). Sin las 16 filas con `amount == 0`, así que el recall se calcula sobre **8.197 fraudes**, no 8.213.
- Ninguna columna posterior a la transacción (`newbalanceOrig`, `newbalanceDest`) ni los nombres de cuenta crudos. `isFlaggedFraud` viaja solo como línea de base.
- `dest_prev_tx` cuenta las transacciones que recibió antes la cuenta destino, sin mirar el futuro.
- `hour_of_day = (step - 1) % 24`, con el **supuesto** de que el step 1 es la hora 0. PaySim no lo documenta.

Resultado: **2.770.393 filas y 8.197 fraudes**, con split temporal por volumen de filas (70 / 15 / 15) y sin partir ningún step:

| Split | Steps | Filas | Fraudes | Tasa de fraude |
| --- | --- | --- | --- | --- |
| train | 1 a 323 | 1.951.892 | 3.640 | 0,19 % |
| valid | 324 a 377 | 410.437 | 560 | 0,14 % |
| test | 378 a 743 | 408.064 | 3.997 | 0,98 % |

## 5. Metodología

### Conjuntos de features

| Conjunto | Cant. | Contenido |
| --- | --- | --- |
| `sin_saldos` | 5 | `amount`, `is_transfer`, `hour_of_day`, `dest_prev_tx`, `dest_is_new` |
| `con_saldos_previos` | 11 | los anteriores más `oldbalanceOrg`, `oldbalanceDest`, `ratio_amount_oldOrg`, `is_emptying_account`, `orig_balance_zero`, `dest_balance_zero` |
| `saldos_previos_sin_vaciado` | 9 | `con_saldos_previos` sin `is_emptying_account` ni `ratio_amount_oldOrg` (variante de control) |

### Modelos

- **Regresión logística:** `class_weight="balanced"`, imputación por mediana, `log1p` y escalado en las variables asimétricas, y la hora codificada con seno y coseno.
- **Árbol de decisión:** `class_weight="balanced"`, sin escalado.
- **Hiperparámetros iniciales:** árbol con `max_depth=6` y `min_samples_leaf=200`; logística con `C=1`.
- **Línea de base:** la regla del simulador (`isFlaggedFraud`).

### Ajuste de hiperparámetros

- **Método:** validación cruzada temporal de ventana creciente dentro de train, con 3 folds sobre `step` (entrena en 1-80 y valida en 81-161; entrena en 1-161 y valida en 162-242; entrena en 1-242 y valida en 243-323). Se elige por AUC-PR promedio. Valid y test no participan en la elección.
- **Grillas:** árbol con `max_depth` en {6, 8, 10, 12} y `min_samples_leaf` en {50, 200, 500}; logística con `C` en {0,01, 0,1, 1, 10}.
- **Extensión:** en `saldos_previos_sin_vaciado` el mejor árbol quedó en el borde de la grilla, así que se agregó `max_depth` en {16, 20} y `min_samples_leaf` en {10, 20}.
- **Elegidos:**

| Features | Modelo | Elegido | AUC-PR en CV |
| --- | --- | --- | --- |
| `saldos_previos_sin_vaciado` | Árbol | `max_depth=16`, `min_samples_leaf=10` | 0,725 |
| `sin_saldos` | Árbol | `max_depth=10`, `min_samples_leaf=50` | 0,325 |
| `saldos_previos_sin_vaciado` | Logística | `C=0,01` | 0,198 |
| `sin_saldos` | Logística | `C=0,01` | 0,207 |

### Reglas de evaluación

- Todo se ajusta solo con train.
- El umbral se elige solo en valid (el que maximiza F1) y test se mira una sola vez.
- Métricas: AUC-PR, AUC-ROC, recall y precisión con el umbral de valid, y **recall@top1 %**: el recall que se obtiene revisando solo el 1 % de las filas con más score. Esta última depende menos del umbral y es más comparable cuando cambia la tasa de fraude entre splits.

## 6. Resultados en test

| Features | Modelo | Hiperparámetros | AUC-PR | Recall | Precisión | Recall@top1 % |
| --- | --- | --- | --- | --- | --- | --- |
| `sin_saldos` | Logística | `C=1` y `C=0,01` (sin cambio) | 0,35 | 20 % | 82 % | 37 % |
| `sin_saldos` | Árbol | iniciales | 0,53 | 36 % | 88 % | 51 % |
| `sin_saldos` | Árbol | ajustados | 0,56 | 32 % | 93 % | 54 % |
| `saldos_previos_sin_vaciado` | Logística | iniciales | 0,44 | 27 % | 70 % | 46 % |
| `saldos_previos_sin_vaciado` | Logística | ajustados | 0,47 | 27 % | 75 % | 47 % |
| `saldos_previos_sin_vaciado` | Árbol | iniciales | 0,67 | 45 % | 73 % | 63 % |
| `saldos_previos_sin_vaciado` | Árbol | ajustados | **0,85** | **71,6 %** | **93,7 %** | **82,9 %** |
| `con_saldos_previos` | Logística | iniciales | 1,00 | 99,6 % | 100 % | 100 % |
| `con_saldos_previos` | Árbol | iniciales | 1,00 | 97,5 % | 100 % | 100 % |
| Regla del simulador | n/a | n/a | n/a | 0,3 % | 100 % | n/a |

Los conjuntos con `con_saldos_previos` no se ajustaron, porque ya dan resultados perfectos.

En valid, el árbol ajustado da AUC-PR 0,74, recall 67,7 %, precisión 81,5 % y recall@top1 % de 84,8 %.

## 7. Hallazgos

### 7.1 La señal de cuenta vaciada resuelve el dataset

- `is_emptying_account` vale 1 en 8.018 de los 8.197 fraudes y en **ninguna** de las 2.762.196 transacciones legítimas.
- `ratio_amount_oldOrg` cae entre 0,99 y 1,01 en esos mismos 8.018 fraudes, y solo en 4.017 transacciones legítimas.
- La señal se calcula con datos previos a la operación, así que no es leakage temporal. Aun así, un patrón tan limpio es propio del simulador y no se esperaría en datos reales.

### 7.2 La tasa de fraude cambia entre splits

- Test tiene casi la mitad de los fraudes (3.997 de 8.197) y una tasa cinco veces mayor que train. Valid tiene solo 560 fraudes, pocos para elegir un umbral estable.
- Efecto observado en el árbol inicial sin vaciado: la precisión pasa de 42 % en valid a 73 % en test. Por eso los recall y precisión de un split no son comparables directamente con los de otro.

### 7.3 Análisis de errores del árbol inicial (sin vaciado, test)

Con el umbral de valid (0,9918): 1.782 aciertos (TP), 2.215 fraudes perdidos (FN), 659 falsas alarmas (FP) y 403.408 legítimas bien clasificadas (TN).

- **Todos los fraudes perdidos vacían la cuenta.** En test, 3.896 de los 3.997 fraudes vacían la cuenta, y el árbol detecta 1.782 de ellos. Sin la columna explícita, tiene que adivinar "monto igual al saldo" con cortes sobre `oldbalanceOrg` y `amount`, que suman el 91 % de su importancia (66 % y 25 %).
- **Detecta bien los fraudes grandes.** Monto mediano de los aciertos: 1,46 millones. De los fraudes perdidos: 305 mil. De las falsas alarmas: 52 mil.
- **Por segmento:** el recall es mayor con destino nuevo (50 % contra 35 %) y con saldo de destino en cero (50 % contra 34 %). Por tramo de hora relativa baja de 58 % (horas 0 a 5) a 36 % (horas 18 a 23), probablemente un artefacto del simulador.
- **Fraudes que no vacían la cuenta:** son solo 179 en todo Gold (2 % de los fraudes): 154 transferencias con monto mediano de 10 millones y 25 retiros. En 25 de ellos el saldo de origen es cero.
- **Falsas alarmas:** las más altas tienen todas el mismo score (0,9989), porque salen de una sola hoja del árbol. Eso vuelve grosero el ranking por presupuesto del 1 %.

### 7.4 Efecto del ajuste de hiperparámetros

- **El árbol mejora mucho:** de recall 45 % a 71,6 % y de AUC-PR 0,67 a 0,85. La mejora viene de la profundidad: el AUC-PR de la validación cruzada sube a medida que el árbol se hace más profundo, y un árbol más profundo aproxima mejor "monto igual al saldo" con cortes sobre `oldbalanceOrg` y `amount`.
- **Sigue apoyado en la señal de vaciado.** `oldbalanceOrg` y `amount` suman el 89 % de su importancia (60 % y 29 %). En test detecta 2.760 de los 3.896 fraudes que vacían la cuenta (71 %) y 100 de los 101 que no la vacían (99 %). Hay 192 falsas alarmas, contra 659 del árbol inicial.
- **Scores más finos:** el árbol ajustado produce 147 valores de score distintos en test, lo que mejora el ranking por presupuesto de revisión.
- **El margen sobre el 70 % es corto:** 71,6 % en test, pero 67,7 % en valid. Con otro corte o con otra semilla podría quedar por debajo.
- **La logística casi no mejora** (recall 27 %): sin una variable que exprese la igualdad entre monto y saldo, un modelo lineal no la puede aprovechar. La mejor `C` fue la más chica de la grilla (0,01), así que valores aún menores podrían diferir.

## 8. Decisiones abiertas (con propuesta)

1. **¿Cómo se informa un resultado que depende del artefacto?** El árbol ajustado cumple recall > 70 % en test, pero porque aproxima la señal de vaciado. Propuesta: informar los resultados con y sin esa señal, aclarando que el desempeño sobre datos reales podría ser menor. "Monto igual al saldo" se conoce antes de la operación, así que en un sistema real también estaría disponible.
2. **¿Se revisa el corte del split?** Propuesta: pedir a ingeniería una tabla de filas, fraudes y tasa por split para cortes alternativos (por ejemplo, un valid más grande o más cercano a test). El corte actual figura como "propuesta, a confirmar por Data Science" en `docs/decisiones.md`.
3. **¿Qué métrica define "recall > 70 %"?** Propuesta: fijar si se mide con el umbral elegido en valid o con un presupuesto de revisión (recall@top1 %), porque dan resultados distintos (en valid, 67,7 % contra 84,8 %).
4. **Comparación con la dupla de boosting:** acordar mismos conjuntos de features (incluida la variante sin vaciado), mismo split y mismas métricas. Con boosting conviene limitar las iteraciones y ajustar con validación cruzada temporal, como acá, porque valid tiene solo 560 fraudes y es fácil sobreajustarlo.
5. **Criterio para elegir el umbral (decisión 15 del repo).** Ingeniería propone elegir modelo y umbrales por recall a tasa fija de falsos positivos, con ventanas de tiempo crecientes dentro de train y valid (`fraud_detection.evaluation`), porque la precisión y el AUC-PR no se pueden comparar entre splits. Este informe eligió el umbral por F1 en valid. Propuesta: volver a evaluar el modelo final con ese criterio y comparar. Todavía no se hizo.
6. **Regla de vaciado como línea de base (decisión 16).** Coincide con el hallazgo 7.1: `is_emptying_account` detecta 8.018 de los 8.197 fraudes sin falsos positivos. Propuesta: incluirla en la tabla de resultados como referencia, junto a `isFlaggedFraud`.
7. **Features de actividad reciente del destino (decisión 17).** Ingeniería las probó y no las agregó a Gold: en validación mejoran entre 2 y 3 puntos, pero en test el AUC-PR del árbol baja de 0,56 a 0,29 (`docs/features_destino.md`). Propuesta: no volver a pedirlas; si se prueban otras, medir antes su estabilidad entre splits (decisión 18).

## 9. Próximos pasos

- [x] Ajustar hiperparámetros con validación cruzada temporal dentro de train (hecho, con grillas acotadas).
- [x] Features de actividad reciente y dinero acumulado del destino, con el tiempo desde su última transacción: las probó ingeniería (decisión 17) y se descartaron por inestabilidad entre períodos. Pendientes de evaluar: features del origen (necesitan `nameOrig` antes de que Gold lo descarte) y `amount / oldbalanceDest`, midiendo siempre su estabilidad entre splits. Una feature de diferencia entre monto y saldo de origen ayudaría a la logística, pero reintroduciría la señal de vaciado.
- [ ] Repetir el ajuste con otras semillas para medir cuánto varía el resultado.
- [ ] Probar submuestreo o SMOTE (ajustado solo con train) y calibrar los scores.
- [ ] Definir dos umbrales con significado de negocio para las tres zonas (aprobada, revisión manual, bloqueada).
- [ ] Preparar la explicabilidad por alerta (`top_factor`, `top_factor_text`), que pide el contrato del dashboard. Un árbol de 16 niveles es difícil de explicar: evaluar si conviene uno más chico.
- [ ] Guardar los entregables del contrato: `model.joblib`, `feature_list.json`, `thresholds.json`, `metrics.json`.
- [x] Subir el informe y los scripts a la rama `feature/modelado-logistica-arbol`.
- [ ] Abrir el pull request, después de acordar las decisiones abiertas y a qué rama va (`main` o `develop`).

## 10. Cómo reproducir

Con el entorno virtual activo y desde la raíz del repo:

```
git fetch origin
git switch feature/modelado-logistica-arbol   # parte de main, donde Gold ya está fusionado
python -m fraud_detection.run_pipeline bronze silver gold
python notebooks/03_modelado_comparacion.py
python notebooks/04_modelado_errores.py
python notebooks/05_modelado_tuning.py saldos_previos_sin_vaciado arbol
```

- `notebooks/03_modelado_comparacion.py` entrena los dos modelos con los tres conjuntos de features y hiperparámetros iniciales, e imprime y guarda la tabla de resultados. Tarda unos 30 segundos. Los scripts guardan sus CSV en la carpeta desde donde se ejecutan (la raíz del repo) y esos archivos no se versionan.
- `notebooks/04_modelado_errores.py` hace el análisis de la sección 7.3 y guarda los fraudes perdidos y las 500 falsas alarmas con más score en `errores_test.csv`.
- `notebooks/05_modelado_tuning.py` hace el ajuste de la sección 5. Acepta como argumentos un conjunto de features y un modelo (`arbol` o `logistica`); sin argumentos corre todo, y tarda varios minutos. `notebooks/06_modelado_tuning_extendido.py` repite la búsqueda con las profundidades 16 y 20.

## 11. Limitaciones

- Cada número sale de **una sola corrida** (semilla 42, scikit-learn 1.7.2). No se midió la variación entre semillas.
- Las grillas son acotadas y la mejor `C` de la logística quedó en el borde. Valores fuera de las grillas podrían dar algo mejor.
- Los folds de la validación cruzada temporal tienen tasas de fraude distintas entre sí, lo que agrega ruido a la selección.
- PaySim es un dataset simulado. Algunos patrones (el vaciado de cuenta, la distribución por hora) pueden no existir en datos reales.
- `hour_of_day` depende de un supuesto no documentado (step 1 igual a la hora 0). Si el modelo la usa mucho, conviene aclararlo en el informe.
