# Diccionario de datos

Fuente: Kaggle `ealaxi/paysim1` (PaySim).

> **Advertencia del dataset:** las transacciones fraudulentas fueron canceladas por el
> simulador, y la descripción oficial indica no usar `oldbalanceOrg`, `newbalanceOrig`,
> `oldbalanceDest` ni `newbalanceDest` para detectar fraude. Su uso es una decisión del
> equipo y se registra en `decisiones.md`.

Los tipos son los que declara `src/fraud_detection/schemas.py` y los valida Pandera en Silver.

| Columna | Tipo | Descripción | Capa | Notas |
|---|---|---|---|---|
| `tx_id` | `Int64` | Identificador único de la transacción (1, 2, 3...) | Silver (creado) | PaySim no trae ID. Se asigna **después** de ordenar por `step`, así es reproducible. Es la clave para unir las predicciones con la transacción original |
| `step` | `Int32` | Unidad de tiempo de la simulación: 1 step = 1 hora | Bronze | Rango observado 1–743. Define el split temporal de Gold |
| `type` | `Enum` | Tipo de operación | Bronze | Valores: `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER`. Se lee como texto y se convierte a `Enum` después de validar |
| `amount` | `Float64` | Monto de la transacción | Bronze | Se valida que no sea negativo. Las filas con `amount == 0` se **cuentan**, no se borran |
| `nameOrig` | `String` | Cuenta que origina la transacción | Bronze | Prefijo `C` = cliente. No va al modelo (identificador) |
| `oldbalanceOrg` | `Float64` | Saldo del origen **antes** de la transacción | Bronze | ⚠️ Riesgo de leakage. Sin "i" en `Org` |
| `newbalanceOrig` | `Float64` | Saldo del origen **después** de la transacción | Bronze | ⚠️ Riesgo de leakage. Con "i" en `Orig` |
| `nameDest` | `String` | Cuenta de destino | Bronze | Prefijo `C` = cliente, `M` = comercio. No va al modelo (identificador) |
| `oldbalanceDest` | `Float64` | Saldo del destino **antes** de la transacción | Bronze | ⚠️ Riesgo de leakage. Sin información para destinos `M` |
| `newbalanceDest` | `Float64` | Saldo del destino **después** de la transacción | Bronze | ⚠️ Riesgo de leakage |
| `isFraud` | `Int8` (0/1) | **Target**: la transacción fue realmente fraude | Bronze | Lo que el modelo aprende a predecir |
| `isFlaggedFraud` | `Int8` (0/1) | La regla del simulador marcó la transacción | Bronze | Marca transferencias de más de 200.000. **No se usa como feature**: solo como línea de base para comparar contra el modelo |

## Notas de tipos

- `isFraud` e `isFlaggedFraud` son conceptualmente booleanas, pero se guardan como `Int8`
  (1 byte) porque así vienen en el original, porque las librerías de modelado esperan 0/1 y
  porque sumarlas da la cantidad de fraudes y promediarlas da la tasa, en cualquier herramienta.
- `type` se guarda como `Enum` en Parquet: ocupa mucho menos que texto repetido y deja los
  5 valores válidos declarados dentro del propio archivo.

## Gold: `data/gold/features.parquet`

Solo `TRANSFER` y `CASH_OUT`, sin las filas con `amount == 0`. Una fila por transacción.
Ninguna columna posterior a la transacción (`newbalanceOrig`, `newbalanceDest`) llega a Gold.

| Columna | Tipo | Descripción | Rol | Conjunto de features |
|---|---|---|---|---|
| `tx_id` | `Int64` | ID de Silver, para unir con la transacción original | Identificador | — |
| `step` | `Int32` | Hora de la simulación | Trazabilidad | — |
| `split` | `String` | `train` / `valid` / `test`, por volumen acumulado de filas en orden de `step` | Split | — |
| `amount` | `Float64` | Monto de la transacción | Feature | ambos |
| `is_transfer` | `Int8` | 1 = `TRANSFER`, 0 = `CASH_OUT` | Feature | ambos |
| `hour_of_day` | `Int8` | `(step - 1) % 24` (supuesto: step 1 = hora 0) | Feature | ambos |
| `dest_prev_tx` | `Int32` | Transacciones que la cuenta destino recibió **antes** (todos los tipos) | Feature | ambos |
| `dest_is_new` | `Int8` | 1 si `dest_prev_tx == 0` | Feature | ambos |
| `oldbalanceOrg` | `Float64` | Saldo de origen antes | Feature ⚠️ | `con_saldos_previos` |
| `oldbalanceDest` | `Float64` | Saldo de destino antes | Feature ⚠️ | `con_saldos_previos` |
| `ratio_amount_oldOrg` | `Float64` | `amount / oldbalanceOrg`; **nulo** si `oldbalanceOrg == 0` | Feature ⚠️ | `con_saldos_previos` |
| `is_emptying_account` | `Int8` | 1 si el monto es igual al saldo de origen (±0,01) | Feature ⚠️ | `con_saldos_previos` |
| `orig_balance_zero` | `Int8` | 1 si `oldbalanceOrg == 0` | Feature ⚠️ | `con_saldos_previos` |
| `dest_balance_zero` | `Int8` | 1 si `oldbalanceDest == 0` | Feature ⚠️ | `con_saldos_previos` |
| `isFlaggedFraud` | `Int8` | La regla actual | **Línea de base, NO feature** | — |
| `isFraud` | `Int8` | Fraude real | **Target** | — |

⚠️ = usa saldos previos, alcanzados por la advertencia de PaySim (decisiones #2 y #11).

Las listas exactas de features están en `FEATURE_SETS` (`src/fraud_detection/schemas.py`).
El resumen por split (filas, fraudes, tasa, rango de steps, filas y fraudes por step) queda en
`reports/gold_report.json`, junto con `comparacion_tasas`: la razón entre las tasas de fraude de
los splits y un aviso si difieren demasiado. Cómo leerlo y cómo evaluar el modelo:
[`evaluacion_split.md`](evaluacion_split.md).

El reporte también trae `estabilidad_features`: el PSI de cada feature en valid y en test contra
train, y la lista de las que cambian demasiado. Para qué sirve: [`features_destino.md`](features_destino.md).
