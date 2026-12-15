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
| `step` | `Int32` | Unidad de tiempo de la simulación: 1 step = 1 hora | Bronze | Rango 1–744 (31 días). Define el split temporal de Gold |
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

## Columnas que agrega Gold (pendientes del EDA)

| Columna | Descripción |
|---|---|
| `split` | `train` / `valid` / `test`, por rangos de `step` (corte temporal, nunca aleatorio) |
| features acordadas | Se definen con los Data Analysts después del EDA (ver `decisiones.md`) |
