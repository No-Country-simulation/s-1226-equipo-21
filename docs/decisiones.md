# Registro de decisiones y supuestos

| # | Fecha | Decisión / supuesto | Alternativas | Justificación | Estado |
|---|---|---|---|---|---|
| 1 | | Dataset PaySim en lugar de IEEE-CIS | IEEE-CIS | Columnas con nombre de negocio, explicables para compliance | Aprobada |
| 2 | | Uso de las 4 columnas de saldo | Usarlas / no usarlas / comparar ambas | Ver advertencia en data_dictionary.md | Pendiente con DS |
| 3 | 13/12/2026 | `isFraud` e `isFlaggedFraud` se guardan como `Int8` (0/1) | `Boolean` | Así vienen en el original, las librerías de modelado esperan 0/1 y la suma/promedio funcionan en cualquier herramienta. `Int8` ocupa 1 byte | Aprobada |
| 4 | 13/12/2026 | Silver **cuenta** las filas con `amount == 0` y los duplicados, no las borra | Borrarlas en Silver | Decidir si una anomalía es error o señal es una decisión de negocio; borrarlas puede esconder el patrón que el modelo necesita aprender | Aprobada |
| 5 | 13/12/2026 | `tx_id` se asigna en Silver, después de ordenar por `step` | Usar el índice del CSV | PaySim no trae ID; sin ID el dashboard no puede unir la predicción con la transacción. Asignarlo después de ordenar lo hace reproducible | Aprobada |
| 6 | 13/12/2026 | `type` se guarda como `Enum` en el Parquet de Silver | Texto libre | Ocupa mucho menos y deja los 5 valores válidos declarados dentro del archivo | Aprobada |
| 7 | 13/12/2026 | `isFlaggedFraud` no se usa como feature; solo como línea de base | Usarla como feature | Es el resultado de otro sistema de detección, no un dato de la transacción. Sirve para comparar regla vs modelo en la demo | Pendiente con DS |
