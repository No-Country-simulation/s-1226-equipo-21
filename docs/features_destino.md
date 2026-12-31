# Variables de actividad del destino: qué se probó y por qué no entraron a Gold

**Fecha:** 30/12/2026
**Datos:** Silver y Gold de la corrida completa sobre PaySim
**Decisiones relacionadas:** #17 y #18 en [`decisiones.md`](decisiones.md)
**Script para repetir la medición:** [`notebooks/02_features_destino.py`](../notebooks/02_features_destino.py)

El modelado dejó como próximo paso sumar "features nuevas del destino (historial y dinero
acumulado)" para depender menos del patrón de cuenta vaciada. Este documento cuenta qué se
probó, qué dio y qué quedó en el código.

---

## 1. Resumen

- Se probaron **cuatro variables** del destino, calculadas solo con horas anteriores y sin saldos.
- En **validación mejoran un poco** el paquete `sin_saldos`: entre 2 y 3 puntos de AUC-PR y
  de recall, en las cuatro ventanas de tiempo con boosting y en tres de cuatro con el árbol.
- En **test empeoran**: con el árbol, el AUC-PR baja de 0,56 a 0,29 y las falsas alarmas
  se multiplican por más de 6.
- **Por qué:** las variables de actividad reciente cambian mucho entre períodos. Cuando el
  volumen del sistema cae, todos los destinos parecen "inactivos", que es justo lo que el
  modelo aprendió a mirar como sospechoso.
- **Decisión:** no se agregan a Gold. En su lugar, Gold ahora **mide la estabilidad de cada
  feature** entre splits y avisa si alguna cambia demasiado.

---

## 2. Qué se probó

| Variable | Qué es |
|---|---|
| `dest_tx_24h` | Transacciones que el destino recibió en las 24 horas anteriores |
| `dest_amount_24h` | Dinero que el destino recibió en las 24 horas anteriores |
| `dest_amount_prev` | Dinero que el destino recibió en todas las horas anteriores |
| `dest_hours_since_last` | Horas desde la última vez que el destino recibió algo (nulo si nunca) |

Reglas de cálculo:

- Solo cuentan **steps estrictamente anteriores**. Lo que pasa en la misma hora no entra,
  porque dentro de un step no se conoce el orden real de las transacciones.
- Se calculan con **todos los tipos** de transacción, antes de filtrar, igual que `dest_prev_tx`.
- **No usan saldos.**

Se compararon dos paquetes: `sin_saldos` (5 variables) y `sin_saldos` + las cuatro nuevas.
Los modelos fueron el árbol con la configuración que eligió el equipo para `sin_saldos`
(profundidad 10, hoja mínima 50) y un gradient boosting, como segunda opinión con un modelo
menos sensible al ruido.

---

## 3. Resultado en validación: mejoran un poco

Promedio de las cuatro ventanas de tiempo dentro de train + valid
(`evaluation.folds_temporales`). Test no se usó en esta parte.

| Modelo | Paquete | AUC-PR | Recall a 0,1% de falsas alarmas |
|---|---|---|---|
| Árbol 10/50 | `sin_saldos` | 0,331 | 32,3% |
| Árbol 10/50 | `sin_saldos` + destino | 0,357 | 35,0% |
| Boosting | `sin_saldos` | 0,354 | 33,3% |
| Boosting | `sin_saldos` + destino | 0,376 | 35,9% |

- Con boosting, el paquete nuevo gana en las cuatro ventanas. Con el árbol, en tres de cuatro.
- Casi toda la mejora viene de `dest_hours_since_last`. Las otras tres, agregadas de a una
  al árbol, no cambian el resultado (AUC-PR entre 0,326 y 0,334 contra 0,331).

Un dato aparte: el recall del árbol `sin_saldos` va de 12,3% a 43,2% según la ventana. La
diferencia entre ventanas es mucho más grande que la mejora que aportan las variables.

---

## 4. Resultado en test: empeoran

Una sola medición, con el protocolo del equipo: entrenar con train, fijar el umbral en
valid (0,1% de falsas alarmas) y medir en test.

| Modelo | Paquete | AUC-PR | Recall | Falsas alarmas | Precisión | Alertas cada 1.000 |
|---|---|---|---|---|---|---|
| Árbol 10/50 | `sin_saldos` | 0,564 | 36,0% | 0,071% | 83,3% | 4,23 |
| Árbol 10/50 | `sin_saldos` + destino | 0,287 | 40,0% | 0,472% | 45,6% | 8,58 |
| Boosting | `sin_saldos` | 0,575 | 41,2% | 0,126% | 76,4% | 5,28 |
| Boosting | `sin_saldos` + destino | 0,494 | 43,5% | 0,339% | 55,9% | 7,62 |

- El árbol `sin_saldos` da 0,564 de AUC-PR, igual al 0,56 que reportó el equipo: la medición
  reproduce su resultado.
- Con las variables nuevas el recall sube 2 a 4 puntos, pero el umbral fijado en valid deja
  pasar muchas más falsas alarmas: de 0,071% a 0,472% con el árbol. Se duplican las alertas
  y la precisión cae a la mitad.

---

## 5. Por qué pasa: las variables cambian entre períodos

El PSI (Population Stability Index) mide cuánto cambia la distribución de una variable entre
dos conjuntos. No usa la etiqueta de fraude. Como guía: menos de 0,10 es estable y más de
0,25 es un cambio fuerte.

| Variable | PSI valid contra train | PSI test contra train |
|---|---|---|
| `amount` | 0,006 | 0,002 |
| `dest_prev_tx` | 0,002 | 0,002 |
| `hour_of_day` | 0,045 | 0,107 |
| `dest_amount_prev` | 0,006 | 0,004 |
| `dest_amount_24h` | 0,293 | 0,769 |
| `dest_hours_since_last` | 0,415 | 1,071 |
| `dest_tx_24h` | 0,778 | 1,423 |

Las tres variables de actividad reciente cambian muchísimo. En números simples:

| | train | valid | test |
|---|---|---|---|
| Horas desde la última recepción (mediana) | 8 | 24 | 50 |
| Destinos sin ninguna recepción en 24 horas | 35,5% | 56,3% | 74,2% |

En el período de test hay menos de una quinta parte de las operaciones por hora
(ver [`evaluacion_split.md`](evaluacion_split.md)). Entonces casi todos los destinos pasan
muchas horas sin recibir nada, sean fraude o no. El modelo aprendió en train que "hace mucho
que no recibe" es sospechoso, y en test eso describe a la mayoría de las cuentas normales.

También se probaron dos variantes que dividen por el volumen del sistema (la inactividad
medida en transacciones del sistema en vez de horas, y la parte de la actividad del sistema
que recibe el destino). Tampoco fueron estables: PSI entre 0,56 y 1,12. No están en el script.

`dest_amount_prev` sí es estable, pero sola no mejora el resultado, así que tampoco se agregó.

---

## 6. Qué cambia en el código

Gold no suma columnas. `data/gold/features.parquet` sale idéntico.

| Archivo | Cambio |
|---|---|
| `src/fraud_detection/evaluation.py` | Funciones nuevas `psi` y `estabilidad_features` |
| `src/fraud_detection/pipeline/gold.py` | Calcula el PSI de cada feature contra train, lo guarda en `gold_report.json` (clave `estabilidad_features`) y avisa en consola |
| `src/fraud_detection/config.py` | Nueva constante `FEATURE_PSI_WARN = 0.25` |
| `tests/test_evaluation.py` | 5 tests nuevos (40 en total) |
| `notebooks/02_features_destino.py` | Script que repite toda la medición de este documento |

Con las features actuales, Gold imprime:

```
[gold] Estabilidad: ninguna feature llega a PSI 0.25 contra train.
```

La más alta es `hour_of_day` en test (0,107). Todas las demás están por debajo de 0,01.

---

## 7. Qué deja esto para las próximas features

1. **Medir el PSI antes de entrenar.** Es una línea y no usa la etiqueta:

   ```python
   from fraud_detection import evaluation as ev
   ev.estabilidad_features(df, ["mi_feature_nueva"])
   ```

   Si una variable supera 0,25, conviene desconfiar aunque mejore en validación.

2. **Las ventanas de tiempo no alcanzan solas.** Las cuatro ventanas están en el período de
   volumen alto, así que no pudieron mostrar este problema. Hace falta mirar las dos cosas:
   la mejora en las ventanas y la estabilidad.

3. **Cuidado con todo lo que dependa del volumen del sistema.** Conteos y montos en ventanas
   de tiempo, o tiempos entre eventos, cambian cuando cambia la actividad general. En un
   banco real esto pasa con feriados, fines de mes o campañas.

4. **El paquete `sin_saldos` sigue cerca de 36% a 41% de recall en test.** Estas variables no
   resolvieron la dependencia del patrón de cuenta vaciada. Queda abierto.

---

## 8. Cómo reproducir

```bash
python -m pip install scikit-learn
python -m fraud_detection.run_pipeline    # si todavía no existen Silver y Gold
python notebooks/02_features_destino.py   # tarda unos minutos
```
