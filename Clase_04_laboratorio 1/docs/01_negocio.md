# Fase 1 · Comprensión del negocio

**Proyecto**: Regresión de monto transaccional a 3 meses — Banco Andino del Sur
**Fecha**: 2026-12-07
**Fase CRISP-DM**: 1 · Business Understanding

## 1. Problema de negocio

Marketing de Banco Andino del Sur necesita saber cuánto transaccionará cada cliente en los próximos 3 meses para priorizar campañas de consumo y estimar ingresos por comisiones. Hoy la priorización es manual y no distingue entre clientes con potencial alto y bajo, lo que desperdicia presupuesto de campaña. Un modelo de regresión que proyecte el monto permite ordenar a los clientes por valor esperado y dirigir la inversión donde rinde más.

## 2. Variable objetivo

| Elemento | Definición |
|---|---|
| Variable | `monto_trx_prox_3m` |
| Unidad | Soles (S/) |
| Horizonte | Suma de lo transaccionado en los 3 meses siguientes al periodo `t` |
| Grano | Una fila por `id_cliente × periodo` (`AAAA-MM`) |
| Rango de datos | 2024-01 a 2026-09 (33 meses, ~5 000 clientes) |
| Ventana sin target | 2026-07 a 2026-09 (scoring) |

Es un problema de **regresión** (monto continuo), no de clasificación. El dataset es un **panel**: el mismo cliente aparece mes a mes, con drift (~+13% del monto promedio entre 2024 y 2026) y estacionalidad (jul–ago son los meses más bajos).

## 3. Métricas de éxito

### Principal: WAPE (Weighted Absolute Percentage Error)

```
WAPE = Σ|real − predicho| / Σ|real|
```

**Por qué WAPE y no R²**:
- Se interpreta directamente como «qué porcentaje del monto total nos equivocamos», en unidades de negocio (soles), no en varianza explicada.
- R² puede verse aceptable aunque el error en soles sea inaceptable para comisiones; además no es comparable entre ventanas temporales con drift.
- A diferencia de MAPE, no explota con clientes de monto pequeño ni pondera igual un error de S/ 10 y uno de S/ 10 000: WAPE pondera por magnitud real, que es lo que importa al negocio.
- Es agregable: permite reportar WAPE por mes y por segmento (Masivo, Preferente, Premium).

### Secundaria: MAE (Mean Absolute Error)

Error absoluto promedio en soles (S/). Traduce el desempeño a «en promedio nos desviamos S/ X por cliente-mes», lenguaje natural para marketing.

### Criterio de éxito

| Nivel | Criterio |
|---|---|
| Mínimo | Superar al baseline en test (2025) y en OOT (2026-01 a 2026-06) |
| Referencia instructor | WAPE test 2025 ≈ 0.288 (HistGradientBoosting honesto) vs baseline ≈ 0.311 |
| Alerta de fuga | WAPE mucho menor a 0.25 → aplicar checklist temporal antes de celebrar |

Toda métrica se reporta **por periodo y contra el baseline**; un promedio global esconde el drift y no es aceptable.

## 4. Baseline ingenuo

**Definición**: para cada cliente `i` en el periodo `t`,

```
pred(i, t) = 3 × promedio( monto_trx(i, t−1), monto_trx(i, t−2), monto_trx(i, t−3) )
```

- Usa **solo el pasado** del cliente (lags con `shift` positivo, tras normalizar periodo y deduplicar).
- No usa columnas prohibidas: `fecha_baja`, `motivo_baja`, `churn_3m`.
- Se evalúa con el mismo split temporal que los modelos:
  - Train: 2024-01 a 2024-12
  - Test: 2025-01 a 2025-12
  - OOT: 2026-01 a 2026-06
- Se reporta con WAPE y MAE por mes y en agregado de cada ventana.

El baseline fija el piso: si un modelo más complejo no le gana de forma consistente en test y OOT, no aporta valor.

## 5. Preguntas abiertas para el negocio

1. **Uso de la predicción**: ¿la campaña se decide por ranking de clientes, por umbrales de monto o por segmentos? ¿Qué acción concreta se toma con la predicción?
2. **Costo asimétrico del error**: ¿cuesta más sobreestimar (gastar campaña en quien no transaccionará) o subestimar (perder comisiones)? ¿Hay un WAPE tolerable para marketing?
3. **Horizonte**: ¿las campañas de consumo duran 3 meses? ¿Se reentrenaría y puntuaría mensualmente?
4. **Clientes que se van**: ~6.7% del target está vacío por churn. ¿Se excluyen del entrenamiento (decisión propuesta) y cómo se tratan en el scoring?
5. **Segmentos**: ¿la priorización debe ser distinta por segmento (Masivo, Preferente, Premium) o una sola lista basta?
6. **Estacionalidad**: ¿hay campañas específicas en jul–ago, los meses de menor monto futuro? ¿El modelo debe capturarla explícitamente?
7. **Restricciones**: ¿existen límites de privacidad/regulatorios para usar datos transaccionales en el modelo?

## Entregable

Este documento (`docs/01_negocio.md`). No se escribe código en esta fase.
