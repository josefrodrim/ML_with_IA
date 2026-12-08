# Laboratorio de Regresión con Datos Temporales — Reglas para agentes

Este archivo es la fuente de verdad para cualquier modelo de lenguaje (OpenCode, Claude, Codex, Copilot...) que trabaje en esta carpeta. Léelo completo antes de actuar. Al final hay un registro de estado que debes mantener actualizado.

## Contexto

- Laboratorio del curso **ML with IA** (repo `Super_ML_course`, proyecto original de clasificación de churn).
- Instrucciones completas en `Laboratorio_Regresion_OpenCode.pptx`.
- Empresa ficticia: **Banco Andino del Sur**. Marketing quiere priorizar campañas de consumo.
- Datos: ~5 000 clientes, 33 meses (2024-01 a 2026-09), 5 archivos CSV.
- Es un **panel**: el mismo cliente aparece mes a mes. Las filas no son independientes.
- Hay **drift** (el monto promedio crece ~13% de 2024 a 2026) y **estacionalidad** (jul–ago son los meses más bajos).

## Objetivo

Predecir `monto_trx_prox_3m` (S/): la suma de lo que cada cliente transaccionará en los 3 meses siguientes al periodo t. Modelo de **regresión**, no clasificación.

## Reglas duras (no negociables)

1. **Grano**: una fila por `id_cliente × periodo` (formato `AAAA-MM`).
2. **SEED = 42** en todo (splits, modelos, muestreos).
3. **Split TEMPORAL**, nunca aleatorio:
   - Train: 2024-01 a 2024-12
   - Test: 2025-01 a 2025-12
   - OOT: 2026-01 a 2026-06
   - Scoring: 2026-07 a 2026-09 (sin target)
4. **Prohibido usar como variable**: `fecha_baja`, `motivo_baja`, `churn_3m` (fuga del futuro).
5. **Variables solo con información hasta el periodo t**: lags con `shift(positivo)` por cliente; **nunca** promedios de toda la historia (`groupby('id_cliente').mean()` sobre la tabla completa = fuga).
6. **`data/raw/` no se modifica jamás**. Toda salida va a `data/processed/`.
7. **Deduplicar antes de calcular lags**: orden correcto → normalizar periodo → deduplicar → ordenar por cliente y periodo → shift.
8. **Toda métrica se reporta por periodo y contra el baseline**. Un solo número promedio esconde el drift y no es aceptable.
9. **Hiperparámetros solo con validación dentro de train. Test/OOT solo se tocan para el reporte final.**
10. **Antes de decir «listo», ejecuta y muestra la salida** (conteos, métricas, gráficos). «Ya funciona» sin evidencia no es verificación.

## Métricas y baseline

- Métrica principal: **WAPE** = Σ|error| / Σ|real|.
- Métrica secundaria: **MAE** en soles.
- Baseline ingenuo: `3 × promedio de monto_trx de los últimos 3 meses del cliente` (con lags, solo pasado).
- Target en `log1p` para modelar; **deshacer con `expm1`** antes de calcular MAE/WAPE en soles.
- Referencia del instructor (HistGradientBoosting honesto): WAPE test 2025 ≈ 0.288 vs baseline ≈ 0.311. Un WAPE mucho menor a 0.25 sugiere fuga: aplicar la checklist temporal.

## Estructura de la carpeta

```
laboratorio 1/
├── AGENTS.md                    # este archivo
├── Laboratorio_Regresion_OpenCode.pptx
├── data/
│   ├── raw/                     # los 5 CSV, nunca se editan (aún no copiados)
│   └── processed/               # panel.parquet, scoring_2026Q3.csv
├── docs/
│   ├── 01_negocio.md
│   └── 05_evaluacion.md
├── notebooks/
│   ├── 02_eda.ipynb
│   ├── 03_preparacion.ipynb
│   └── 04_modelos.ipynb
├── src/
│   ├── preparar.py
│   ├── entrenar.py
│   └── score.py
├── tests/
├── img/                         # diagramas (ER de los CSV)
├── prompts.md                   # prompts usados y resultado
└── README.md
```

Datos fuente: repo `Super_ML_course` → carpeta `Clase_11 proyecto_clasificacion/Data` → copiar los 5 CSV a `data/raw/`. **Pendiente: los CSV aún no están en esta carpeta.**

Entorno Python: usar `.venv` del repo padre (`/Users/josefrodriguez/repos/ML_with_IA/.venv`). Dependencias en `requirements.txt` del repo padre (pandas, scikit-learn, matplotlib, etc.).

## Fases (CRISP-DM) y checkpoints

| Fase | Entregable | ✅ Checkpoint |
|---|---|---|
| 1. Negocio | `docs/01_negocio.md` | Define baseline concreto y justifica WAPE vs R² |
| 2. Datos (EDA) | `notebooks/02_eda.ipynb` | Detecta 3 formatos de periodo, 494 duplicados en transacciones, 6.7% target vacío |
| 3. Preparación | `src/preparar.py` → `panel.parquet` | 0 duplicados; lag 1 coincide con el mes anterior; sin columnas prohibidas |
| 4. Modelado | `src/entrenar.py` + `notebooks/04_modelos.ipynb` | Tabla 3 modelos × 2 ventanas (test y OOT); el mejor le gana al baseline |
| 5. Evaluación | `docs/05_evaluacion.md` | WAPE por mes y por segmento (Masivo, Preferente, Premium), no un solo número |
| 6. Despliegue | `src/score.py` + `tests/` + `README.md` | `pytest` pasa; CSV scoring 2026-07 a 09 sin nulos ni negativos |

Niveles: Bronce = fases 1–3, Plata = fases 4–5, Oro = fase 6.

## Trampas conocidas en estos datos

- **3 formatos de periodo**: `2024-01-31`, `202401`, `2024-01`. Normalizar a `AAAA-MM` en los 4 archivos.
- **494 filas duplicadas** en `transacciones_mensual.csv` (ej.: C000001 tiene 2024-08 dos veces). Si se calculan lags antes de deduplicar, el lag 1 copia el valor del mismo mes.
- **6.7% del target vacío**: clientes que se fueron (`churn_3m`). No imputar: excluir del entrenamiento y documentar.
- **Fuga típica 1**: `groupby('id_cliente').monto_trx.mean()` sobre toda la historia (incluye futuro).
- **Fuga típica 2**: `shift(-1)` en vez de `shift(1)` (el «lag» se vuelve el mes siguiente).
- **Gap del target a 3 meses**: el target de 2024-12 usa datos de 2025. Para máxima honestidad, opción estricta: entrenar hasta 2024-09 al evaluar 2025.

## Cómo trabajar en este proyecto

- El humano **dirige; el agente escribe**. No se arregla código a mano: se describe el problema y se pide la corrección.
- Ciclo por fase: **Plan → Revisar → Build → Verificar → Commit**. Planificar antes de ejecutar; revisar que el plan respete estas reglas antes de aprobarlo.
- Un prompt = una tarea, con esta anatomía: **Contexto · Tarea · Restricciones · Formato · Verificación**.
- Un commit por fase cerrada. Si algo se rompe: `/undo` o `git` al último punto bueno.
- Checklist temporal de revisión (usar al auditar cualquier script):
  1. ¿El split es por periodo y no al azar?
  2. ¿Cada variable usa solo datos hasta t?
  3. ¿Hay agregados de toda la historia? (fuga)
  4. ¿Se usan columnas del futuro? (`fecha_baja`, `motivo_baja`, `churn_3m`)
  5. ¿Se deduplicó antes de los lags y se normalizaron los periodos?
  6. ¿Se eligieron hiperparámetros sin mirar test?
  7. ¿Se reporta por periodo y vs baseline?
  8. ¿Las variables existirán el día del scoring?

## Entregables finales

1. Carpeta completa con un commit por fase cerrada.
2. `prompts.md` con prompts que funcionaron (y los que no, con una línea de por qué).
3. Tabla de resultados: modelo × ventana × MAE × WAPE vs baseline.
4. Nivel alcanzado (Bronce/Plata/Oro) y qué faltó.
5. Una fuga encontrada: cuál, cómo se detectó y cómo se explicó al agente.

## Estado actual (mantener actualizado)

- [x] Instrucciones del laboratorio recibidas (`Laboratorio_Regresion_OpenCode.pptx`)
- [x] Copiar los 5 CSV a `data/raw/` (descargados de `josefrodrim/Super_ML_course`, sin modificar)
- [x] Fase 1 · Negocio
- [x] Fase 2 · EDA
- [x] Fase 3 · Preparación
- [ ] Fase 4 · Modelado
- [ ] Fase 5 · Evaluación
- [ ] Fase 6 · Despliegue
