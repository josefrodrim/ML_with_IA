# Banco Andino del Sur · Regresión de monto a 3 meses

Laboratorio de **ML with IA** — CRISP-DM completo, de negocio a scoring.
El objetivo es predecir `monto_trx_prox_3m` (S/) por cliente y mes para que
Marketing priorice campañas de consumo y estime ingresos por comisiones.

**Estado: Oro** (fases 1–6). Modelo con split temporal, evaluación por mes y
segmento, scoring 2026-07 a 2026-09 y tests automáticos.

## 1. Problema y métrica

| Elemento | Definición |
|---|---|
| Grano | Una fila por `id_cliente × periodo` (`AAAA-MM`) |
| Target | Suma de `monto_trx` de los 3 meses siguientes a `t` |
| Métrica principal | **WAPE** = Σ\|real − pred\| / Σ\|real\| |
| Métrica secundaria | MAE en soles |
| Baseline | `3 × promedio de monto_trx de los últimos 3 meses` |
| Modelos | Ridge (α=3000) · HistGradientBoosting (`absolute_error`, lr 0.05, 31 hojas) |

## 2. Datos y split temporal

Panel de **98 819 filas**, 33 periodos (2024-01 a 2026-09), ~5 000 clientes.

| Ventana | Periodos | Uso |
|---|---|---|
| Train | 2024-01 a 2024-12 | Entrenamiento y validación interna |
| Test | 2025-01 a 2025-12 | Reporte final |
| OOT | 2026-01 a 2026-06 | Reporte final |
| Scoring | 2026-07 a 2026-09 | Sin target; salida para negocio |

Reglas respetadas: sin `fecha_baja`, `motivo_baja` ni `churn_3m`; lags con
`shift` positivo por cliente; deduplicación antes de los lags; `SEED=42`;
hiperparámetros elegidos solo con validación dentro de 2024.

## 3. Resultados

| Modelo | WAPE test | MAE test | R² test | WAPE OOT | MAE OOT | R² OOT |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.3352 | 2 532.72 | 0.7132 | 0.3332 | 2 698.02 | 0.6244 |
| Ridge | 0.2870 | 2 168.72 | 0.7657 | **0.2805** | 2 270.64 | 0.7567 |
| HGB | **0.2842** | **2 147.35** | **0.7845** | 0.2814 | 2 278.10 | 0.7497 |

- HGB gana en test (WAPE 0.2842, −15.2% vs baseline) y Ridge en OOT
  (0.2805, −15.8%). La diferencia entre ambos es pequeña.
- R² ajustado ≈ R² por `n≈33 000`: HGB 0.7841 en test, Ridge 0.7653.
- La mejora se sostiene en **18/18 meses** y **54/54 celdas mes × segmento**.
- En **Premium**, Ridge gana en OOT (0.2710 vs 0.2826); en Masivo y
  Preferente gana HGB. El scoring usa HGB general y Ridge para Premium.
- Los modelos **subestiman** 5.6%–8.0% del monto real (regresión a la media).
  El decil superior concentra 35.7% del error absoluto y tiene sesgo +17.4%.
- El ranking ya era fuerte con el baseline: el top 10% captura 33.1% del
  gasto real (lift 3.3×) frente a 32.1% del baseline.

Detalle completo en `docs/05_evaluacion.md` y
`notebooks/05_evaluacion.ipynb`.

## 4. Scoring Fase 6

`src/score.py` **carga** `data/processed/modelo_final.joblib` (no reentrena)
y puntúa 2026-07 a 2026-09. El artefacto guarda Ridge y HGB entrenados con
2024, la lista de features y los hiperparámetros.

| Indicador | Valor |
|---|---|
| Filas | 8 248 |
| Clientes | 2 893 |
| Periodos | 2026-07, 2026-08, 2026-09 |
| Predicción total | S/ 62 065 611 |
| Rango por cliente-mes | S/ 551.91 – S/ 174 159.77 |
| Modelos usados | HGB 7 483 filas · Ridge 765 (Premium) |
| Nulos / negativos | 0 / 0 |

Salida: `data/processed/scoring_2026Q3.csv` con
`id_cliente`, `periodo`, `segmento`, `monto_predicho_3m`, `modelo_usado`.
El recorrido reproducible, la validación del contrato y los gráficos están en
`notebooks/06_despliegue.ipynb`.

**Nota de producción:** el artefacto se entrenó con 2024, como exige el split
del laboratorio. Para campañas reales conviene reentrenar con los meses
recientes respetando el gap de 3 meses y calibrar el nivel; el sesgo de
subestimación observado en OOT (+5.6% a +8.0%) seguirá presente si no se
corrige.

## 5. Cómo ejecutar

Desde `laboratorio 1/` con el entorno del repo padre:

```bash
source ../.venv/bin/activate
pip install -r ../requirements.txt

# Opcional: reconstruir el panel desde data/raw (no modifica los CSV)
python src/preparar.py

# Fase 4: entrena, evalúa y guarda modelo_final.joblib
python src/entrenar.py

# Fase 6: scoring 2026-07 a 2026-09
python src/score.py

# Tests del contrato del scoring
pytest -q
```

Los notebooks ya ejecutados se pueden regenerar con:

```bash
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=1200 notebooks/05_evaluacion.ipynb

jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=1200 notebooks/06_despliegue.ipynb
```

## 6. Estructura

```
laboratorio 1/
├── AGENTS.md
├── data/
│   ├── raw/                         # 5 CSV originales, nunca se editan
│   └── processed/
│       ├── panel.parquet
│       ├── modelo_final.joblib      # Ridge + HGB + metadata
│       ├── scoring_2026Q3.csv       # salida Fase 6
│       └── fase4_*.csv, fase5_*.csv
├── docs/
│   ├── 01_negocio.md
│   └── 05_evaluacion.md
├── notebooks/
│   ├── 02_eda.ipynb
│   ├── 03_preparacion.ipynb
│   ├── 04_modelos.ipynb
│   ├── 05_evaluacion.ipynb
│   └── 06_despliegue.ipynb
├── src/
│   ├── preparar.py
│   ├── entrenar.py
│   └── score.py
├── tests/
│   └── test_score.py
├── img/
├── prompts.md
└── README.md
```

## 7. Tests

`pytest -q` ejecuta 10 pruebas sobre el scoring y el artefacto:

- columnas obligatorias y ausencia de nulos;
- montos no negativos y finitos;
- un registro por `id_cliente × periodo`;
- periodos exactos 2026-07 a 2026-09 y mismas llaves que el panel;
- uso de Ridge solo en Premium y HGB en el resto;
- artefacto cargable, features correctas y sin columnas prohibidas;
- CSV en disco consistente con la generación;
- `score.py` no contiene llamadas a `.fit(`.

## 8. Conclusiones generales

1. **El tiempo manda.** Un split aleatorio habría mezclado meses y clientes;
   el split temporal y el análisis del gap de 3 meses muestran un desempeño
   real, no optimista.
2. **El modelo aporta.** HGB reduce el WAPE ~15% frente al baseline en test y
   OOT, y la mejora aparece en todos los meses y segmentos. No es un promedio
   que esconde fallos.
3. **El baseline era más fuerte de lo esperado.** Como ranker ya captura
   32.1% del gasto en el top 10%; el valor del modelo está en estimar montos
   y en la estabilidad del error, no solo en ordenar.
4. **Premium es el talón de Aquiles.** Es el segmento más volátil, el único
   donde Ridge gana en OOT y donde los clientes grandes se subestiman. Un
   modelo o calibración específica para Premium es la siguiente mejora.
5. **El sesgo es el hallazgo incómodo.** Los modelos subestiman 5.6%–8.0%
   del monto real. Si se usan para presupuestar, hay que calibrar o asumir
   que el presupuesto quedará corto.
6. **El despliegue está completo.** Hay artefacto, scoring reproducible,
   tests y README. El laboratorio alcanza **Oro**.
7. **Lo que falta para producción:** reentrenamiento con datos recientes,
   calibración de nivel, monitoreo de drift, modelo de uplift para campañas
   y un scoring mensual automatizado.

## 9. Fuga encontrada: el gap de 3 meses del target

El target de 2024-10 a 2024-12 usa datos de 2025, que pertenecen al test.
Se detectó al auditar la ventana temporal con la checklist del AGENTS.md:
«¿cada variable usa solo datos hasta t?» y «¿el target mira al futuro?».
Se explicó al agente que entrenar con todo 2024 sin gap comparte información
con test a través del target. La variante estricta entrena hasta 2024-09:
HGB pasa de 0.2842 a 0.2895 en test y de 0.2814 a 0.2856 en OOT. La mejora
sobre el baseline se mantiene, así que la conclusión no cambia; el efecto
del gap es pequeño pero se documenta.
