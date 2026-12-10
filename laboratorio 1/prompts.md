# Prompts del laboratorio

Registro de los prompts que funcionaron (y los que no) para construir el
modelo de regresión de Banco Andino del Sur. La anatomía usada es
**Contexto · Tarea · Restricciones · Formato · Verificación** (C·T·R·F·V).

## 1. Leer las reglas antes de tocar código

**Prompt**

> Contexto: estamos en `laboratorio 1/`, un panel temporal de Banco Andino
> del Sur. Tarea: lee `AGENTS.md` completo y resume las reglas duras que
> afectan el split, las variables y las métricas. Restricciones: no escribas
> código ni modifiques archivos. Formato: lista numerada con la implicación
> práctica de cada regla. Verificación: cita la línea de `AGENTS.md` que
> respalda cada punto.

**Resultado:** reglas claras antes de modelar; evitó split aleatorio,
columnas prohibidas y agregados de toda la historia.

**Por qué funcionó:** obligó a leer la fuente de verdad y a traducir cada
regla a una decisión concreta.

## 2. Fase 4 · Modelado con split temporal

**Prompt**

> Contexto: panel en `data/processed/panel.parquet`; baseline
> `baseline_monto_3m` ya construido. Tarea: crea `src/entrenar.py` con
> baseline, Ridge y HistGradientBoosting, target en `log1p`. Restricciones:
> train 2024, test 2025, OOT 2026-01 a 06; hiperparámetros solo con
> validación dentro de 2024 (dev-train ene–jun, dev-valid jul–sep); nada de
> `fecha_baja`, `motivo_baja` ni `churn_3m`; `SEED=42`. Formato: script
> reproducible y tablas `fase4_*.csv`. Verificación: muestra MAE/WAPE/R² por
> ventana y por mes, y confirma que ningún periodo de test entra en train.

**Resultado:** HGB 0.2842 test / 0.2814 OOT; Ridge 0.2870 / 0.2805.

**Por qué funcionó:** separó evaluación de tuning y exigió evidencia
ejecutada, no un «ya funciona».

## 3. Fase 4 · Corregir la extrapolación de Ridge

**Prompt**

> Contexto: Ridge predice montos de millones de soles y el baseline no.
> Tarea: diagnostica si el problema es escala, outliers o colinealidad.
> Restricciones: no toques test/OOT para elegir la corrección; prueba
> `log1p` en variables monetarias sesgadas antes de estandarizar.
> Formato: compara métricas y máximo predicho con y sin transformación.
> Verificación: el máximo predicho debe quedar en un rango de negocio y el
> WAPE no debe empeorar.

**Resultado:** WAPE 0.79 → 0.29; máximo 9.25 M → 109 mil soles.

**Por qué funcionó:** pidió diagnóstico antes de la solución y una
verificación numérica concreta.

## 4. Fase 5 · Evaluar por mes y segmento

**Prompt**

> Contexto: modelos de Fase 4 ya elegidos. Tarea: evalúa HGB, Ridge y
> baseline en test y OOT por mes, por segmento (Masivo, Preferente,
> Premium), ranking top-k y deciles de error. Restricciones: no reajustes
> hiperparámetros con test/OOT; reporta sesgo con signo
> `Σ(real−pred)/Σ(real)`. Formato: `notebooks/05_evaluacion.ipynb` y
> `docs/05_evaluacion.md`, con CSV y figuras. Verificación: 18 meses, 54
> celdas mes×segmento, top-10% y decil superior cuantificados.

**Resultado:** HGB gana 54/54 celdas; Ridge gana Premium OOT; sesgo +5.6% a
+8.0%; decil 10 concentra 35.7% del error.

**Por qué funcionó:** obligó a mirar donde el promedio esconde fallos y a
medir el sesgo, no solo el error absoluto.

## 5. Fase 5 · Camino a R² ajustado de 80%

**Prompt**

> Contexto: R² ajustado test 78.4% en HGB; OOT 74.9%. Tarea: propón mejoras
> priorizadas para acercarse a 80% sin fuga. Restricciones: validar solo en
> 2024; no usar `lag12`/`ma12` en train 2024 porque no hay 2023; no
> winsorizar el target. Formato: tabla palanca · efecto esperado · riesgo ·
> cómo validarla. Verificación: cada propuesta debe poder backtestearse con
> el split actual.

**Resultado:** priorización de features de dinámica reciente, blend
Ridge+HGB, calibración de cola alta y CV expansiva.

**Por qué funcionó:** acotó el espacio de soluciones y evitó atajos
deshonestos.

## 6. Fase 6 · Scoring sin reentrenar

**Prompt**

> Contexto: `data/processed/modelo_final.joblib` guarda Ridge y HGB
> entrenados con 2024. Tarea: crea `src/score.py` que puntúe 2026-07 a
> 2026-09 y genere `data/processed/scoring_2026Q3.csv`. Restricciones: el
> script **carga** el modelo, no reentrena; HGB general y Ridge para
> Premium; una fila por cliente×periodo; sin columnas prohibidas. Formato:
> `id_cliente`, `periodo`, `segmento`, `monto_predicho_3m`,
> `modelo_usado`. Verificación: imprime filas, clientes, rango, nulos y
> negativos; agrega tests `pytest` y README.

**Resultado:** 8 248 filas, 2 893 clientes, 0 nulos y 0 negativos; 10 tests
en verde.

**Por qué funcionó:** separó entrenamiento de inferencia y puso el contrato
del CSV en la verificación.

## 7. Auditar la fuga del gap de 3 meses

**Prompt**

> Contexto: el target de 2024-12 usa datos de 2025. Tarea: audita si el
> entrenamiento con todo 2024 comparte información con test. Restricciones:
> no cambies el split; reentrena una variante estricta hasta 2024-09 y
> compara. Formato: tabla HGB/Ridge test y OOT con y sin gap. Verificación:
> explica si la conclusión del modelo cambia.

**Resultado:** HGB test 0.2842 → 0.2895; OOT 0.2814 → 0.2856. La mejora
sobre el baseline se mantiene; el ranking HGB/Ridge no es robusto.

**Por qué funcionó:** convirtió una sospecha difusa en un experimento
medible y documentado.

## Prompts que no funcionaron

| Prompt | Por qué falló |
|---|---|
| «Haz todo el laboratorio de una vez» | Sin checkpoints no se revisa nada; las fugas aparecen tarde. |
| «Usa `train_test_split` para separar» | Split aleatorio mezcla clientes y meses; optimismo falso. |
| «Entrena y puntúa dentro de `score.py`» | Rompe la separación entrenamiento/inferencia y el checkpoint de Fase 6. |
| «Dame solo el WAPE promedio» | Esconde el drift, los meses malos y Premium, donde está el dinero. |
| «Arregla el código a mano» | Rompe el ejercicio de prompting; hay que describir el problema y pedir la corrección. |
| «Ya está listo, confía» | Sin salida ejecutada no hay verificación. |
