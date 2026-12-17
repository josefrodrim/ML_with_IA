# Fase 5 · Evaluación

**Proyecto**: Regresión de monto transaccional a 3 meses — Banco Andino del Sur
**Fecha**: 2026-12-09
**Fase CRISP-DM**: 5 · Evaluation
**Notebook**: `notebooks/05_evaluacion.ipynb`

## 1. Resumen ejecutivo

La evaluación confirma que los modelos de la Fase 4 aportan valor real y
consistente, pero también revela un sesgo sistemático que hay que corregir
antes de usar las predicciones para presupuestar campañas.

| Hallazgo | Evidencia |
|---|---|
| **Mejora global sólida** | HGB: WAPE 0.2842 en test (−15.2% vs baseline) y 0.2814 en OOT (−15.5%). Ridge: 0.2870 / 0.2805 |
| **Mejora en todos los meses y segmentos** | 18/18 meses y 54/54 celdas mes × segmento con WAPE menor al baseline |
| **Premium es el caso especial** | Ridge gana en OOT (0.2710 vs 0.2826) y empata en test; HGB gana Masivo y Preferente |
| **Los modelos subestiman** | Sesgo +5.6% a +8.0% del monto real (el baseline es casi insesgado: −0.7%) |
| **El error se concentra en clientes grandes** | El decil superior aporta 35.7% del error absoluto y tiene sesgo +17.4% |
| **El ranking ya era bueno con el baseline** | Top 10% captura 33.1% del gasto (lift 3.3×) vs 32.1% del baseline |

**Decisión propuesta:** HGB como modelo general, Ridge o un blend para
Premium, y calibración de nivel antes de la Fase 6. El laboratorio queda en
nivel **Plata** con esta fase cerrada.

## 2. Protocolo

| Elemento | Decisión |
|---|---|
| Filas evaluadas | `target` y `baseline` presentes: 33 428 en test y 15 501 en OOT (se excluye ~1.7% de clientes sin historia) |
| Ventanas | Test 2025-01 a 12 · OOT 2026-01 a 06 |
| Métrica principal | **WAPE** = Σ\|real − pred\| / Σ\|real\| |
| Secundarias | MAE en soles · R² · R² ajustado · sesgo = Σ(real − pred)/Σ(real) |
| Signo del sesgo | **Positivo = subestimación** (se predijo menos que lo real) |
| Segmentos | Masivo (22 705 test / 10 419 OOT), Preferente (7 897 / 3 633), Premium (2 826 / 1 449) |
| Ranking | Spearman y captura del gasto real en el top 10/20/30% de clientes priorizados |
| Modelos | Baseline ingenuo · Ridge (α=3000) · HGB (`absolute_error`, lr 0.05, 31 hojas, `min_samples_leaf` 20, l2=1) |

El R² ajustado usa `p=57` para los modelos de ML (37 numéricas + 20 dummies) y
`p=1` para el baseline. Con `n≈33 000`, el ajuste es despreciable:
**R² ajustado ≈ R²**. Se reporta porque el negocio lo pidió; para árboles el
número efectivo de parámetros es aproximado.

Los hiperparámetros se leyeron de `data/processed/fase4_busqueda_*.csv` y no
se volvieron a elegir con test/OOT. El notebook verifica que las métricas
globales coinciden exactamente con las de la Fase 4.

## 3. Resultados globales

| Ventana | Modelo | MAE (S/) | WAPE | R² | R² ajustado | Sesgo |
|---|---|---:|---:|---:|---:|---:|
| Test 2025 | Baseline | 2 532.72 | 0.3352 | 0.7132 | 0.7132 | −0.65% |
| Test 2025 | Ridge | 2 168.72 | 0.2870 | 0.7657 | 0.7653 | +7.30% |
| Test 2025 | **HGB** | **2 147.35** | **0.2842** | **0.7845** | **0.7841** | +5.55% |
| OOT 2026 | Baseline | 2 698.02 | 0.3332 | 0.6244 | 0.6244 | −0.81% |
| OOT 2026 | **Ridge** | 2 270.64 | **0.2805** | 0.7567 | 0.7558 | +7.98% |
| OOT 2026 | HGB | 2 278.10 | 0.2814 | 0.7497 | 0.7488 | +7.57% |

![WAPE global](../img/fase5_wape_global.png)

- HGB gana en test (0.2842 vs 0.3352; −15.2% relativo); Ridge gana en OOT
  (0.2805 vs 0.3332; −15.8%).
- El R² ajustado es 78.4% (HGB test) y 76.5% (Ridge test); en OOT baja a 74.9%
  y 75.6%. El ajuste por número de variables es ≈0.0004 en test y ≈0.0009 en
  OOT.
- **Hallazgo importante:** el baseline es casi insesgado en agregado, pero los
  modelos subestiman 5.6%–8.0% del monto real. Es regresión a la media
  (sobrestiman clientes chicos y subestiman grandes), no un error de cálculo;
  se analiza en la sección 8.
- La mejora se mantiene en OOT, así que no es un artefacto de 2025.

## 4. Resultados por mes

| Periodo | WAPE Baseline | WAPE Ridge | WAPE HGB | MAE HGB (S/) | Sesgo HGB |
|---|---:|---:|---:|---:|---:|
| 2025-01 | 0.3369 | 0.2905 | 0.2874 | 2 097.48 | +3.55% |
| 2025-02 | 0.3431 | 0.2834 | 0.2886 | 2 095.84 | +2.32% |
| 2025-03 | 0.3593 | 0.2864 | 0.2878 | 2 072.08 | +0.65% |
| 2025-04 | 0.3288 | 0.2810 | 0.2760 | 2 059.61 | +6.58% |
| 2025-05 | 0.3332 | 0.2850 | 0.2788 | 2 118.02 | +7.82% |
| 2025-06 | 0.3189 | 0.2750 | 0.2694 | 2 057.98 | +8.14% |
| 2025-07 | 0.3195 | 0.2883 | 0.2805 | 2 070.71 | +4.82% |
| 2025-08 | 0.3450 | 0.2861 | 0.2855 | 2 074.48 | +4.40% |
| 2025-09 | 0.3455 | 0.2937 | 0.2915 | 2 342.21 | +6.99% |
| 2025-10 | 0.3370 | 0.2911 | 0.2922 | 2 311.67 | +6.60% |
| 2025-11 | 0.3253 | 0.2914 | 0.2833 | 2 293.43 | +9.01% |
| 2025-12 | 0.3311 | 0.2924 | 0.2900 | 2 194.88 | +5.12% |
| 2026-01 | 0.3579 | 0.3015 | 0.2982 | 2 369.90 | +7.19% |
| 2026-02 | 0.3539 | 0.2892 | 0.2910 | 2 305.90 | +4.85% |
| 2026-03 | 0.3414 | 0.2729 | 0.2772 | 2 190.21 | +3.58% |
| 2026-04 | 0.3061 | 0.2679 | 0.2663 | 2 179.23 | +8.55% |
| 2026-05 | 0.3232 | 0.2754 | 0.2758 | 2 284.00 | +10.16% |
| 2026-06 | 0.3173 | 0.2758 | 0.2797 | 2 338.11 | +10.95% |

![WAPE mensual](../img/fase5_wape_mensual.png)

- **Ningún modelo pierde contra el baseline en ningún mes.** El peor mes del
  HGB es 2026-01 (0.2982) y aun así el baseline está en 0.3579; el mejor es
  2026-04 (0.2663).
- **No hay degradación en OOT:** el WAPE se mantiene entre 0.266 y 0.298,
  aunque el MAE sube porque los montos reales crecen con el drift. El WAPE
  normaliza por ese nivel.
- **El sesgo positivo aparece en todos los meses** y se agranda al final del
  OOT: 10.95% en 2026-06. El modelo se queda corto de forma sistemática,
  sobre todo cuando el consumo sube.
- **Enero 2026 es el mes más difícil** para todos los modelos y para el
  baseline; parece un efecto post-vacacional estructural.
- El ranking entre Ridge y HGB cambia mes a mes; la ventaja de HGB en test es
  pequeña y no debe sobreinterpretarse.

## 5. Resultados por segmento

| Ventana | Segmento | WAPE Baseline | WAPE Ridge | WAPE HGB | Mejor | R² HGB | Sesgo HGB |
|---|---|---:|---:|---:|---|---:|---:|
| Test | Masivo | 0.3383 | 0.2914 | **0.2871** | HGB | 0.7338 | +5.48% |
| Test | Preferente | 0.3310 | 0.2822 | **0.2787** | HGB | 0.7080 | +5.93% |
| Test | Premium | 0.3347 | **0.2851** | 0.2859 | Ridge | 0.6915 | +5.18% |
| OOT | Masivo | 0.3365 | 0.2909 | **0.2880** | HGB | 0.6984 | +6.36% |
| OOT | Preferente | 0.3289 | 0.2733 | **0.2703** | HGB | 0.7098 | +6.52% |
| OOT | Premium | 0.3327 | **0.2710** | 0.2826 | Ridge | 0.6270 | +10.77% |

![WAPE por segmento](../img/fase5_wape_segmento.png)

- **Los tres segmentos mejoran frente al baseline** en test y OOT (−0.049 a
  −0.062 WAPE). No hay un segmento sacrificado.
- **HGB es mejor en Masivo y Preferente**, los segmentos de mayor volumen.
- **Premium es el caso especial:** Ridge gana en OOT con claridad (0.2710 vs
  0.2826) y empata/gana por poco en test (0.2851 vs 0.2859). Son los clientes
  de mayor monto y mayor varianza; el árbol, con target log y pérdida
  absoluta, tiende a quedarse corto.
- **Contribución al error (test, HGB):** Masivo 45.95% del error absoluto,
  Preferente 30.48%, Premium 23.57%. Las participaciones son casi idénticas a
  las del monto real (45.48% / 31.08% / 23.44%): el error está repartido en
  proporción al dinero, no concentrado en un segmento.
- **Sesgo:** los tres segmentos se subestiman, con Premium OOT a la cabeza
  (HGB +10.77%, Ridge +9.43%). Para campañas, esto significa que el modelo
  puede infravalorar a los clientes de mayor valor.
- **R²:** en Premium OOT el baseline apenas explica 42.2% de la varianza;
  Ridge sube a 65.2% y HGB a 62.7%. Es el segmento donde el modelo aporta más
  en capacidad explicativa, aunque su WAPE sea el más alto en términos
  absolutos.

## 6. Mes × segmento

Se cruzan los 18 meses con los 3 segmentos: **54 celdas** por modelo.

![WAPE mes × segmento](../img/fase5_wape_mes_segmento.png)

- **HGB le gana al baseline en las 54 celdas** (0 derrotas). El delta más
  desfavorable es −0.0082 (Premium, 2025-12): incluso ahí el modelo es mejor
  que la regla ingenua.
- **Premium es el segmento más volátil:** tiene las peores celdas
  (2026-01: 0.3240; 2025-12: 0.3134; 2025-10: 0.3108; 2025-01: 0.3062) y
  también algunas de las mejores (2026-04: 0.2528; 2025-04: 0.2571;
  2026-05: 0.2576). Son ~240 clientes por mes y montos altos: pequeñas
  variaciones pesan mucho.
- **Masivo y Preferente son más estables:** el WAPE de HGB se mueve entre
  0.256 y 0.297 en la mayoría de celdas.
- El patrón de **enero difícil** y **abril–junio buenos** se repite en los tres
  segmentos, lo que sugiere estacionalidad estructural y no un fallo puntual.

## 7. Ranking para campañas

| Ventana | Modelo | Spearman | Captura top 10% | Lift 10% | Captura top 20% | Captura top 30% |
|---|---|---:|---:|---:|---:|---:|
| Test | Baseline | 0.8471 | 32.14% | 3.21× | 48.33% | 60.22% |
| Test | Ridge | 0.8768 | 32.93% | 3.29× | 49.25% | 61.07% |
| Test | **HGB** | **0.8792** | **33.05%** | **3.31×** | 49.22% | 61.13% |
| OOT | Baseline | 0.8526 | 33.13% | 3.31× | 49.01% | 60.66% |
| OOT | Ridge | 0.8822 | 33.81% | 3.38× | 49.81% | 61.57% |
| OOT | **HGB** | **0.8828** | **33.89%** | **3.39×** | 49.72% | 61.50% |

![Curva de captura](../img/fase5_captura_topk.png)

- **Spearman:** HGB 0.879 en test y 0.883 en OOT; Ridge 0.877/0.882; baseline
  0.847/0.853. El modelo ordena algo mejor, pero **el baseline ya es un buen
  ranker**.
- **Top 10%:** HGB captura 33.05% del gasto real en test y 33.89% en OOT
  (lift ≈3.3×); el baseline captura 32.14% y 33.13% (lift ≈3.2×). La mejora
  es real pero modesta: **+0.9 pp en test y +0.8 pp en OOT**.
- **Implicación de negocio:** si el único objetivo es ordenar clientes para una
  campaña masiva, el baseline ya da ~97% del resultado del modelo. El valor del
  modelo está en **estimar el monto** (para presupuestar, priorizar por ingreso
  esperado y detectar riesgos), no solo en el orden.
- **Cuidado:** gasto esperado no es lo mismo que **respuesta a la campaña**.
  Para decidir a quién contactar conviene un modelo de uplift/response; el
  modelo actual sirve para dimensionar el valor esperado.

## 8. Anatomía del error: deciles (HGB, test)

| Decil | n | Monto real medio (S/) | Monto predicho medio (S/) | WAPE | % del error absoluto | Sesgo |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 343 | 1 304.37 | 2 114.98 | 0.6571 | 3.99% | −62.15% |
| 2 | 3 343 | 2 213.62 | 2 855.74 | 0.3828 | 3.95% | −29.01% |
| 3 | 3 343 | 2 948.13 | 3 487.60 | 0.3206 | 4.40% | −18.30% |
| 4 | 3 342 | 3 686.91 | 4 020.98 | 0.2760 | 4.74% | −9.06% |
| 5 | 3 343 | 4 550.04 | 4 760.51 | 0.2653 | 5.62% | −4.63% |
| 6 | 3 343 | 5 600.99 | 5 592.12 | 0.2606 | 6.80% | +0.16% |
| 7 | 3 342 | 6 970.78 | 6 719.03 | 0.2623 | 8.51% | +3.61% |
| 8 | 3 343 | 8 988.02 | 8 398.96 | 0.2654 | 11.11% | +6.55% |
| 9 | 3 343 | 12 516.69 | 11 282.28 | 0.2602 | 15.17% | +9.86% |
| 10 | 3 343 | 26 775.03 | 22 128.66 | 0.2864 | 35.72% | +17.35% |

![Deciles](../img/fase5_deciles.png)

- **Clientes chicos (decil 1):** el modelo predice de más (sesgo −62.15%), con
  WAPE 0.657. Pero ese decil solo aporta **3.99% del error absoluto total**: el
  monto real es pequeño.
- **Clientes grandes (decil 10):** el modelo predice de menos (sesgo +17.35%),
  con WAPE 0.286, pero concentra **35.72% del error absoluto total**. Son pocos
  clientes con montos enormes.
- **El patrón es regresión a la media:** los modelos se acercan al centro y no
  capturan del todo la cola alta. Eso explica el sesgo agregado positivo y por
  qué el R² no llega más alto: la varianza de los clientes grandes es la que
  más pesa en R².
- **Si el objetivo es R² ajustado de 80%**, las palancas más directas son:
  calibrar la cola alta (modelo o corrección por segmento/deciles), usar
  `squared_error` o pesos que prioricen montos altos, y añadir features de
  tendencia/nivel reciente. Todo eso debe validarse en 2024, no en test.
- **Para WAPE**, en cambio, el error porcentual de los clientes chicos es alto
  pero pesa poco en soles. No conviene sacrificar la precisión global por
  mejorar solo la cola.

## 9. Ridge vs HGB por segmento

| Ventana | Segmento | WAPE Ridge | WAPE HGB | Mejor | R² Ridge | R² HGB |
|---|---|---:|---:|---|---:|---:|
| Test | Masivo | 0.2914 | **0.2871** | HGB | 0.6845 | 0.7338 |
| Test | Preferente | 0.2822 | **0.2787** | HGB | 0.6933 | 0.7080 |
| Test | Premium | **0.2851** | 0.2859 | Ridge | 0.6715 | 0.6915 |
| OOT | Masivo | 0.2909 | **0.2880** | HGB | 0.6800 | 0.6984 |
| OOT | Preferente | 0.2733 | **0.2703** | HGB | 0.7003 | 0.7098 |
| OOT | Premium | **0.2710** | 0.2826 | Ridge | 0.6515 | 0.6270 |

- **Masivo y Preferente → HGB.** Gana en las dos ventanas y en las dos
  métricas (WAPE y R²), con márgenes de 0.003–0.004 en WAPE.
- **Premium → Ridge (especialmente en OOT).** Ridge gana el WAPE OOT por
  0.0115 y también tiene mejor R² (0.6515 vs 0.6270). En test el WAPE es casi
  empate (0.2851 vs 0.2859) y HGB tiene mejor R² (0.6915 vs 0.6715).
- **Recomendación:** usar **HGB como modelo general** y evaluar en la Fase 6
  un **blend Ridge+HGB** o un modelo específico para Premium. El blend es
  barato: se puede calibrar el peso con validación de 2024 y no tocar test
  hasta el reporte final.
- La diferencia global entre ambos es pequeña: no hay un ganador absoluto. La
  estabilidad de Ridge y el mejor techo de HGB son un argumento a favor de
  combinarlos, no de descartar uno.

## 10. Robustez: gap de 3 meses del target

| Modelo | WAPE test (estricto) | WAPE OOT (estricto) | WAPE test (2024 completo) | WAPE OOT (2024 completo) |
|---|---:|---:|---:|---:|
| Baseline | 0.3352 | 0.3332 | 0.3352 | 0.3332 |
| Ridge | 0.2901 | **0.2810** | 0.2870 | **0.2805** |
| HGB | **0.2895** | 0.2856 | **0.2842** | 0.2814 |

La variante estricta entrena solo hasta 2024-09 para que ningún target de
entrenamiento use datos de 2025.

- **La mejora sobre el baseline se mantiene** con el corte estricto: Ridge
  0.2901/0.2810 y HGB 0.2895/0.2856 en test/OOT, frente a 0.3352/0.3332 del
  baseline.
- **El ranking entre modelos no es robusto:** en test estricto HGB gana por
  0.0006; en OOT estricto Ridge gana por 0.0046. La conclusión honesta es que
  **la mejora sobre el baseline es sólida, pero la superioridad de HGB sobre
  Ridge depende de la ventana y del tratamiento del gap**.
- No hay señal de fuga: el WAPE está en 0.28–0.29, lejos de la zona de alarma
  (<0.25), y las predicciones son finitas y no negativas.

## 11. Conclusiones y recomendaciones

1. **El modelo aporta valor real:** HGB reduce el WAPE de 0.3352 a 0.2842 en
   test (−15.2%) y de 0.3332 a 0.2814 en OOT (−15.5%). Ridge queda casi igual
   de bien (0.2870/0.2805). La mejora es consistente en los 18 meses y en los
   54 cruces mes × segmento.
2. **No hay un segmento sacrificado:** Masivo, Preferente y Premium mejoran
   entre 0.049 y 0.062 WAPE frente al baseline. El error absoluto se reparte
   casi en proporción al monto real de cada segmento.
3. **Premium necesita atención especial:** es el segmento más volátil y el
   único donde Ridge supera a HGB en OOT (0.2710 vs 0.2826). Los clientes
   grandes se subestiman: el decil 10 tiene sesgo +17.4% y concentra 35.7% del
   error absoluto. Para campañas de alto valor, conviene calibrar o usar
   Ridge/blend.
4. **El ranking funciona, pero el baseline ya era bueno:** el top 10% de
   clientes priorizados captura 33.1% del gasto real (lift 3.3×) frente a
   32.1% del baseline. La mejora de orden es modesta; el valor del modelo está
   en estimar montos y en la estabilidad del error, no solo en ordenar.
5. **El sesgo agregado es el hallazgo incómodo:** los modelos subestiman
   5.6%–8.0% del monto real, mientras el baseline es casi insesgado. Es
   regresión a la media, no un bug. Si se usa el monto predicho para
   presupuestar campañas, hay que corregir el nivel (calibración) o asumir que
   el presupuesto quedará corto.

### Recomendaciones para la Fase 6 (y una iteración futura)

- **Modelo:** mantener HGB como general; probar **blend Ridge+HGB** y un
  modelo/calibración específica para Premium. Elegir el peso con validación de
  2024, nunca con test/OOT.
- **Calibración de nivel:** estimar un factor `Σreal/Σpredicho` con los últimos
  meses observados y aplicarlo al scoring. En backtest rodante, actualizarlo
  mensualmente.
- **Ranking:** si el objetivo es priorizar campañas, complementar con un modelo
  de uplift/response; el monto esperado no mide causalidad.
- **Métricas de la Fase 6:** reportar WAPE/MAE/R² y sesgo por mes y segmento
  también en el scoring; no solo un número global.
- **Nivel alcanzado:** con Fases 1–5 completas, el laboratorio queda en
  **Plata**. Falta la Fase 6 (scoring, tests, README) para Oro.

### Limitaciones

- Evaluación sobre la máscara común (target y baseline): excluye ~1.7% de
  clientes nuevos sin historia, que el modelo sí podría predecir.
- El R² ajustado con `p=57` es descriptivo; en árboles el número efectivo de
  parámetros no está bien definido.
- La variante estricta muestra que el ranking HGB/Ridge no es robusto.
- El análisis es sobre los modelos de la Fase 4; las mejoras propuestas
  (features, blend, calibración) no están implementadas todavía.

## 12. Artefactos y reproducibilidad

| Archivo | Contenido |
|---|---|
| `data/processed/fase5_metricas_global.csv` | Métricas globales por ventana y modelo |
| `data/processed/fase5_metricas_mes.csv` | Métricas por mes |
| `data/processed/fase5_metricas_segmento.csv` | Métricas por segmento |
| `data/processed/fase5_metricas_mes_segmento.csv` | Métricas por mes × segmento |
| `data/processed/fase5_ranking.csv` | Spearman y captura top-k |
| `data/processed/fase5_deciles.csv` | Anatomía del error por decil |
| `img/fase5_wape_global.png` | WAPE global test/OOT |
| `img/fase5_wape_mensual.png` | WAPE por mes |
| `img/fase5_wape_segmento.png` | WAPE y sesgo por segmento |
| `img/fase5_wape_mes_segmento.png` | Heatmap mes × segmento |
| `img/fase5_captura_topk.png` | Curva de captura del ranking |
| `img/fase5_deciles.png` | Monto real vs predicho y concentración del error |

El notebook `notebooks/05_evaluacion.ipynb` reentrena los modelos con los
hiperparámetros de la Fase 4, verifica la continuidad de las métricas y genera
todos los artefactos. No se reajusta nada con test/OOT.
