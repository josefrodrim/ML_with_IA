# ML with IA

🇪🇸 [Español](#español) · 🇬🇧 [English](#english)

---

## Español

**Curso 2: Machine Learning End-to-End con IA.** Material de clase: presentaciones, notebooks interactivos y laboratorios. Cada tema se construye desde cero y se trabaja junto a asistentes de IA (Copilot, Claude, Codex, OpenCode).

> **Regla de oro del curso:** la IA escribe, tú verificas. Todos los datos son simulados; nunca pegues datos reales de clientes en una herramienta de IA.

### Contenido

| Clase | Tema | Notebook | Presentación |
|---|---|---|---|
| 1 | Gradient Descent desde cero con IA | [notebook](Clase_1/notebooks/Clase_01_Gradient_Descent_con_IA.ipynb) | [ppt](Clase_1/ppt/Clase_01_Gradient_Descent_con_IA.pptx) |
| 2 | Regresión lineal y logística avanzadas, y Regularización | [notebook](Clase_2/notebooks/Clase_02_Regresion_Logistica_y_Regularizacion.ipynb) | [ppt](Clase_2/ppt/Clase_02_Regresion_Logistica_y_Regularizacion.pptx) |
| 3 | KNN, SVM y Árboles de Decisión con IA | [notebook](Clase_3/notebooks/Clase_03_KNN_SVM_Arboles_con_IA.ipynb) | [ppt](Clase_3/ppt/Clase_03_KNN_SVM_Arboles_con_IA.pptx) |
| 4 | Laboratorio 1: Regresión con datos temporales (CRISP-DM completo) | [notebooks](Clase_04_laboratorio%201/notebooks) · [README](Clase_04_laboratorio%201/README.md) | [ppt](Clase_04_laboratorio%201/Laboratorio_Regresion_OpenCode.pptx) |
| 5 | Ensambles: Bagging, Random Forest y Boosting con IA | [notebook](Clase_05/Notebook/Clase_05_Ensambles_Bagging_RF_Boosting_con_IA.ipynb) | [ppt](Clase_05/PPT/Clase_05_Ensambles_Bagging_RF_Boosting_con_IA.pptx) |

Material de apoyo: [Kit de instalación: Git, VS Code, Antigravity, Cursor y GitHub](Clase_1/ppt/Kit_Instalacion_Git_VSCode_Antigravity_Cursor_GitHub.pptx).

### Clase 1 · Gradient Descent desde cero con IA

- Regresión lineal como recta y función de costo $J(w,b)$
- Gradiente: derivación y verificación numérica
- Algoritmo de Gradient Descent y el learning rate $\alpha$
- Regresión lineal múltiple vectorizada y escalamiento z-score
- Batch, Mini-batch y Stochastic Gradient Descent
- Laboratorio con IA: encontrar bugs, generar código y auditar código de ML generado por IA

El notebook incluye visualizaciones interactivas (ipywidgets + Plotly) y animaciones.

### Clase 2 · Regresión lineal y logística avanzadas, y Regularización

- Regresión lineal simple y múltiple, ecuación normal e interpretación de coeficientes
- Métricas: RMSE, MAE y $R^2$
- Inferencia con statsmodels, variables categóricas (dummies) y transformación logarítmica
- Diagnóstico de residuos, outliers, leverage y multicolinealidad (VIF)
- Regresión logística: sigmoide, odds y log-odds, log-loss, frontera y umbral de decisión
- Sobreajuste y regularización: Ridge, Lasso y ElasticNet
- Laboratorio con IA: auditar bugs, geometría del modelo y caminos de regularización

### Clase 3 · KNN, SVM y Árboles de Decisión con IA

- KNN: la trampa de la escala, elección de $k$ y la maldición de la dimensionalidad
- SVM: margen blando e hiperparámetro $C$, kernel trick y $\gamma$
- Árboles de decisión: criterio Gini, mejor corte, poda e inestabilidad
- Laboratorio con IA: implementar un árbol desde cero y comparar agentes (Codex vs OpenCode)

El Reto 4 de esta clase pide crear un paquete local `arbol_lab` (no incluido en el repo) antes de ejecutar las celdas finales.

### Clase 4 · Laboratorio 1: Regresión con datos temporales

Proyecto CRISP-DM completo, de negocio a scoring, hecho con agentes de IA. Empresa ficticia: **Banco Andino del Sur**. Marketing quiere predecir `monto_trx_prox_3m`, el monto (S/) que cada cliente transaccionará en los 3 meses siguientes, para priorizar campañas de consumo.

- **Datos:** panel de 98 819 filas `id_cliente × periodo`, ~5 000 clientes y 33 meses (2024-01 a 2026-09), en 5 CSV. Tiene drift (~+13% del monto promedio) y estacionalidad (jul–ago son los meses más bajos).
- **Split temporal:** train 2024, test 2025, OOT 2026-01 a 2026-06 y scoring 2026-07 a 2026-09 (sin target).
- **Métricas:** WAPE (principal) y MAE en soles, siempre por mes y contra un baseline (`3 × promedio de los últimos 3 meses`).
- **Modelos:** Ridge (α=3000) e HistGradientBoosting (`absolute_error`).
- **Resultado:** HGB baja el WAPE de 0.3352 a 0.2842 en test (−15.2%) y Ridge de 0.3332 a 0.2805 en OOT (−15.8%). La mejora se sostiene en 18/18 meses y 54/54 celdas mes × segmento.
- **Despliegue:** `src/score.py` carga `modelo_final.joblib` sin reentrenar y genera `scoring_2026Q3.csv` (8 248 filas). Usa HGB en general y Ridge en Premium. `pytest -q` corre 10 pruebas sobre el contrato del scoring.
- **Fuga documentada:** el target de 2024-10 a 2024-12 mira a 2025 (test). La variante con gap de 3 meses empeora el WAPE en ~0.005, pero la conclusión no cambia.
- `AGENTS.md` fija las reglas duras para cualquier agente: `SEED=42`, `data/raw/` nunca se edita, lags solo con `shift` positivo y verificación con salida antes de decir «listo».

Detalle completo, resultados y cómo ejecutarlo en el [README del laboratorio](Clase_04_laboratorio%201/README.md).

### Clase 5 · Ensambles: Bagging, Random Forest y Boosting con IA

- **El punto de partida:** el árbol solo vs el «voto de los 6» de la clase 3
- **Sabiduría de las multitudes:** teorema del jurado de Condorcet y por qué importa la correlación entre modelos
- **Bagging desde cero:** bootstrap, ~36.8% de clientes fuera de cada muestra y error out-of-bag (OOB)
- **Random Forest:** decorrelacionar árboles con `max_features`, Extra Trees, y la trampa de la importancia MDI frente a la importancia por permutación
- **AdaBoost desde cero:** pesos que persiguen a los clientes mal clasificados
- **Gradient Boosting desde cero:** el gradient descent de la clase 1 aplicado con árboles; pseudo-residuo $y - p$ en clasificación
- **XGBoost, LightGBM y CatBoost:** preparación de datos para cada librería, categóricas nativas, early stopping y comparación con todos los modelos del curso en el mismo caso tabular
- **Tuning de LightGBM:** comparación de cuatro estrategias con los mismos 3 folds y ~30 pruebas cada una:

  | Método | AUC CV | AUC val | Idea |
  |---|---:|---:|---|
  | Por defecto | 0.9200 | 0.9188 | Valores de fábrica |
  | Grid search | 0.9253 | 0.9216 | 27 combinaciones fijas de 3 hiperparámetros |
  | Búsqueda aleatoria | 0.9249 | 0.9229 | 30 combinaciones sorteadas de 7 hiperparámetros |
  | Optuna (TPE) | 0.9252 | 0.9221 | 30 pruebas que aprenden de las anteriores |

  Las tres búsquedas superan a los valores por defecto (~+0.005 de AUC). Entre ellas, la diferencia (~0.001) es ruido. El notebook incluye las tablas de hiperparámetros y la curva de convergencia de cada método.
- **Restricciones monótonas** (`monotone_constraints`) para modelos que un comité de riesgos pueda aceptar
- **Laboratorio con IA, 5 retos:** auditar un bagging con bugs, AdaBoost con Copilot, derivar $y - p$ con Claude, duelo de agentes Codex vs OpenCode (`boost_lab` con tests) y Claude como revisor de un plan de tuning
- Errores frecuentes, glosario y tarea (Extra Trees desde cero, stacking y monotonía)

Incluye 4 interactivos (ipywidgets) y 3 animaciones.

### Estructura

```
ML_with_IA/
├── Clase_1/
│   ├── notebooks/                 # Jupyter notebooks
│   └── ppt/                       # Presentaciones
├── Clase_2/
│   ├── notebooks/
│   └── ppt/
├── Clase_3/
│   ├── notebooks/
│   └── ppt/
├── Clase_04_laboratorio 1/        # Laboratorio CRISP-DM de regresión
│   ├── AGENTS.md                  # Reglas para agentes de IA
│   ├── data/raw/                  # 5 CSV originales (no se editan)
│   ├── data/processed/            # Panel, modelo, scoring y métricas
│   ├── docs/                      # Negocio y evaluación
│   ├── notebooks/                 # 02_eda … 06_despliegue
│   ├── src/                       # preparar.py, entrenar.py, score.py
│   ├── tests/                     # test_score.py
│   └── img/
├── Clase_05/
│   ├── Notebook/
│   └── PPT/
├── requirements.txt
└── README.md
```

### Instalación

Requisitos: Python 3.10+ y Git.

```bash
git clone https://github.com/josefrodrim/ML_with_IA.git
cd ML_with_IA
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Uso

**VS Code (recomendado):**

1. Abre la carpeta `ML_with_IA` (File → Open Folder).
2. Instala las extensiones **Python** y **Jupyter** de Microsoft.
3. Abre un notebook y elige el kernel `.venv` en "Select Kernel".

El archivo `.vscode/settings.json` ya apunta al intérprete del `.venv`.

**Jupyter Lab:**

```bash
source .venv/bin/activate
jupyter lab
```

**Laboratorio de la Clase 4:**

```bash
cd "Clase_04_laboratorio 1"
python src/entrenar.py   # entrena, evalúa y guarda modelo_final.joblib
python src/score.py      # scoring 2026-07 a 2026-09
pytest -q                # 10 pruebas del contrato del scoring
```

### Librerías

- **Base:** `numpy`, `pandas`, `scikit-learn`, `scipy`, `statsmodels`, `joblib`
- **Ensambles y boosting:** `xgboost`, `lightgbm`, `catboost`
- **Ajuste de hiperparámetros:** `optuna`
- **Visualización:** `matplotlib`, `plotly`, `ipywidgets`
- **Entorno:** `jupyterlab`, `ipykernel`, `pytest`

Las versiones mínimas están en [requirements.txt](requirements.txt).

---

## English

**Course 2: End-to-End Machine Learning with AI.** Class material: slides, interactive notebooks and labs. Every topic is built from scratch and worked on together with AI assistants (Copilot, Claude, Codex, OpenCode).

> **Course golden rule:** the AI writes, you verify. All data is simulated; never paste real customer data into an AI tool.

The material itself (notebooks, slides and code comments) is in Spanish.

### Contents

| Class | Topic | Notebook | Slides |
|---|---|---|---|
| 1 | Gradient Descent from scratch with AI | [notebook](Clase_1/notebooks/Clase_01_Gradient_Descent_con_IA.ipynb) | [ppt](Clase_1/ppt/Clase_01_Gradient_Descent_con_IA.pptx) |
| 2 | Advanced linear and logistic regression, and regularization | [notebook](Clase_2/notebooks/Clase_02_Regresion_Logistica_y_Regularizacion.ipynb) | [ppt](Clase_2/ppt/Clase_02_Regresion_Logistica_y_Regularizacion.pptx) |
| 3 | KNN, SVM and Decision Trees with AI | [notebook](Clase_3/notebooks/Clase_03_KNN_SVM_Arboles_con_IA.ipynb) | [ppt](Clase_3/ppt/Clase_03_KNN_SVM_Arboles_con_IA.pptx) |
| 4 | Lab 1: Regression with time-series panel data (full CRISP-DM) | [notebooks](Clase_04_laboratorio%201/notebooks) · [README](Clase_04_laboratorio%201/README.md) | [ppt](Clase_04_laboratorio%201/Laboratorio_Regresion_OpenCode.pptx) |
| 5 | Ensembles: Bagging, Random Forest and Boosting with AI | [notebook](Clase_05/Notebook/Clase_05_Ensambles_Bagging_RF_Boosting_con_IA.ipynb) | [ppt](Clase_05/PPT/Clase_05_Ensambles_Bagging_RF_Boosting_con_IA.pptx) |

Supporting material: [Setup kit: Git, VS Code, Antigravity, Cursor and GitHub](Clase_1/ppt/Kit_Instalacion_Git_VSCode_Antigravity_Cursor_GitHub.pptx).

### Class 1 · Gradient Descent from scratch with AI

- Linear regression as a line and the cost function $J(w,b)$
- Gradient: derivation and numerical check
- The Gradient Descent algorithm and the learning rate $\alpha$
- Vectorized multiple linear regression and z-score scaling
- Batch, Mini-batch and Stochastic Gradient Descent
- AI lab: find bugs, generate code and audit AI-generated ML code

The notebook includes interactive visualizations (ipywidgets + Plotly) and animations.

### Class 2 · Advanced linear and logistic regression, and regularization

- Simple and multiple linear regression, normal equation and coefficient interpretation
- Metrics: RMSE, MAE and $R^2$
- Inference with statsmodels, categorical variables (dummies) and log transform
- Residual diagnostics, outliers, leverage and multicollinearity (VIF)
- Logistic regression: sigmoid, odds and log-odds, log-loss, decision boundary and threshold
- Overfitting and regularization: Ridge, Lasso and ElasticNet
- AI lab: audit bugs, model geometry and regularization paths

### Class 3 · KNN, SVM and Decision Trees with AI

- KNN: the scaling trap, choosing $k$ and the curse of dimensionality
- SVM: soft margin and the $C$ hyperparameter, kernel trick and $\gamma$
- Decision trees: Gini criterion, best split, pruning and instability
- AI lab: build a tree from scratch and compare agents (Codex vs OpenCode)

Challenge 4 of this class asks you to create a local package `arbol_lab` (not included in the repo) before running the final cells.

### Class 4 · Lab 1: Regression with time-series panel data

A full CRISP-DM project, from business understanding to scoring, built with AI agents. Fictional company: **Banco Andino del Sur**. Marketing wants to predict `monto_trx_prox_3m`, the amount (PEN) each customer will transact over the next 3 months, to prioritize spending campaigns.

- **Data:** a panel of 98,819 `customer × month` rows, ~5,000 customers and 33 months (2024-01 to 2026-09), in 5 CSV files. It has drift (~+13% in the average amount) and seasonality (July–August are the lowest months).
- **Time-based split:** train 2024, test 2025, OOT 2026-01 to 2026-06, and scoring 2026-07 to 2026-09 (no target).
- **Metrics:** WAPE (primary) and MAE in soles, always reported per month and against a baseline (`3 × average of the last 3 months`).
- **Models:** Ridge (α=3000) and HistGradientBoosting (`absolute_error`).
- **Result:** HGB lowers WAPE from 0.3352 to 0.2842 on test (−15.2%) and Ridge from 0.3332 to 0.2805 on OOT (−15.8%). The gain holds in 18/18 months and 54/54 month × segment cells.
- **Deployment:** `src/score.py` loads `modelo_final.joblib` without retraining and writes `scoring_2026Q3.csv` (8,248 rows). It uses HGB in general and Ridge for Premium. `pytest -q` runs 10 tests on the scoring contract.
- **Documented leak:** the 2024-10 to 2024-12 target looks into 2025 (test). The variant with a 3-month gap worsens WAPE by ~0.005, but the conclusion does not change.
- `AGENTS.md` sets the hard rules for any agent: `SEED=42`, `data/raw/` is never edited, lags only with a positive `shift`, and output-backed verification before saying "done".

Full details, results and how to run it are in the [lab README](Clase_04_laboratorio%201/README.md) (Spanish).

### Class 5 · Ensembles: Bagging, Random Forest and Boosting with AI

- **Starting point:** the single tree vs the "vote of 6" from class 3
- **Wisdom of crowds:** Condorcet's jury theorem and why correlation between models matters
- **Bagging from scratch:** bootstrap, ~36.8% of customers left out of each sample, and out-of-bag (OOB) error
- **Random Forest:** decorrelating trees with `max_features`, Extra Trees, and the MDI importance trap vs permutation importance
- **AdaBoost from scratch:** weights that chase misclassified customers
- **Gradient Boosting from scratch:** class 1's gradient descent applied with trees; the $y - p$ pseudo-residual in classification
- **XGBoost, LightGBM and CatBoost:** data preparation for each library, native categoricals, early stopping, and a comparison with every model in the course on the same tabular case
- **LightGBM tuning:** four strategies compared on the same 3 folds with ~30 trials each:

  | Method | CV AUC | Val AUC | Idea |
  |---|---:|---:|---|
  | Default | 0.9200 | 0.9188 | Out-of-the-box values |
  | Grid search | 0.9253 | 0.9216 | 27 fixed combinations of 3 hyperparameters |
  | Random search | 0.9249 | 0.9229 | 30 sampled combinations of 7 hyperparameters |
  | Optuna (TPE) | 0.9252 | 0.9221 | 30 trials that learn from previous ones |

  All three searches beat the defaults (~+0.005 AUC). Between them, the gap (~0.001) is noise. The notebook includes the hyperparameter tables and a convergence curve for each method.
- **Monotone constraints** (`monotone_constraints`) for models a risk committee can accept
- **AI lab, 5 challenges:** audit a buggy bagging implementation, AdaBoost with Copilot, derive $y - p$ with Claude, an agent duel Codex vs OpenCode (`boost_lab` with tests), and Claude as reviewer of a tuning plan
- Common mistakes, glossary and homework (Extra Trees from scratch, stacking and monotonicity)

Includes 4 interactive widgets (ipywidgets) and 3 animations.

### Structure

```
ML_with_IA/
├── Clase_1/
│   ├── notebooks/                 # Jupyter notebooks
│   └── ppt/                       # Slides
├── Clase_2/
│   ├── notebooks/
│   └── ppt/
├── Clase_3/
│   ├── notebooks/
│   └── ppt/
├── Clase_04_laboratorio 1/        # CRISP-DM regression lab
│   ├── AGENTS.md                  # Rules for AI agents
│   ├── data/raw/                  # 5 original CSV files (never edited)
│   ├── data/processed/            # Panel, model, scoring and metrics
│   ├── docs/                      # Business and evaluation
│   ├── notebooks/                 # 02_eda … 06_despliegue
│   ├── src/                       # preparar.py, entrenar.py, score.py
│   ├── tests/                     # test_score.py
│   └── img/
├── Clase_05/
│   ├── Notebook/
│   └── PPT/
├── requirements.txt
└── README.md
```

### Installation

Requirements: Python 3.10+ and Git.

```bash
git clone https://github.com/josefrodrim/ML_with_IA.git
cd ML_with_IA
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Usage

**VS Code (recommended):**

1. Open the `ML_with_IA` folder (File → Open Folder).
2. Install Microsoft's **Python** and **Jupyter** extensions.
3. Open a notebook and pick the `.venv` kernel under "Select Kernel".

The `.vscode/settings.json` file already points to the `.venv` interpreter.

**Jupyter Lab:**

```bash
source .venv/bin/activate
jupyter lab
```

**Class 4 lab:**

```bash
cd "Clase_04_laboratorio 1"
python src/entrenar.py   # train, evaluate and save modelo_final.joblib
python src/score.py      # score 2026-07 to 2026-09
pytest -q                # 10 tests on the scoring contract
```

### Libraries

- **Core:** `numpy`, `pandas`, `scikit-learn`, `scipy`, `statsmodels`, `joblib`
- **Ensembles and boosting:** `xgboost`, `lightgbm`, `catboost`
- **Hyperparameter tuning:** `optuna`
- **Visualization:** `matplotlib`, `plotly`, `ipywidgets`
- **Environment:** `jupyterlab`, `ipykernel`, `pytest`

Minimum versions are listed in [requirements.txt](requirements.txt).
