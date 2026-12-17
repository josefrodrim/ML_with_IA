#!/usr/bin/env python
"""
Fase 4 · Modelado — Banco Andino del Sur
========================================

Objetivo
--------
Entrenar y comparar tres predictores para `monto_trx_prox_3m` (S/):

1. **Baseline ingenuo**: `3 × promedio de monto_trx de los últimos 3 meses`
   (columna `baseline_monto_3m`, construida en la Fase 3 solo con pasado).
2. **Ridge**: regresión lineal regularizada sobre variables estandarizadas
   y categóricas one-hot.
3. **HistGradientBoostingRegressor**: árboles de gradiente de scikit-learn.

Reglas que respeta este script (AGENTS.md)
------------------------------------------
- Split temporal: train 2024 · test 2025 · OOT 2026-01 a 2026-06.
- Hiperparámetros elegidos **solo** con validación interna de 2024:
    dev-train 2024-01 a 2024-06 · dev-valid 2024-07 a 2024-09.
  El corte en 2024-09 evita que el target de validación use datos de 2025
  (el target mira 3 meses hacia adelante).
- Target en `log1p`; predicciones deshechas con `expm1`.
- Métricas en soles: MAE, WAPE y R²; por ventana y por mes, vs baseline.
- Sin columnas prohibidas (`fecha_baja`, `motivo_baja`, `churn_3m`).
- `SEED = 42` en todos los modelos.

Salidas
-------
- data/processed/fase4_busqueda_ridge.csv
- data/processed/fase4_busqueda_hgb.csv
- data/processed/fase4_metricas.csv
- data/processed/fase4_metricas_por_mes.csv
- data/processed/fase4_sensibilidad_gap.csv
- data/processed/modelo_final.joblib

Notas de diseño
---------------
- Se excluye `anio`: en train es constante (todo 2024), no aporta y en
  test/OOT obligaría a extrapolar una tendencia que el modelo no puede
  aprender con 12 meses.
- `mes` entra como número y como par cíclico (`mes_sin`, `mes_cos`) para
  capturar estacionalidad sin imponer una tendencia lineal entre meses.
- Para Ridge, las variables monetarias muy sesgadas se transforman con
  `log1p` **antes** de estandarizar. Sin esta transformación, los outliers
  (ej. monto_trx de S/ 164 000) y la colinealidad entre lags hacen que la
  regresión extrapole montos de millones de soles. La comparación está en
  el notebook `04_modelos.ipynb`.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
PANEL = PROCESSED / "panel.parquet"
MODELO_FINAL = PROCESSED / "modelo_final.joblib"

TARGET = "monto_trx_prox_3m"
BASELINE = "baseline_monto_3m"

VENTANAS_EVALUACION = ["train", "test", "oot"]
VENTANAS_REPORTE = ["test", "oot"]

# Columnas que NUNCA deben entrar al modelo.
PROHIBIDAS = ["fecha_baja", "motivo_baja", "churn_3m"]

# Variables numéricas disponibles en t. Los lags y el baseline son pasado.
NUMERICAS = [
    "ingreso_declarado", "ingreso_nulo", "edad", "edad_invalida",
    "antiguedad_meses",
    "num_trx", "monto_trx", "pct_trx_digital", "logins_app",
    "dias_desde_ultima_trx", "sin_actividad",
    "monto_trx_lag1", "monto_trx_lag2", "monto_trx_lag3",
    "monto_trx_ma3", "baseline_monto_3m",
    "num_trx_lag1", "num_trx_lag2", "num_trx_lag3", "num_trx_ma3",
    "num_productos", "tiene_tarjeta_credito", "tiene_prestamo",
    "tiene_cuenta_sueldo", "saldo_pasivo_prom", "linea_tc",
    "utilizacion_tc", "sin_tarjeta",
    "num_reclamos", "num_llamadas_callcenter", "nps_encuesta",
    "nps_respondio", "contacto_retencion", "sin_interaccion",
    "mes", "mes_sin", "mes_cos",
]

CATEGORICAS = [
    "sexo", "region", "segmento", "canal_adquisicion", "nivel_educativo",
]

# Monetarias / conteos con cola larga: `log1p` antes de escalar en Ridge.
SESGADAS = [
    "ingreso_declarado", "num_trx",
    "monto_trx", "monto_trx_lag1", "monto_trx_lag2", "monto_trx_lag3",
    "monto_trx_ma3", "baseline_monto_3m",
    "num_trx_lag1", "num_trx_lag2", "num_trx_lag3", "num_trx_ma3",
    "saldo_pasivo_prom", "linea_tc",
    "num_reclamos", "num_llamadas_callcenter",
]

CONTINUAS = [c for c in NUMERICAS if c not in SESGADAS]
FEATURES = NUMERICAS + CATEGORICAS

ALPHAS_RIDGE = [0.1, 1.0, 10.0, 100.0, 1_000.0, 3_000.0, 10_000.0]

GRID_HGB = [
    {
        "loss": loss,
        "learning_rate": lr,
        "max_leaf_nodes": leaf,
        "min_samples_leaf": msl,
        "l2_regularization": l2,
    }
    for loss in ("squared_error", "absolute_error")
    for lr in (0.05, 0.10)
    for leaf in (15, 31)
    for msl in (20, 50)
    for l2 in (0.0, 1.0)
]


# ---------------------------------------------------------------------------
# PASO 1 · Carga y auditoría del panel
# ---------------------------------------------------------------------------
def cargar_panel() -> pd.DataFrame:
    """Carga `panel.parquet` y deja listas las variables de modelado.

    - Limpia `region`: el panel trae 28 variantes de 7 regiones reales
      (`"lima "`, `" Lima"`, `"LIMA"`, ...). Es una limpieza determinista,
      no usa información futura.
    - Agrega la codificación cíclica del mes.
    - Convierte las numéricas a float (algunas vienen como Int64 nullable).
    """
    panel = pd.read_parquet(PANEL)

    presentes = sorted(set(PROHIBIDAS) & set(panel.columns))
    if presentes:
        raise ValueError(f"Columnas prohibidas en el panel: {presentes}")

    panel["region"] = panel["region"].str.strip().str.title()
    panel["mes_sin"] = np.sin(2 * np.pi * panel["mes"] / 12)
    panel["mes_cos"] = np.cos(2 * np.pi * panel["mes"] / 12)
    panel[NUMERICAS] = panel[NUMERICAS].astype(float)
    return panel


def resumen_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Tabla por ventana: filas, target disponible y baseline disponible."""
    resumen = (panel.groupby("ventana", observed=True)
                    .agg(filas=("id_cliente", "size"),
                         con_target=(TARGET, "count"),
                         con_baseline=(BASELINE, "count"),
                         periodo_min=("periodo", "min"),
                         periodo_max=("periodo", "max")))
    return resumen


# ---------------------------------------------------------------------------
# PASO 2 · Splits temporales
# ---------------------------------------------------------------------------
def conjunto_entrenamiento(panel: pd.DataFrame,
                           hasta: str = "2024-12") -> pd.DataFrame:
    """Filas de train con target, hasta el periodo `hasta` (inclusive)."""
    return panel[(panel["ventana"] == "train")
                 & panel[TARGET].notna()
                 & (panel["periodo"] <= hasta)].copy()


def split_validacion_interna(panel: pd.DataFrame) -> tuple[pd.DataFrame,
                                                           pd.DataFrame]:
    """Split cronológico dentro de 2024 para elegir hiperparámetros.

    dev-train: 2024-01 a 2024-06  (targets terminan en 2024-09)
    dev-valid: 2024-07 a 2024-09  (targets terminan en 2024-12)

    No se usa 2024-10..12 como validación porque su target ya mira 2025:
    elegir hiperparámetros con esas filas sería espiar el test.
    """
    dev_train = conjunto_entrenamiento(panel, hasta="2024-06")
    dev_valid = conjunto_entrenamiento(panel, hasta="2024-09")
    dev_valid = dev_valid[dev_valid["periodo"] >= "2024-07"]
    dev_valid = dev_valid[dev_valid[BASELINE].notna()].copy()
    return dev_train, dev_valid


def conjunto_evaluacion(panel: pd.DataFrame,
                        ventana: str) -> pd.DataFrame:
    """Filas evaluables: target y baseline presentes.

    Se exige baseline no nulo para que los tres modelos se midan sobre
    exactamente las mismas filas. El baseline no puede predecir clientes
    sin historia; excluirlos de todos mantiene la comparación justa.
    """
    return panel[(panel["ventana"] == ventana)
                 & panel[TARGET].notna()
                 & panel[BASELINE].notna()].copy()


# ---------------------------------------------------------------------------
# PASO 3 · Pipelines
# ---------------------------------------------------------------------------
def _preprocesador_ridge(usar_log1p: bool) -> ColumnTransformer:
    """Preprocesamiento de Ridge: imputar, transformar, escalar, one-hot."""
    if usar_log1p:
        paso_sesgadas = Pipeline([
            ("log1p", FunctionTransformer(np.log1p,
                                          feature_names_out="one-to-one")),
            ("imputar", SimpleImputer(strategy="median")),
            ("escalar", StandardScaler()),
        ])
    else:
        paso_sesgadas = Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("escalar", StandardScaler()),
        ])

    return ColumnTransformer([
        ("sesgadas", paso_sesgadas, SESGADAS),
        ("continuas", Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("escalar", StandardScaler()),
        ]), CONTINUAS),
        ("categoricas", Pipeline([
            ("imputar", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAS),
    ])


def construir_pipeline_ridge(alpha: float,
                             usar_log1p: bool = True) -> Pipeline:
    """Ridge sobre target log1p con variables estandarizadas."""
    return Pipeline([
        ("pre", _preprocesador_ridge(usar_log1p)),
        ("modelo", Ridge(alpha=alpha, random_state=SEED)),
    ])


def construir_pipeline_hgb(**params) -> Pipeline:
    """HistGradientBoostingRegressor con one-hot de categóricas.

    HGB maneja NaN de forma nativa en las numéricas (los manda a una rama
    propia), así que no se imputan: la ausencia de dato puede ser señal
    (ej. cliente sin interacciones o sin tarjeta).
    """
    base = {
        "loss": "absolute_error",
        "learning_rate": 0.05,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 0.0,
        "max_iter": 400,
        "early_stopping": False,
        "random_state": SEED,
    }
    base.update(params)

    pre = ColumnTransformer([
        ("numericas", "passthrough", NUMERICAS),
        ("categoricas",
         OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         CATEGORICAS),
    ])
    return Pipeline([("pre", pre),
                     ("modelo", HistGradientBoostingRegressor(**base))])


# ---------------------------------------------------------------------------
# PASO 4 · Métricas
# ---------------------------------------------------------------------------
def metricas(y_true, y_pred) -> dict:
    """MAE, WAPE y R² en soles.

    WAPE = Σ|error| / Σ|real|. R² = 1 - Σ(error²) / Σ((real - media)²).
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)

    if len(y) == 0:
        raise ValueError("No hay filas para evaluar")
    if not np.isfinite(p).all():
        raise ValueError("Predicciones no finitas")

    error_abs = np.abs(y - p)
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)

    return {
        "n": int(len(y)),
        "MAE": float(error_abs.mean()),
        "WAPE": float(error_abs.sum() / np.abs(y).sum()),
        "R2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
    }


def predecir_soles(modelo: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Deshace `log1p` con `expm1` y recorta predicciones negativas a 0."""
    log_pred = np.asarray(modelo.predict(X), dtype=float)
    return np.clip(np.expm1(log_pred), 0.0, None)


# ---------------------------------------------------------------------------
# PASO 5 · Búsqueda de hiperparámetros (solo con 2024)
# ---------------------------------------------------------------------------
def buscar_alpha_ridge(dev_train: pd.DataFrame,
                       dev_valid: pd.DataFrame,
                       alphas: list[float] | None = None) -> tuple[pd.DataFrame, float]:
    """Prueba una grilla de alpha y elige el de menor WAPE de validación."""
    alphas = alphas or ALPHAS_RIDGE
    filas = []
    for alpha in alphas:
        modelo = construir_pipeline_ridge(alpha)
        modelo.fit(dev_train[FEATURES], np.log1p(dev_train[TARGET]))
        pred = predecir_soles(modelo, dev_valid[FEATURES])
        met = metricas(dev_valid[TARGET], pred)
        filas.append({"alpha": alpha, **met})

    tabla = pd.DataFrame(filas).sort_values("alpha").reset_index(drop=True)
    mejor_alpha = float(tabla.loc[tabla["WAPE"].idxmin(), "alpha"])
    tabla["elegido"] = tabla["alpha"] == mejor_alpha
    return tabla, mejor_alpha


def buscar_hiperparametros_hgb(
    dev_train: pd.DataFrame,
    dev_valid: pd.DataFrame,
    grilla: list[dict] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Prueba la grilla de HGB y elige la combinación de menor WAPE."""
    grilla = grilla or GRID_HGB
    filas = []
    for params in grilla:
        modelo = construir_pipeline_hgb(**params)
        modelo.fit(dev_train[FEATURES], np.log1p(dev_train[TARGET]))
        pred = predecir_soles(modelo, dev_valid[FEATURES])
        met = metricas(dev_valid[TARGET], pred)
        filas.append({**params, **met})

    tabla = (pd.DataFrame(filas)
             .sort_values(["WAPE", "MAE"])
             .reset_index(drop=True))
    mejores = tabla.iloc[0]
    mejor_params = {
        "loss": mejores["loss"],
        "learning_rate": float(mejores["learning_rate"]),
        "max_leaf_nodes": int(mejores["max_leaf_nodes"]),
        "min_samples_leaf": int(mejores["min_samples_leaf"]),
        "l2_regularization": float(mejores["l2_regularization"]),
    }
    tabla["elegido"] = False
    tabla.loc[0, "elegido"] = True
    return tabla, mejor_params


# ---------------------------------------------------------------------------
# PASO 6 · Entrenamiento final y evaluación
# ---------------------------------------------------------------------------
def entrenar_modelos(train_df: pd.DataFrame,
                     alpha: float,
                     hgb_params: dict) -> dict[str, Pipeline]:
    """Entrena Ridge y HGB sobre el train indicado (target log1p)."""
    y_log = np.log1p(train_df[TARGET])

    ridge = construir_pipeline_ridge(alpha)
    ridge.fit(train_df[FEATURES], y_log)

    hgb = construir_pipeline_hgb(**hgb_params)
    hgb.fit(train_df[FEATURES], y_log)

    return {"Ridge": ridge, "HGB": hgb}


def tabla_resultados(panel: pd.DataFrame,
                     modelos: dict[str, Pipeline],
                     etiqueta_entrenamiento: str = "2024 completo",
                     ventanas: list[str] | None = None) -> pd.DataFrame:
    """Tabla modelo × ventana × MAE × WAPE × R² contra baseline."""
    ventanas = ventanas or VENTANAS_EVALUACION
    filas = []

    for ventana in ventanas:
        d = conjunto_evaluacion(panel, ventana)
        tipo = "in-sample" if ventana == "train" else "out-of-sample"

        filas.append({
            "entrenamiento": etiqueta_entrenamiento,
            "modelo": "Baseline",
            "ventana": ventana,
            "tipo": tipo,
            **metricas(d[TARGET], d[BASELINE]),
        })

        for nombre, modelo in modelos.items():
            pred = predecir_soles(modelo, d[FEATURES])
            filas.append({
                "entrenamiento": etiqueta_entrenamiento,
                "modelo": nombre,
                "ventana": ventana,
                "tipo": tipo,
                **metricas(d[TARGET], pred),
            })

    tabla = pd.DataFrame(filas)

    base = (tabla[tabla["modelo"] == "Baseline"]
            .set_index("ventana")["WAPE"])
    tabla["WAPE_vs_baseline"] = tabla.apply(
        lambda r: r["WAPE"] - base.get(r["ventana"], np.nan), axis=1)
    return tabla


def tabla_mensual(panel: pd.DataFrame,
                  modelos: dict[str, Pipeline],
                  ventanas: list[str] | None = None) -> pd.DataFrame:
    """MAE/WAPE/R² por periodo para baseline y modelos (regla 8)."""
    ventanas = ventanas or VENTANAS_REPORTE
    filas = []

    for ventana in ventanas:
        d = conjunto_evaluacion(panel, ventana)
        for periodo, grupo in d.groupby("periodo", observed=True):
            filas.append({
                "ventana": ventana,
                "periodo": periodo,
                "modelo": "Baseline",
                **metricas(grupo[TARGET], grupo[BASELINE]),
            })
            for nombre, modelo in modelos.items():
                pred = predecir_soles(modelo, grupo[FEATURES])
                filas.append({
                    "ventana": ventana,
                    "periodo": periodo,
                    "modelo": nombre,
                    **metricas(grupo[TARGET], pred),
                })

    return pd.DataFrame(filas)


def tabla_sensibilidad_gap(panel: pd.DataFrame,
                           alpha: float,
                           hgb_params: dict) -> pd.DataFrame:
    """Reentrena sin 2024-10..12 y evalúa test/OOT (chequeo de honestidad).

    El target de 2024-10..12 usa datos de 2025. La variante estricta corta
    el train en 2024-09 para que ningún target de entrenamiento provenga
    de meses del test. Comparar ambos resultados mide cuánto influye el gap.
    """
    train_estricto = conjunto_entrenamiento(panel, hasta="2024-09")
    modelos = entrenar_modelos(train_estricto, alpha, hgb_params)
    return tabla_resultados(
        panel,
        modelos,
        etiqueta_entrenamiento="2024-01 a 2024-09",
        ventanas=VENTANAS_REPORTE,
    )


# ---------------------------------------------------------------------------
# PASO 7 · Guardado
# ---------------------------------------------------------------------------
def guardar_tabla(df: pd.DataFrame, nombre: str) -> Path:
    """Guarda un CSV en data/processed y devuelve la ruta."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    ruta = PROCESSED / nombre
    df.to_csv(ruta, index=False)
    return ruta


def guardar_modelo(modelos: dict[str, Pipeline],
                   alpha: float,
                   hgb_params: dict,
                   ruta: Path = MODELO_FINAL,
                   etiqueta: str = "2024 completo") -> Path:
    """Persiste los pipelines finales y su metadata para la Fase 6.

    El artefacto es un solo archivo joblib con ambos modelos, la lista de
    features y los hiperparámetros. `score.py` lo carga sin reentrenar.
    """
    PROCESSED.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "modelos": modelos,
        "alpha_ridge": alpha,
        "hgb_params": hgb_params,
        "features": FEATURES,
        "categoricas": CATEGORICAS,
        "target": TARGET,
        "entrenado_hasta": etiqueta,
        "seed": SEED,
    }, ruta)
    return ruta


def cargar_modelo(ruta: Path = MODELO_FINAL) -> dict:
    """Carga el artefacto persistido por el entrenamiento final."""
    if not ruta.exists():
        raise FileNotFoundError(
            f"No existe {ruta}. Ejecuta `python src/entrenar.py` primero."
        )
    return joblib.load(ruta)


# ---------------------------------------------------------------------------
# Orquestación
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 78)
    print("FASE 4 · MODELADO — Banco Andino del Sur")
    print("=" * 78)

    panel = cargar_panel()
    print("\nPASO 1 · Panel y ventanas")
    print(resumen_panel(panel).to_string())

    dev_train, dev_valid = split_validacion_interna(panel)
    print(f"\nPASO 2 · Validación interna (solo 2024)")
    print(f"  dev-train 2024-01 a 2024-06: {len(dev_train):,} filas")
    print(f"  dev-valid 2024-07 a 2024-09: {len(dev_valid):,} filas")

    print("\nPASO 3 · Ridge: búsqueda de alpha")
    tabla_alpha, mejor_alpha = buscar_alpha_ridge(dev_train, dev_valid)
    print(tabla_alpha.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    print(f"  Mejor alpha: {mejor_alpha:g}")

    print("\nPASO 4 · HGB: búsqueda de hiperparámetros")
    tabla_hgb, mejor_hgb = buscar_hiperparametros_hgb(dev_train, dev_valid)
    print(tabla_hgb.head(10).to_string(index=False,
                                       float_format=lambda x: f"{x:,.4f}"))
    print(f"  Mejores hiperparámetros: {mejor_hgb}")

    print("\nPASO 5 · Entrenamiento final con todo 2024")
    train_full = conjunto_entrenamiento(panel)
    modelos = entrenar_modelos(train_full, mejor_alpha, mejor_hgb)
    resultados = tabla_resultados(panel, modelos)
    print(resultados.to_string(index=False,
                               float_format=lambda x: f"{x:,.4f}"))

    print("\nPASO 6 · Sensibilidad al gap del target (train hasta 2024-09)")
    sensibilidad = tabla_sensibilidad_gap(panel, mejor_alpha, mejor_hgb)
    print(sensibilidad.to_string(index=False,
                                 float_format=lambda x: f"{x:,.4f}"))

    print("\nPASO 7 · Métricas por mes (test y OOT)")
    mensual = tabla_mensual(panel, modelos)
    wape_mensual = mensual.pivot_table(index=["ventana", "periodo"],
                                       columns="modelo", values="WAPE")
    print(wape_mensual.round(4).to_string())

    print("\nPASO 8 · Guardado de resultados y modelo")
    rutas = [
        guardar_tabla(tabla_alpha, "fase4_busqueda_ridge.csv"),
        guardar_tabla(tabla_hgb, "fase4_busqueda_hgb.csv"),
        guardar_tabla(resultados, "fase4_metricas.csv"),
        guardar_tabla(mensual, "fase4_metricas_por_mes.csv"),
        guardar_tabla(sensibilidad, "fase4_sensibilidad_gap.csv"),
        guardar_modelo(modelos, mejor_alpha, mejor_hgb),
    ]
    for ruta in rutas:
        print(f"  {ruta.relative_to(ROOT)}")

    base_test = resultados.query("modelo == 'Baseline' and ventana == 'test'")["WAPE"].iloc[0]
    mejor_test = resultados.query("ventana == 'test'").sort_values("WAPE").iloc[0]
    base_oot = resultados.query("modelo == 'Baseline' and ventana == 'oot'")["WAPE"].iloc[0]
    mejor_oot = resultados.query("ventana == 'oot'").sort_values("WAPE").iloc[0]

    print("\n" + "=" * 78)
    print("RESUMEN")
    print("=" * 78)
    print(f"  Test 2025: {mejor_test['modelo']} WAPE={mejor_test['WAPE']:.4f} "
          f"vs baseline {base_test:.4f}")
    print(f"  OOT 2026:  {mejor_oot['modelo']} WAPE={mejor_oot['WAPE']:.4f} "
          f"vs baseline {base_oot:.4f}")
    print("  Checkpoint Fase 4: modelos evaluados por ventana y por mes, "
          "todos contra baseline.")
    print("=" * 78)


if __name__ == "__main__":
    main()
