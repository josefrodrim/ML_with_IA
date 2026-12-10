#!/usr/bin/env python
"""
Fase 6 · Despliegue — Banco Andino del Sur
=========================================

Puntúa los meses sin target (2026-07 a 2026-09) con el modelo persistido
por la Fase 4. **Este script no entrena**: carga `modelo_final.joblib` y
solo transforma features + predice, igual que en producción.

Reglas que respeta este script (AGENTS.md)
------------------------------------------
- Un registro por `id_cliente × periodo`.
- No usa columnas prohibidas (`fecha_baja`, `motivo_baja`, `churn_3m`).
- No reentrena dentro del scoring.
- Predicciones en soles, deshaciendo `log1p` con `expm1` y sin negativos.
- Salida en `data/processed/scoring_2026Q3.csv`.

Modelo
------
HGB para Masivo y Preferente; Ridge para Premium. La Fase 5 mostró que
Ridge es mejor en Premium (especialmente en OOT) y HGB en el resto. El
artefacto guarda ambos pipelines entrenados con 2024.

Salida
------
`id_cliente`, `periodo`, `segmento`, `monto_predicho_3m`, `modelo_usado`.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import entrenar as ent

SALIDA = ent.PROCESSED / "scoring_2026Q3.csv"
PERIODOS = ("2026-07", "2026-08", "2026-09")
COLUMNAS_REQUERIDAS = ["id_cliente", "periodo", "monto_predicho_3m"]


def cargar_artefacto(ruta: Path = ent.MODELO_FINAL) -> dict:
    """Carga el modelo persistido y valida que sea usable para scoring."""
    artefacto = ent.cargar_modelo(ruta)
    if "modelos" not in artefacto or not {"Ridge", "HGB"} <= set(artefacto["modelos"]):
        raise ValueError("El artefacto no contiene los modelos Ridge y HGB")
    prohibidas = sorted(set(ent.PROHIBIDAS) & set(artefacto.get("features", [])))
    if prohibidas:
        raise ValueError(f"El artefacto usa columnas prohibidas: {prohibidas}")
    return artefacto


def cargar_scoring(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Filas de scoring (2026-07 a 2026-09), sin target por diseño."""
    panel = ent.cargar_panel() if panel is None else panel
    datos = panel[panel["ventana"] == "scoring"].copy()
    datos = datos[datos["periodo"].isin(PERIODOS)].copy()
    if datos.empty:
        raise ValueError("No hay filas de scoring para 2026-07 a 2026-09")
    return datos


def predecir_scoring(datos: pd.DataFrame, artefacto: dict) -> pd.DataFrame:
    """Predice en soles y arma la tabla final del scoring."""
    faltantes = sorted(set(artefacto["features"]) - set(datos.columns))
    if faltantes:
        raise ValueError(f"Faltan features para el scoring: {faltantes}")

    modelos = artefacto["modelos"]
    pred_hgb = ent.predecir_soles(modelos["HGB"], datos[ent.FEATURES])
    pred_ridge = ent.predecir_soles(modelos["Ridge"], datos[ent.FEATURES])

    es_premium = datos["segmento"].eq("Premium").to_numpy()
    pred = np.where(es_premium, pred_ridge, pred_hgb)
    modelo_usado = np.where(es_premium, "Ridge", "HGB")

    salida = datos[["id_cliente", "periodo", "segmento"]].copy()
    salida["monto_predicho_3m"] = np.round(pred, 2)
    salida["modelo_usado"] = modelo_usado
    salida = (salida.sort_values(["id_cliente", "periodo"])
              .reset_index(drop=True))
    return salida


def validar_scoring(df: pd.DataFrame) -> None:
    """Verifica el contrato del CSV: columnas, nulos, negativos y grano."""
    faltantes = [c for c in COLUMNAS_REQUERIDAS if c not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas obligatorias: {faltantes}")
    if df.empty:
        raise ValueError("El scoring está vacío")
    if df.isna().any().any():
        nulos = df.isna().sum()
        raise ValueError(f"El scoring tiene nulos:\n{nulos[nulos > 0]}")
    if not np.isfinite(df["monto_predicho_3m"]).all():
        raise ValueError("Hay predicciones no finitas")
    if (df["monto_predicho_3m"] < 0).any():
        raise ValueError("Hay predicciones negativas")
    if df.duplicated(["id_cliente", "periodo"]).any():
        raise ValueError("Hay más de un registro por id_cliente × periodo")
    periodos = set(df["periodo"].unique())
    if periodos != set(PERIODOS):
        raise ValueError(f"Periodos inesperados: {sorted(periodos)}")


def generar_scoring(panel: pd.DataFrame | None = None,
                    artefacto: dict | None = None,
                    guardar: bool = True) -> pd.DataFrame:
    """Pipeline de scoring completo; reutilizable por los tests."""
    artefacto = cargar_artefacto() if artefacto is None else artefacto
    datos = cargar_scoring(panel)
    salida = predecir_scoring(datos, artefacto)
    validar_scoring(salida)
    if guardar:
        SALIDA.parent.mkdir(parents=True, exist_ok=True)
        salida.to_csv(SALIDA, index=False)
    return salida


def main() -> None:
    print("=" * 78)
    print("FASE 6 · SCORING — Banco Andino del Sur")
    print("=" * 78)

    artefacto = cargar_artefacto()
    print(f"\nModelo cargado: {ent.MODELO_FINAL.relative_to(ent.ROOT)}")
    print(f"  Entrenado hasta: {artefacto.get('entrenado_hasta', 'n/d')}")
    print(f"  Alpha Ridge: {artefacto.get('alpha_ridge')}")
    print(f"  HGB: {artefacto.get('hgb_params')}")

    salida = generar_scoring(artefacto=artefacto, guardar=True)
    total = salida["monto_predicho_3m"].sum()
    conteo_modelo = salida["modelo_usado"].value_counts()

    print("\nRESUMEN DEL SCORING")
    print(f"  Filas: {len(salida):,} · clientes: {salida.id_cliente.nunique():,}"
          f" · periodos: {salida.periodo.nunique()}")
    print(f"  Predicción total: S/ {total:,.0f}")
    print(f"  Rango: S/ {salida.monto_predicho_3m.min():,.2f} – "
          f"S/ {salida.monto_predicho_3m.max():,.2f}")
    print(f"  Modelo usado: {conteo_modelo.to_dict()}")
    print(f"  Guardado: {SALIDA.relative_to(ent.ROOT)}")

    print("\nCHECKPOINT FASE 6")
    print("  Sin nulos · sin negativos · un registro por cliente × periodo")
    print("  El script cargó el modelo; no reentrenó.")
    print("=" * 78)


if __name__ == "__main__":
    main()
