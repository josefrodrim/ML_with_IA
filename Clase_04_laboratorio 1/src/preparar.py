#!/usr/bin/env python
"""
Fase 3 · Preparación de datos — Banco Andino del Sur
====================================================

Objetivo
--------
Construir `data/processed/panel.parquet`: una tabla con **una fila por
id_cliente × periodo (AAAA-MM)** y variables que solo usan información
disponible hasta el periodo t.

Reglas que respeta este script (AGENTS.md)
------------------------------------------
1. Grano: una fila por id_cliente × periodo.
2. `data/raw/` nunca se modifica: solo se lee.
3. Normalizar periodo ANTES de unir: conviven AAAA-MM-DD, AAAAMM y AAAA-MM.
4. Deduplicar transacciones ANTES de calcular lags.
5. Lags con `shift` positivo por cliente; nunca promedios de toda la historia.
6. Excluir columnas prohibidas: fecha_baja, motivo_baja, churn_3m.
7. Edad y antigüedad calculadas al cierre de cada periodo t (no a hoy).
8. El target se conserva tal cual (se transforma a log1p en modelado).

Salida
------
- data/processed/panel.parquet

Verificación al ejecutar
------------------------
- Filas y llaves del panel.
- 0 duplicados por (id_cliente, periodo).
- 0 columnas prohibidas.
- El lag 1 de un mes coincide con el monto del mes anterior (cuando existe).
- Un cliente de ejemplo impreso con sus lags.
- Conteo de filas por ventana temporal y de target disponible.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SALIDA = PROCESSED / "panel.parquet"

CLAVE = ["id_cliente", "periodo"]

# Columnas que NUNCA deben entrar al panel: son información del futuro.
PROHIBIDAS = {"fecha_baja", "motivo_baja", "churn_3m"}

# Ventanas temporales definidas en el laboratorio.
VENTANAS = [
    ("train", "2024-01", "2024-12"),
    ("test", "2025-01", "2025-12"),
    ("oot", "2026-01", "2026-06"),
    ("scoring", "2026-07", "2026-09"),
]

# Orden final de columnas del panel (legibilidad y contrato de la Fase 4).
ORDEN_COLUMNAS = [
    "id_cliente", "periodo", "anio", "mes", "ventana",
    "sexo", "region", "segmento", "canal_adquisicion",
    "nivel_educativo", "ingreso_declarado", "ingreso_nulo",
    "edad", "edad_invalida", "antiguedad_meses",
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
    "monto_trx_prox_3m",
]


# ---------------------------------------------------------------------------
# PASO 1 · Carga y normalización
# ---------------------------------------------------------------------------
def normalizar_periodo(serie: pd.Series) -> pd.Series:
    """Lleva los 3 formatos de periodo a un único `AAAA-MM`.

    Ejemplos:
        2024-01-31 -> 2024-01
        202401     -> 2024-01
        2024-01    -> 2024-01
    """
    s = serie.astype(str).str.strip()
    # AAAAMM -> AAAA-MM (solo cuando son exactamente 6 dígitos)
    s = s.str.replace(r"^(\d{4})(\d{2})$", r"\1-\2", regex=True)
    # AAAA-MM-DD -> AAAA-MM
    s = s.str.slice(0, 7)

    validos = s.str.fullmatch(r"\d{4}-\d{2}")
    if not validos.all():
        malos = s[~validos].unique()[:10]
        raise ValueError(f"Periodos no reconocidos: {malos}")
    return s


def cargar_tablas() -> dict[str, pd.DataFrame]:
    """Lee los 5 CSV, normaliza el periodo y deduplica transacciones.

    Orden crítico: normalizar -> deduplicar -> (más adelante) ordenar -> shift.
    Si se deduplica después de los lags, un duplicado hace que el lag 1
    copie el valor del mismo mes.
    """
    print("=" * 78)
    print("PASO 1 · Carga, normalización de periodo y deduplicación")
    print("=" * 78)

    tablas: dict[str, pd.DataFrame] = {}

    clientes = pd.read_csv(RAW / "clientes.csv", dtype={"id_cliente": str})
    print(f"  {'clientes':<16} filas={len(clientes):>7,}  "
          f"clientes={clientes.id_cliente.nunique():>5,}  (sin periodo: ficha estática)")
    tablas["clientes"] = clientes

    archivos = {
        "transacciones": "transacciones_mensual.csv",
        "productos": "productos_mensual.csv",
        "interacciones": "interacciones_mensual.csv",
        "target": "target_churn.csv",
    }

    for nombre, archivo in archivos.items():
        df = pd.read_csv(RAW / archivo, dtype={"id_cliente": str, "periodo": str})
        formato_antes = df["periodo"].head(1).iloc[0]
        df["periodo"] = normalizar_periodo(df["periodo"])
        tablas[nombre] = df
        print(f"  {nombre:<16} filas={len(df):>7,}  "
              f"formato {formato_antes!r:>12} -> AAAA-MM  "
              f"rango {df.periodo.min()} a {df.periodo.max()}")

    # Deduplicar transacciones ANTES de cualquier lag.
    trx = tablas["transacciones"]
    antes = len(trx)
    trx = (trx.drop_duplicates(subset=CLAVE, keep="first")
              .reset_index(drop=True))
    eliminados = antes - len(trx)
    tablas["transacciones"] = trx
    print(f"\n  Transacciones: {antes:,} filas -> {len(trx):,} únicas "
          f"({eliminados:,} duplicados eliminados por {CLAVE})")

    # El resto de tablas también debe tener una sola fila por llave.
    for nombre in ["productos", "interacciones", "target"]:
        dup = tablas[nombre].duplicated(subset=CLAVE).sum()
        if dup:
            raise ValueError(f"{nombre} trae {dup} duplicados por {CLAVE}")
        print(f"  {nombre:<16} duplicados por llave: 0")

    return tablas


# ---------------------------------------------------------------------------
# PASO 2 · Panel base y unión de tablas
# ---------------------------------------------------------------------------
def construir_panel(tablas: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Une las tablas al grano id_cliente × periodo usando LEFT JOIN.

    La base son las llaves únicas de las 4 tablas mensuales. En estos datos
    transacciones y productos comparten exactamente las mismas llaves
    (98 819), y target/interacciones son subconjuntos. Aun así, el código
    calcula la unión para no depender de esa coincidencia.
    """
    print("\n" + "=" * 78)
    print("PASO 2 · Construcción del panel al grano id_cliente × periodo")
    print("=" * 78)

    # 2.1 Base: unión de todas las llaves mensuales
    llaves = pd.concat(
        [t[CLAVE] for t in tablas.values() if "periodo" in t.columns],
        ignore_index=True,
    ).drop_duplicates()
    panel = llaves.sort_values(CLAVE).reset_index(drop=True)
    print(f"  Llaves únicas (panel base): {len(panel):,} filas · "
          f"{panel.id_cliente.nunique():,} clientes · "
          f"{panel.periodo.nunique()} periodos")

    # 2.2 Transacciones del mes t (información disponible al cerrar t)
    cols_trx = CLAVE + ["num_trx", "monto_trx", "pct_trx_digital",
                        "logins_app", "dias_desde_ultima_trx"]
    panel = panel.merge(tablas["transacciones"][cols_trx],
                        on=CLAVE, how="left", validate="one_to_one")
    print(f"  + transacciones  -> {len(panel):,} filas")

    # 2.3 Clientes: SOLO columnas estáticas permitidas.
    #     fecha_baja y motivo_baja se excluyen aquí (fuga del futuro).
    cols_cli = ["id_cliente", "sexo", "region", "segmento",
                "canal_adquisicion", "nivel_educativo", "ingreso_declarado"]
    panel = panel.merge(tablas["clientes"][cols_cli],
                        on="id_cliente", how="left", validate="many_to_one")
    print(f"  + clientes       -> {len(panel):,} filas")

    # 2.4 Productos del mes t
    cols_prod = CLAVE + ["num_productos", "tiene_tarjeta_credito",
                         "tiene_prestamo", "tiene_cuenta_sueldo",
                         "saldo_pasivo_prom", "linea_tc", "utilizacion_tc"]
    panel = panel.merge(tablas["productos"][cols_prod],
                        on=CLAVE, how="left", validate="one_to_one")
    print(f"  + productos      -> {len(panel):,} filas")

    # 2.5 Interacciones del mes t. El indicador permite marcar clientes
    #     sin fila en esta tabla (la cobertura es incompleta: 4 773 clientes).
    cols_intr = CLAVE + ["num_reclamos", "num_llamadas_callcenter",
                         "nps_encuesta", "contacto_retencion"]
    panel = panel.merge(tablas["interacciones"][cols_intr],
                        on=CLAVE, how="left", validate="one_to_one",
                        indicator="_merge_intr")
    panel["sin_interaccion"] = (panel["_merge_intr"] == "left_only").astype("int8")
    panel = panel.drop(columns="_merge_intr")
    print(f"  + interacciones  -> {len(panel):,} filas "
          f"(sin interacción: {panel.sin_interaccion.sum():,})")

    # 2.6 Target: SOLO la variable objetivo. `churn_3m` queda fuera por
    #     ser información del futuro (y porque su nulo define el target).
    cols_tg = CLAVE + ["monto_trx_prox_3m"]
    panel = panel.merge(tablas["target"][cols_tg],
                        on=CLAVE, how="left", validate="one_to_one")
    print(f"  + target         -> {len(panel):,} filas "
          f"(con target: {panel.monto_trx_prox_3m.notna().sum():,})")

    return panel


# ---------------------------------------------------------------------------
# PASO 3 · Variables derivadas (edad, antigüedad, calendario, flags)
# ---------------------------------------------------------------------------
def agregar_derivadas(panel: pd.DataFrame, clientes: pd.DataFrame) -> pd.DataFrame:
    """Calcula variables estáticas y de calendario, siempre mirando a t.

    Edad y antigüedad se calculan al **cierre del periodo** (último día del
    mes de `periodo`), no a la fecha de ejecución: si se usara "hoy", un
    cliente tendría distinta edad al evaluar 2025 y 2026.
    """
    print("\n" + "=" * 78)
    print("PASO 3 · Variables derivadas (calendario, edad, antigüedad, flags)")
    print("=" * 78)

    # Calendario: año y mes del periodo. Ambos se conocen en t y capturan
    # estacionalidad (jul-ago) sin usar información futura.
    panel["anio"] = panel["periodo"].str[:4].astype("int16")
    panel["mes"] = panel["periodo"].str[5:7].astype("int8")

    # Fechas estáticas del cliente (solo para derivar; no se conservan).
    nacimiento = pd.to_datetime(
        clientes.set_index("id_cliente")["fecha_nacimiento"], errors="coerce")
    alta = pd.to_datetime(
        clientes.set_index("id_cliente")["fecha_alta"], errors="coerce")

    # Cierre del mes del periodo: 2024-01 -> 2024-01-31
    fin_mes = pd.to_datetime(panel["periodo"] + "-01") + pd.offsets.MonthEnd(0)

    # Edad en años (con decimales) al cierre del periodo.
    panel["edad"] = ((fin_mes - panel["id_cliente"].map(nacimiento)).dt.days
                     / 365.25).round(1)

    # Control de calidad: hay fechas de nacimiento imposibles (4 clientes
    # nacidos en 2031 y 8 con 1900-01-01 como valor centinela). Se marcan
    # y se anulan para que valores absurdos no entren al modelo; el flag
    # conserva la información de que el dato original era inválido.
    edad_invalida = (panel["edad"].isna()
                     | (panel["edad"] < 18)
                     | (panel["edad"] > 100))
    panel["edad_invalida"] = edad_invalida.astype("int8")
    filas_invalidas = int(edad_invalida.sum())
    clientes_invalidos = panel.loc[edad_invalida, "id_cliente"].nunique()
    panel.loc[edad_invalida, "edad"] = np.nan

    # Antigüedad en meses cumplidos al cierre del periodo.
    alta_cliente = panel["id_cliente"].map(alta)
    panel["antiguedad_meses"] = (
        (fin_mes.dt.year - alta_cliente.dt.year) * 12
        + (fin_mes.dt.month - alta_cliente.dt.month)
    ).astype("Int64")

    print(f"  edad válida: min={panel.edad.min():.1f} · "
          f"max={panel.edad.max():.1f} "
          f"(inválidas: {filas_invalidas:,} filas de "
          f"{clientes_invalidos} clientes)")
    print(f"  antiguedad_meses: min={panel.antiguedad_meses.min()} · "
          f"max={panel.antiguedad_meses.max()}")

    # Flags de nulos con significado (no son errores):
    panel["sin_actividad"] = (panel["num_trx"] == 0).astype("int8")
    panel["ingreso_nulo"] = panel["ingreso_declarado"].isna().astype("int8")
    panel["sin_tarjeta"] = (1 - panel["tiene_tarjeta_credito"]).astype("int8")
    panel["nps_respondio"] = panel["nps_encuesta"].notna().astype("int8")

    print(f"  flags: sin_actividad={panel.sin_actividad.sum():,} · "
          f"ingreso_nulo={panel.ingreso_nulo.sum():,} · "
          f"sin_tarjeta={panel.sin_tarjeta.sum():,} · "
          f"nps_respondio={panel.nps_respondio.sum():,}")

    return panel


# ---------------------------------------------------------------------------
# PASO 4 · Lags y promedio móvil (solo pasado)
# ---------------------------------------------------------------------------
def agregar_lags(panel: pd.DataFrame) -> pd.DataFrame:
    """Crea lags 1-3 y media móvil de 3 meses de monto_trx y num_trx.

    Regla de oro: `shift(k)` positivo dentro de cada cliente. Nunca
    `shift(-k)` y nunca agregados de toda la historia del cliente.

    El panel ya está ordenado por id_cliente y periodo y no tiene huecos
    interiores, así que lag 1 = mes calendario anterior del cliente
    (cuando existe; en el primer mes del cliente es NaN).
    """
    print("\n" + "=" * 78)
    print("PASO 4 · Lags (shift positivo por cliente) y media móvil de 3 meses")
    print("=" * 78)

    panel = panel.sort_values(CLAVE).reset_index(drop=True)

    for col in ["monto_trx", "num_trx"]:
        for k in (1, 2, 3):
            panel[f"{col}_lag{k}"] = (
                panel.groupby("id_cliente", sort=False)[col].shift(k)
            )
        # Media móvil de los últimos 3 meses disponibles. `mean(axis=1)`
        # ignora NaN: con 1 o 2 meses de historia usa lo que haya.
        panel[f"{col}_ma3"] = panel[
            [f"{col}_lag1", f"{col}_lag2", f"{col}_lag3"]
        ].mean(axis=1)

    # Baseline ingenuo de la Fase 1: 3 × promedio de los últimos 3 meses.
    # Se guarda como columna para comparar modelos en Fase 4/5.
    panel["baseline_monto_3m"] = 3 * panel["monto_trx_ma3"]

    print("  Variables creadas:")
    print("    monto_trx_lag1/2/3 · monto_trx_ma3 · baseline_monto_3m")
    print("    num_trx_lag1/2/3   · num_trx_ma3")
    print(f"  Filas sin lag 1 (primer mes del cliente o sin historia): "
          f"{panel.monto_trx_lag1.isna().sum():,}")
    print(f"  Filas sin baseline (sin ningún mes previo): "
          f"{panel.baseline_monto_3m.isna().sum():,}")

    return panel


# ---------------------------------------------------------------------------
# PASO 5 · Ventana temporal
# ---------------------------------------------------------------------------
def agregar_ventana(panel: pd.DataFrame) -> pd.DataFrame:
    """Etiqueta cada fila con su ventana temporal (split honesto)."""
    print("\n" + "=" * 78)
    print("PASO 5 · Etiqueta de ventana temporal")
    print("=" * 78)

    def _ventana(periodo: str) -> str:
        for nombre, inicio, fin in VENTANAS:
            if inicio <= periodo <= fin:
                return nombre
        return "fuera_de_rango"

    panel["ventana"] = panel["periodo"].map(_ventana)
    resumen = (panel.groupby("ventana", observed=True)
                    .agg(filas=("id_cliente", "size"),
                         con_target=("monto_trx_prox_3m", "count"),
                         periodo_min=("periodo", "min"),
                         periodo_max=("periodo", "max")))
    print(resumen.to_string())
    return panel


# ---------------------------------------------------------------------------
# PASO 6 · Validaciones
# ---------------------------------------------------------------------------
def validar_panel(panel: pd.DataFrame) -> None:
    """Verifica el checkpoint de la Fase 3 y falla si algo no cuadra."""
    print("\n" + "=" * 78)
    print("PASO 6 · Validaciones del panel")
    print("=" * 78)

    # 6.1 Grano: una fila por cliente y periodo.
    duplicados = panel.duplicated(subset=CLAVE).sum()
    print(f"  Duplicados por {CLAVE}: {duplicados}")
    if duplicados:
        raise ValueError("El panel tiene duplicados por id_cliente × periodo")

    # 6.2 Sin columnas prohibidas.
    presentes = sorted(PROHIBIDAS & set(panel.columns))
    print(f"  Columnas prohibidas presentes: {presentes or 'ninguna'}")
    if presentes:
        raise ValueError(f"Columnas prohibidas en el panel: {presentes}")

    # 6.3 El lag 1 debe coincidir con el monto del mes anterior cuando
    #     ese mes existe en el panel. Comparamos contra un auto-merge.
    actual = panel[["id_cliente", "periodo", "monto_trx"]].copy()
    actual["periodo_siguiente"] = (
        pd.to_datetime(actual["periodo"] + "-01")
        + pd.DateOffset(months=1)
    ).dt.strftime("%Y-%m")

    comparacion = panel[["id_cliente", "periodo", "monto_trx_lag1"]].merge(
        actual[["id_cliente", "periodo_siguiente", "monto_trx"]]
        .rename(columns={"monto_trx": "monto_mes_anterior"}),
        left_on=["id_cliente", "periodo"],
        right_on=["id_cliente", "periodo_siguiente"],
        how="inner",
    )
    diferencia = (comparacion["monto_trx_lag1"]
                  - comparacion["monto_mes_anterior"]).abs()
    discrepancias = int((diferencia > 1e-6).sum())
    print(f"  Pares mes-actual/mes-anterior comparados: {len(comparacion):,}")
    print(f"  Discrepancias de lag 1 contra el mes anterior: {discrepancias}")
    if discrepancias:
        raise ValueError("El lag 1 no coincide con el monto del mes anterior")

    # 6.4 Cliente de ejemplo: lags visibles y verificables.
    ejemplo = (panel[panel["id_cliente"] == "C000001"]
               .sort_values("periodo")
               .tail(8))
    cols_ejemplo = ["id_cliente", "periodo", "monto_trx", "monto_trx_lag1",
                    "monto_trx_lag2", "monto_trx_ma3", "baseline_monto_3m"]
    print("\n  Cliente de ejemplo C000001 (últimas 8 filas):")
    print(ejemplo[cols_ejemplo].to_string(index=False))

    # 6.5 Nulos con significado esperado.
    print("\n  Nulos en columnas clave:")
    for col in ["ingreso_declarado", "utilizacion_tc", "nps_encuesta",
                "monto_trx_prox_3m", "monto_trx_lag1"]:
        nulo = panel[col].isna().mean()
        print(f"    {col:<22} {panel[col].isna().sum():>7,} ({nulo:>6.1%})")

    # 6.6 El target solo falta donde debe: churn (no está en el panel)
    #     y los 3 meses de scoring. Comprobamos que 2026-07 a 09 no
    #     tenga target.
    scoring = panel[panel["ventana"] == "scoring"]
    print(f"\n  Scoring 2026-07 a 2026-09: {len(scoring):,} filas · "
          f"target no nulo: {scoring.monto_trx_prox_3m.notna().sum():,}")


# ---------------------------------------------------------------------------
# PASO 7 · Guardar
# ---------------------------------------------------------------------------
def guardar_panel(panel: pd.DataFrame) -> None:
    """Escribe el panel a data/processed/panel.parquet."""
    print("\n" + "=" * 78)
    print("PASO 7 · Guardado")
    print("=" * 78)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(SALIDA, index=False, engine="pyarrow")
    mb = SALIDA.stat().st_size / 1024**2
    print(f"  Guardado: {SALIDA}")
    print(f"  Filas: {len(panel):,} · Columnas: {panel.shape[1]} · "
          f"Tamaño: {mb:,.2f} MB")


# ---------------------------------------------------------------------------
# Orquestación
# ---------------------------------------------------------------------------
def main() -> None:
    tablas = cargar_tablas()
    panel = construir_panel(tablas)
    panel = agregar_derivadas(panel, tablas["clientes"])
    panel = agregar_lags(panel)
    panel = agregar_ventana(panel)

    # Orden de columnas para legibilidad del panel final.
    panel = panel[ORDEN_COLUMNAS]

    validar_panel(panel)
    guardar_panel(panel)

    print("\n" + "=" * 78)
    print("RESUMEN FINAL")
    print("=" * 78)
    print(f"  Panel: {len(panel):,} filas × {panel.shape[1]} columnas")
    print(f"  Clientes: {panel.id_cliente.nunique():,} · "
          f"Periodos: {panel.periodo.nunique()} "
          f"({panel.periodo.min()} a {panel.periodo.max()})")
    print(f"  Duplicados: {panel.duplicated(subset=CLAVE).sum()}")
    print(f"  Prohibidas: {sorted(PROHIBIDAS & set(panel.columns)) or 'ninguna'}")
    print("  Checkpoint Fase 3: OK" if (
        panel.duplicated(subset=CLAVE).sum() == 0
        and not (PROHIBIDAS & set(panel.columns))
    ) else "  Checkpoint Fase 3: REVISAR")
    print("=" * 78)


if __name__ == "__main__":
    main()
