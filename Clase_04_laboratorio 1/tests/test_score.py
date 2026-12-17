"""Tests de la Fase 6: contrato del scoring y del modelo persistido."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import entrenar as ent
import score


@pytest.fixture(scope="module")
def scoring_df() -> pd.DataFrame:
    return score.generar_scoring(guardar=True)


@pytest.fixture(scope="module")
def panel_scoring() -> pd.DataFrame:
    panel = ent.cargar_panel()
    return score.cargar_scoring(panel)


def test_columnas_obligatorias(scoring_df):
    for columna in score.COLUMNAS_REQUERIDAS:
        assert columna in scoring_df.columns


def test_sin_nulos(scoring_df):
    assert scoring_df.isna().sum().sum() == 0


def test_sin_negativos_ni_no_finitos(scoring_df):
    montos = scoring_df["monto_predicho_3m"]
    assert (montos >= 0).all()
    assert np.isfinite(montos).all()


def test_un_registro_por_cliente_periodo(scoring_df):
    assert not scoring_df.duplicated(["id_cliente", "periodo"]).any()


def test_periodos_y_filas(scoring_df, panel_scoring):
    assert set(scoring_df["periodo"]) == set(score.PERIODOS)
    assert len(scoring_df) == len(panel_scoring)


def test_mismas_llaves_que_el_panel(scoring_df, panel_scoring):
    llaves_salida = set(zip(scoring_df["id_cliente"], scoring_df["periodo"]))
    llaves_panel = set(zip(panel_scoring["id_cliente"], panel_scoring["periodo"]))
    assert llaves_salida == llaves_panel


def test_modelo_usado_por_segmento(scoring_df):
    premium = scoring_df["segmento"].eq("Premium")
    assert (scoring_df.loc[premium, "modelo_usado"] == "Ridge").all()
    assert (scoring_df.loc[~premium, "modelo_usado"] == "HGB").all()


def test_artefacto_cargable():
    artefacto = score.cargar_artefacto()
    assert set(artefacto["modelos"]) >= {"Ridge", "HGB"}
    assert artefacto["features"] == ent.FEATURES
    assert not (set(ent.PROHIBIDAS) & set(artefacto["features"]))
    assert artefacto["target"] == ent.TARGET


def test_csv_generado_coincide(scoring_df):
    assert score.SALIDA.exists()
    en_disco = pd.read_csv(score.SALIDA)
    assert list(en_disco.columns) == list(scoring_df.columns)
    assert len(en_disco) == len(scoring_df)
    assert en_disco.isna().sum().sum() == 0
    assert (en_disco["monto_predicho_3m"] >= 0).all()


def test_score_no_reentrena():
    fuente = (ROOT / "src" / "score.py").read_text()
    assert ".fit(" not in fuente
