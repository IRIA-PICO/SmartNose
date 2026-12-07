"""Carga de datos para la app y nombres legibles de las 128 variables.

No transforma los datos: solo lee el Parquet que prepara src/data_loader.py.
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.contracts import CLEAN_DATA_PATH, MODEL_PATH  # noqa: E402
# los sensores y sus características se definen en src/preprocessing.py
from src.preprocessing import CARACTERISTICAS, N_CARACTERISTICAS, N_SENSORES, columna  # noqa: E402,F401
from src.preprocessing import nombre_legible as _nombre_feature  # noqa: E402

OTRAS_COLUMNAS = {"concentration": "Concentración (ppmv)", "batch": "Lote", "gas_name": "Gas"}


def nombre_legible(nombre_columna):
    """Nombre que se entiende para una columna, por ejemplo feature_9 es el sensor 2 con su ΔR estacionario.

    Las columnas que no son features (batch, concentration...) también tienen nombre.
    """
    return OTRAS_COLUMNAS.get(nombre_columna) or _nombre_feature(nombre_columna)


@st.cache_data(show_spinner="Cargando mediciones...")
def cargar_datos():
    """Lee data/processed/gas_drift.parquet una sola vez (luego usa la caché).

    Si el archivo no existe, explica cómo crearlo y detiene la página.
    """
    if not CLEAN_DATA_PATH.exists():
        st.error(
            "No encuentro `data/processed/gas_drift.parquet`. Desde la raíz del proyecto ejecuta:\n\n"
            "`python scripts/download_data.py` y después `python -m src.data_loader`."
        )
        st.stop()
    return pd.read_parquet(CLEAN_DATA_PATH)


def modelo_disponible():
    """True si ya se ha entrenado el modelo final (python scripts/train_final_model.py)."""
    return MODEL_PATH.exists()
