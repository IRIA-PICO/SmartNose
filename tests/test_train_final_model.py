"""Tests del script del modelo final (scripts/train_final_model.py) y de cómo lo carga la API.

Responsable: Persona 2 (Lucía Díez) y Persona 4 (Ane).
Funciones públicas: ninguna (tests de pytest).

Usan datos sintéticos y un almacén de BentoML temporal, así que no tocan los modelos
guardados en el ordenador ni necesitan descargar nada.
"""
import numpy as np
import pytest
from bentoml._internal.configuration.containers import BentoMLContainer
from bentoml._internal.models import ModelStore

import api.service as servicio
from scripts.train_final_model import calcular_rangos, guardar_en_bentoml
from src.contracts import BENTO_MODEL_NAME, FEATURE_COLUMNS, N_FEATURES
from src.training import entrenar

CONFIG = {"modelo": "svm", "params": {}, "lotes_train": [1, 2], "lotes_test": [3]}


@pytest.fixture
def almacen_temporal(tmp_path):
    """Hace que BentoML guarde los modelos en una carpeta temporal mientras dura el test."""
    anterior = BentoMLContainer.model_store.get()
    BentoMLContainer.model_store.set(ModelStore(tmp_path))
    yield tmp_path
    BentoMLContainer.model_store.set(anterior)


def test_calcular_rangos_usa_solo_los_lotes_de_entrenamiento(datos_sinteticos):
    rangos = calcular_rangos(datos_sinteticos, [1, 2])
    esperado = datos_sinteticos[datos_sinteticos["batch"].isin([1, 2])][FEATURE_COLUMNS]
    assert len(rangos["minimos"]) == len(rangos["maximos"]) == N_FEATURES
    assert np.allclose(rangos["minimos"], esperado.min().to_numpy())
    assert np.allclose(rangos["maximos"], esperado.max().to_numpy())


def test_el_modelo_guardado_en_bentoml_se_carga_igual_en_la_api(datos_sinteticos, almacen_temporal):
    pipeline, metricas = entrenar(datos_sinteticos, CONFIG)
    rangos = calcular_rangos(datos_sinteticos, CONFIG["lotes_train"])
    etiqueta = guardar_en_bentoml(pipeline, metricas, rangos, CONFIG)
    assert etiqueta.name == BENTO_MODEL_NAME

    cargado, minimos, maximos, info = servicio.cargar_modelo_final(
        servicio.BentoModel(f"{BENTO_MODEL_NAME}:latest"))

    # mismas predicciones que el pipeline original
    X = datos_sinteticos[FEATURE_COLUMNS]
    assert (cargado.predict(X) == pipeline.predict(X)).all()
    # los rangos y los metadatos viajan con el modelo
    assert np.allclose(minimos, rangos["minimos"]) and np.allclose(maximos, rangos["maximos"])
    assert info["lotes_train"] == [1, 2]
    assert info["accuracy_test"] == round(metricas["accuracy"], 4)
    assert info["version"] == str(etiqueta)
