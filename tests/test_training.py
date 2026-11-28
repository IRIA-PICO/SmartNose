"""Tests de src/training.py (usan datos sintéticos: no necesitan descargar nada).

Responsable: Persona 2 (Lucía Díez).
Funciones públicas: ninguna (tests de pytest).
"""
import numpy as np
import pandas as pd
import pytest

from src.contracts import FEATURE_COLUMNS, METRIC_KEYS
from src.training import (calcular_pesos, cargar_modelo, entrenar, entrenar_concentracion,
                          guardar_modelo)


def crear_config(modelo):
    config = {"modelo": modelo, "params": {}, "lotes_train": [1, 2], "lotes_test": [3]}
    return config


def test_entrenar_devuelve_pipeline_y_metricas(datos_sinteticos):
    for nombre in ["logreg", "rf", "svm"]: #se prueban los tres modelos
        pipeline, metricas = entrenar(datos_sinteticos, crear_config(nombre))

        assert sorted(metricas) == sorted(METRIC_KEYS)
        assert metricas["n_train"] == 240
        assert metricas["n_test"] == 120
        assert metricas["train_batches"] == [1, 2]
        assert metricas["test_batches"] == [3]

        assert list(pipeline.named_steps) == ["preproceso", "modelo"] #el pipeline recibe las 128 features sin escalar
        assert pipeline.n_features_in_ == 128
        predicciones = pipeline.predict(datos_sinteticos[FEATURE_COLUMNS].head(5))
        assert len(predicciones) == 5


def test_el_escalado_solo_aprende_de_train(datos_sinteticos):
    pipeline, _ = entrenar(datos_sinteticos, crear_config("logreg"))
    escalado = pipeline.named_steps["preproceso"].named_steps["escalado"]
    assert escalado.n_samples_seen_ == 240


def test_se_aplican_los_parametros(datos_sinteticos):
    config = crear_config("rf")
    config["params"] = {"n_estimators": 7}
    pipeline, _ = entrenar(datos_sinteticos, config)
    assert len(pipeline.named_steps["modelo"].estimators_) == 7


def test_entrenar_rechaza_un_modelo_desconocido(datos_sinteticos):
    with pytest.raises(ValueError, match="Modelo desconocido"):
        entrenar(datos_sinteticos, crear_config("otro"))


def test_entrenar_rechaza_entrenar_con_el_futuro(datos_sinteticos):
    config = crear_config("logreg")
    config["lotes_train"] = [3]
    config["lotes_test"] = [1]
    with pytest.raises(ValueError, match="Fuga temporal"):
        entrenar(datos_sinteticos, config)


def test_guardar_y_cargar_modelo(datos_sinteticos, tmp_path):
    pipeline, _ = entrenar(datos_sinteticos, crear_config("rf"))
    ruta = tmp_path / "carpeta_nueva" / "modelo.joblib" #ruta temporal para no pisar el modelo real
    guardar_modelo(pipeline, ruta)
    recargado = cargar_modelo(ruta)

    X = datos_sinteticos[FEATURE_COLUMNS]
    assert list(recargado.predict(X)) == list(pipeline.predict(X))


def test_los_pesos_dan_mas_importancia_a_lo_reciente():
    lotes = pd.Series([1, 1, 3, 3])
    pesos = calcular_pesos(lotes)
    assert list(pesos) == [0.5, 0.5, 1.5, 1.5] #la media es 1


def test_entrenar_ponderando_cambia_el_modelo(datos_sinteticos):
    config = crear_config("logreg")
    normal, _ = entrenar(datos_sinteticos, config)
    config["ponderar_recientes"] = True
    ponderado, _ = entrenar(datos_sinteticos, config)

    coeficientes_normal = normal.named_steps["modelo"].coef_
    coeficientes_ponderado = ponderado.named_steps["modelo"].coef_
    assert not np.allclose(coeficientes_normal, coeficientes_ponderado)


def test_entrenar_concentracion(datos_sinteticos):
    for nombre in ["ridge", "rf"]:
        pipeline, metricas = entrenar_concentracion(datos_sinteticos, crear_config(nombre))
        assert metricas["n_train"] == 240
        assert metricas["n_test"] == 120
        assert metricas["mae"] >= 0
        assert len(pipeline.predict(datos_sinteticos[FEATURE_COLUMNS].head(5))) == 5


def test_la_concentracion_se_aprende_si_esta_en_las_features(datos_sinteticos):
    datos = datos_sinteticos.copy()
    datos["feature_1"] = datos["concentration"] #se mete la respuesta en una feature a proposito
    _, metricas = entrenar_concentracion(datos, crear_config("rf"))
    assert metricas["mae"] < 1
    assert metricas["mae"] < metricas["mae_referencia"]
