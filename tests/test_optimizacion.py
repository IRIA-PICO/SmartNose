"""Tests de src/optimizacion.py (usan datos sintéticos: no necesitan descargar nada).
"""
import numpy as np
import pytest

from src.optimizacion import (buscar_hiperparametros, comparar_reducciones, curvas_roc,
                              elegir_umbral, mejores_parametros)
from src.preprocessing import separar_xy
from src.training import entrenar

PLIEGUES = [([1], [2]), ([1, 2], [3])]


def test_buscar_hiperparametros_ordena_y_prueba_todas(datos_sinteticos):
    tabla = buscar_hiperparametros(datos_sinteticos, "logreg", {"C": [0.01, 1, 100]}, PLIEGUES)

    assert len(tabla) == 3 #una fila por combinacion
    assert list(tabla["f1_validacion"]) == sorted(tabla["f1_validacion"], reverse=True)
    assert {"C", "f1_validacion", "f1_pliegue_1", "f1_pliegue_2"} <= set(tabla.columns)


def test_mejores_parametros_conserva_los_tipos(datos_sinteticos):
    rejilla = {"n_estimators": [10, 20], "max_depth": [2, 5]}
    tabla = buscar_hiperparametros(datos_sinteticos, "rf", rejilla, PLIEGUES)
    params = mejores_parametros(tabla, rejilla)

    assert isinstance(params["max_depth"], int) #no 5.0
    assert params["n_estimators"] in [10, 20]


def test_la_busqueda_no_usa_el_lote_de_test(datos_sinteticos):
    solo_1_y_2 = datos_sinteticos[datos_sinteticos["batch"] != 3]
    tabla = buscar_hiperparametros(solo_1_y_2, "logreg", {"C": [1]}, [([1], [2])])
    assert len(tabla) == 1 #funciona sin el lote 3, asi que no lo necesita


def test_entrenar_con_columnas_y_pca(datos_sinteticos):
    config = {"modelo": "logreg", "params": {}, "lotes_train": [1, 2], "lotes_test": [3],
              "columnas": ["feature_1", "feature_2", "feature_3"], "pca": 2}
    pipeline, _ = entrenar(datos_sinteticos, config)

    assert list(pipeline.named_steps) == ["preproceso", "pca", "modelo"]
    assert pipeline.n_features_in_ == 3


def test_comparar_reducciones(datos_sinteticos):
    tabla = comparar_reducciones(datos_sinteticos, "logreg", {}, PLIEGUES, [1, 2], [3],
                                 sensores=[16, 4], componentes=[None, 5])
    assert len(tabla) == 4
    assert list(tabla.columns) == ["sensores", "componentes_pca", "f1_validacion", "f1_test"]


def test_curvas_roc_un_gas_contra_el_resto(datos_sinteticos):
    pipeline, _ = entrenar(datos_sinteticos, {"modelo": "svm", "params": {},
                                              "lotes_train": [1, 2], "lotes_test": [3]})
    X, y = separar_xy(datos_sinteticos[datos_sinteticos["batch"] == 3])
    curvas = curvas_roc(pipeline, X, y)

    assert sorted(curvas) == [1, 2, 3] #solo los gases que hay
    for fpr, tpr, area in curvas.values():
        assert len(fpr) == len(tpr)
        assert 0 <= area <= 1


def test_curvas_roc_salta_lo_que_no_se_puede_dibujar(datos_sinteticos):
    pipeline, _ = entrenar(datos_sinteticos, {"modelo": "svm", "params": {},
                                              "lotes_train": [1, 2], "lotes_test": [3]})
    test = datos_sinteticos[datos_sinteticos["batch"] == 3].copy()
    test.loc[test["gas"] == 3, "gas"] = 4 #un gas con el que el modelo no se ha entrenado

    X, y = separar_xy(test)
    assert sorted(curvas_roc(pipeline, X, y)) == [1, 2] #el gas 4 no lo conoce el modelo

    X, y = separar_xy(test[test["gas"] == 1])
    assert curvas_roc(pipeline, X, y) == {} #solo hay un gas: no hay negativos


def test_elegir_umbral_es_el_mas_bajo_que_llega_al_objetivo():
    confianza = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    aciertos = np.array([False, False, True, True, True, True])

    assert elegir_umbral(confianza, aciertos, [0.5, 0.6, 0.7, 0.8], objetivo=0.95) == 0.7
    assert elegir_umbral(confianza, aciertos, [0.5, 0.6], objetivo=1.0) == 0.6 #si no llega, el mas alto
