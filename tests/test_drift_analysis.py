"""Tests de src/drift_analysis.py (usan datos sintéticos: no necesitan descargar nada).

Responsable: Persona 2 (Lucía Díez).
Funciones públicas: ninguna (tests de pytest).
"""
import pandas as pd
import pytest

from src.contracts import DRIFT_COLUMNS, FEATURE_COLUMNS
from src.drift_analysis import (evolucion_concentracion, evolucion_por_lote, f1_gases_por_lote,
                                indicador_cambio, metricas_por_lote)
from src.training import entrenar


def crear_config():
    config = {"modelo": "rf", "params": {}, "lotes_train": [1], "lotes_test": [2, 3]}
    return config


def sacar_accuracy(tabla, estrategia, lote):
    filtro = (tabla["estrategia"] == estrategia) & (tabla["lote"] == lote)
    return tabla.loc[filtro, "accuracy"].iloc[0]


def test_formato_de_la_tabla(datos_sinteticos):
    config = crear_config()
    tabla = evolucion_por_lote(datos_sinteticos, config)

    assert list(tabla.columns) == DRIFT_COLUMNS
    assert list(tabla["estrategia"]) == ["fijo", "fijo", "reentrenado", "reentrenado"]
    assert list(tabla["lote"]) == [2, 3, 2, 3]
    assert config == crear_config() #el config no se modifica


def test_el_fijo_coincide_con_entrenar(datos_sinteticos):
    tabla = evolucion_por_lote(datos_sinteticos, crear_config())
    config = crear_config()
    config["lotes_test"] = [3]
    _, metricas = entrenar(datos_sinteticos, config)

    assert sacar_accuracy(tabla, "fijo", 3) == metricas["accuracy"]


def test_reentrenar_recupera_cuando_los_datos_cambian(datos_sinteticos):
    datos = datos_sinteticos.copy()
    filtro = datos["batch"] >= 2
    datos.loc[filtro, FEATURE_COLUMNS] = datos.loc[filtro, FEATURE_COLUMNS] + 20 #deriva grande desde el lote 2
    tabla = evolucion_por_lote(datos, crear_config())

    #en el lote 2 las dos estrategias han entrenado con lo mismo
    assert sacar_accuracy(tabla, "fijo", 2) == sacar_accuracy(tabla, "reentrenado", 2)
    #en el lote 3 el reentrenado ya ha visto el lote 2
    assert sacar_accuracy(tabla, "fijo", 3) < 0.5
    assert sacar_accuracy(tabla, "reentrenado", 3) > 0.9


def test_rechaza_evaluar_en_el_pasado(datos_sinteticos):
    config = crear_config()
    config["lotes_train"] = [3]
    config["lotes_test"] = [2]
    with pytest.raises(ValueError, match="Fuga temporal"):
        evolucion_por_lote(datos_sinteticos, config)


def test_las_cuatro_estrategias(datos_sinteticos):
    config = crear_config()
    config["estrategias"] = ["fijo", "reentrenado", "reciente", "ponderado"]
    tabla = evolucion_por_lote(datos_sinteticos, config)

    assert list(tabla.columns) == DRIFT_COLUMNS
    assert len(tabla) == 8
    assert list(tabla["estrategia"].unique()) == config["estrategias"]


def test_reciente_solo_usa_los_ultimos_lotes(datos_sinteticos):
    lote_4 = datos_sinteticos[datos_sinteticos["batch"] == 3].assign(batch=4)
    lote_5 = datos_sinteticos[datos_sinteticos["batch"] == 3].assign(batch=5)
    datos = pd.concat([datos_sinteticos, lote_4, lote_5], ignore_index=True) #hacen falta mas de 3 lotes anteriores
    config = {"modelo": "rf", "params": {}, "lotes_train": [1], "lotes_test": [5]}

    reciente = metricas_por_lote(datos, config, "reciente")
    reentrenado = metricas_por_lote(datos, config, "reentrenado")

    assert reciente[5]["train_batches"] == [2, 3, 4]
    assert reentrenado[5]["train_batches"] == [1, 2, 3, 4]


def test_estrategia_desconocida(datos_sinteticos):
    config = crear_config()
    config["estrategias"] = ["otra"]
    with pytest.raises(ValueError, match="Estrategia desconocida"):
        evolucion_por_lote(datos_sinteticos, config)


def test_f1_gases_deja_vacio_el_gas_ausente(datos_sinteticos):
    tabla = f1_gases_por_lote(datos_sinteticos, crear_config(), "fijo")

    assert list(tabla.index) == [2, 3]
    assert list(tabla.columns) == [1, 2, 3, 4, 5, 6]
    assert tabla[1].notna().all()
    assert tabla[6].isna().all() #los datos sinteticos no tienen tolueno


def test_indicador_de_cambio_sube_con_datos_raros(datos_sinteticos):
    datos = datos_sinteticos.copy()
    filtro = datos["batch"] == 3
    datos.loc[filtro, FEATURE_COLUMNS] = datos.loc[filtro, FEATURE_COLUMNS] + 100 #lote 3 muy distinto
    tabla = indicador_cambio(datos, [1], [2, 3])

    assert list(tabla["lote"]) == [2, 3]
    assert tabla["porcentaje_anomalias"].iloc[1] > 90
    assert tabla["porcentaje_anomalias"].iloc[1] > tabla["porcentaje_anomalias"].iloc[0]


def test_evolucion_concentracion(datos_sinteticos):
    config = {"modelo": "ridge", "params": {}, "lotes_train": [1], "lotes_test": [2, 3]}
    tabla = evolucion_concentracion(datos_sinteticos, config)

    assert list(tabla.columns) == ["estrategia", "lote", "mae", "mae_referencia"]
    assert len(tabla) == 4
    assert tabla["mae"].iloc[0] == pytest.approx(tabla["mae"].iloc[2]) #en el lote 2 entrenan con lo mismo
