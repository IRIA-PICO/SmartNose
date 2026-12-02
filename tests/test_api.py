"""Tests de la API (api/service.py) y del cliente (src/api_client.py).

Responsable: Persona 4 (Ane).
Funciones públicas: ninguna (tests de pytest).

Casi todos usan datos sintéticos y un modelo pequeño entrenado en el momento, así que
no necesitan descargar nada ni tener la API arrancada. El último test es de integración:
solo se ejecuta si hay una API funcionando en contracts.API_URL.
"""

#* COMPROBACIÓN AUTOMÁTICA DE API Y CLIENTE (api_client.py es a mano)
# ejecutar -> python -m pytest

import numpy as np
import pytest
import requests

import api.service as servicio
from src import api_client
from src.api_client import ErrorAPI, ErrorConexion, comprobar_entrada, predecir, predecir_tabla
from src.contracts import API_OUTPUT_KEYS, API_URL, FEATURE_COLUMNS, GAS_NAMES, N_FEATURES
from src.training import entrenar


# ---------- Piezas de apoyo ----------

class RespuestaFalsa:
    """Imita la respuesta de la API para probar el cliente sin servidor."""

    def __init__(self, codigo=200, cuerpo=None):
        self.status_code = codigo
        self.cuerpo = cuerpo
        self.text = str(cuerpo)

    def json(self):
        return self.cuerpo


def respuesta_buena():
    return {"gas": 1, "gas_name": GAS_NAMES[1], "probabilidades": None, "aviso_fuera_de_rango": False}


@pytest.fixture
def api_de_prueba(datos_sinteticos, monkeypatch):
    """El servicio de verdad, pero con un modelo pequeño y rangos sacados de los datos sintéticos."""
    config = {"modelo": "svm", "params": {}, "lotes_train": [1, 2], "lotes_test": [3]}
    pipeline, _ = entrenar(datos_sinteticos, config)
    entrenamiento = datos_sinteticos[datos_sinteticos["batch"].isin([1, 2])][FEATURE_COLUMNS]
    rangos = (entrenamiento.min().to_numpy(), entrenamiento.max().to_numpy())

    monkeypatch.setattr(servicio, "cargar_modelo", lambda: pipeline)
    monkeypatch.setattr(servicio, "calcular_rangos", lambda: rangos)
    return servicio.SmartNoseAPI.inner(), entrenamiento


# ---------- Servicio: validación de la entrada ----------

def test_validar_entrada_acepta_128_numeros():
    valores = servicio.validar_entrada([0.5] * N_FEATURES)
    assert len(valores) == N_FEATURES


@pytest.mark.parametrize("entrada", [[], [1.0] * 127, [1.0] * 129])
def test_validar_entrada_rechaza_cantidad_incorrecta(entrada):
    with pytest.raises(servicio.InvalidArgument, match="128"):
        servicio.validar_entrada(entrada)


@pytest.mark.parametrize("malo", [float("nan"), float("inf")])
def test_validar_entrada_rechaza_nan_e_infinito(malo):
    entrada = [1.0] * N_FEATURES
    entrada[10] = malo
    with pytest.raises(servicio.InvalidArgument):
        servicio.validar_entrada(entrada)


# ---------- Servicio: predicción y aviso de rango ----------

def test_predict_devuelve_las_claves_del_contrato(api_de_prueba):
    api, entrenamiento = api_de_prueba
    resultado = api.predict(entrenamiento.iloc[0].tolist())

    assert sorted(resultado) == sorted(API_OUTPUT_KEYS)
    assert resultado["gas"] in GAS_NAMES
    assert resultado["gas_name"] == GAS_NAMES[resultado["gas"]]
    assert resultado["probabilidades"] is None  # el SVM no da probabilidades


def test_aviso_es_falso_dentro_del_rango_de_entrenamiento(api_de_prueba):
    api, entrenamiento = api_de_prueba
    for fila in entrenamiento.head(20).to_numpy():  # filas con las que se entrenó
        assert api.predict(fila.tolist())["aviso_fuera_de_rango"] is False


def test_aviso_es_verdadero_si_un_valor_se_sale(api_de_prueba):
    api, entrenamiento = api_de_prueba
    fila = entrenamiento.iloc[0].to_numpy().copy()
    fila[5] = entrenamiento.iloc[:, 5].max() + 100  # una sola variable muy fuera de rango
    assert api.predict(fila.tolist())["aviso_fuera_de_rango"] is True


def test_predict_rechaza_entrada_incorrecta(api_de_prueba):
    api, _ = api_de_prueba
    with pytest.raises(servicio.InvalidArgument):
        api.predict([1.0, 2.0, 3.0])


def test_sin_tabla_de_datos_la_api_funciona_sin_aviso(datos_sinteticos, monkeypatch):
    """Si no existe la tabla limpia, calcular_rangos devuelve None y el aviso queda en None."""
    config = {"modelo": "svm", "params": {}, "lotes_train": [1, 2], "lotes_test": [3]}
    pipeline, _ = entrenar(datos_sinteticos, config)
    monkeypatch.setattr(servicio, "cargar_modelo", lambda: pipeline)
    monkeypatch.setattr(servicio, "calcular_rangos", lambda: (None, None))

    api = servicio.SmartNoseAPI.inner()
    resultado = api.predict(datos_sinteticos[FEATURE_COLUMNS].iloc[0].tolist())
    assert resultado["aviso_fuera_de_rango"] is None


def test_calcular_rangos_usa_solo_los_lotes_de_entrenamiento(datos_sinteticos, tmp_path, monkeypatch):
    ruta = tmp_path / "tabla.parquet"
    datos_sinteticos.to_parquet(ruta)
    monkeypatch.setattr(servicio, "CLEAN_DATA_PATH", ruta)
    monkeypatch.setattr(servicio, "LOTES_ENTRENAMIENTO", [1, 2])

    minimos, maximos = servicio.calcular_rangos()
    esperado = datos_sinteticos[datos_sinteticos["batch"].isin([1, 2])][FEATURE_COLUMNS]
    assert np.allclose(minimos, esperado.min().to_numpy())
    assert np.allclose(maximos, esperado.max().to_numpy())


def test_calcular_rangos_sin_tabla_devuelve_none(tmp_path, monkeypatch):
    monkeypatch.setattr(servicio, "CLEAN_DATA_PATH", tmp_path / "no_existe.parquet")
    assert servicio.calcular_rangos() == (None, None)


# ---------- Cliente ----------

def test_comprobar_entrada_acepta_numeros_validos():
    comprobar_entrada([1, 2.5, np.float64(3.0)] + [0.0] * (N_FEATURES - 3))  # no debe lanzar nada


@pytest.mark.parametrize("entrada", [
    [0.0] * 127,                                  # faltan valores
    [float("nan")] + [0.0] * 127,                 # valor vacío
    ["a"] + [0.0] * 127,                          # texto
    [True] + [0.0] * 127,                         # un booleano no es una medición
])
def test_comprobar_entrada_rechaza_lo_incorrecto(entrada):
    with pytest.raises(ErrorAPI):
        comprobar_entrada(entrada)


def test_predecir_devuelve_el_resultado_de_la_api(monkeypatch):
    enviado = {}

    def post_falso(url, json, timeout):
        enviado.update(url=url, json=json)
        return RespuestaFalsa(200, respuesta_buena())

    monkeypatch.setattr(requests, "post", post_falso)
    resultado = predecir([0.0] * N_FEATURES, url="http://prueba:1234")

    assert resultado == respuesta_buena()
    assert enviado["url"] == "http://prueba:1234/predict"
    assert len(enviado["json"]["features"]) == N_FEATURES


def test_predecir_con_la_api_apagada_lanza_error_de_conexion(monkeypatch):
    def post_falso(*args, **kwargs):
        raise requests.exceptions.ConnectionError("rechazada")

    monkeypatch.setattr(requests, "post", post_falso)
    with pytest.raises(ErrorConexion, match="arrancada"):
        predecir([0.0] * N_FEATURES)


def test_predecir_con_la_api_lenta_lanza_error_de_conexion(monkeypatch):
    def post_falso(*args, **kwargs):
        raise requests.exceptions.Timeout()

    monkeypatch.setattr(requests, "post", post_falso)
    with pytest.raises(ErrorConexion, match="tarda"):
        predecir([0.0] * N_FEATURES)


def test_predecir_muestra_el_mensaje_cuando_la_api_responde_400(monkeypatch):
    monkeypatch.setattr(requests, "post",
                        lambda *a, **k: RespuestaFalsa(400, [{"error": "Se esperaban 128 valores"}]))
    with pytest.raises(ErrorAPI, match="Se esperaban 128 valores"):
        predecir([0.0] * N_FEATURES)


def test_predecir_con_error_500_lanza_error_api(monkeypatch):
    monkeypatch.setattr(requests, "post", lambda *a, **k: RespuestaFalsa(500, {"error": "fallo interno"}))
    with pytest.raises(ErrorAPI, match="500"):
        predecir([0.0] * N_FEATURES)


def test_predecir_con_respuesta_incompleta_lanza_error_api(monkeypatch):
    monkeypatch.setattr(requests, "post", lambda *a, **k: RespuestaFalsa(200, {"gas": 1}))
    with pytest.raises(ErrorAPI, match="campos"):
        predecir([0.0] * N_FEATURES)


def test_predecir_tabla_marca_solo_las_filas_con_problemas(datos_sinteticos, monkeypatch):
    tabla = datos_sinteticos[FEATURE_COLUMNS].head(4).copy()
    tabla.iloc[2, 3] = np.nan  # una fila rota

    class SesionFalsa:
        def post(self, *args, **kwargs):
            return RespuestaFalsa(200, respuesta_buena())

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(requests, "Session", SesionFalsa)
    resultado = predecir_tabla(tabla)

    assert len(resultado) == 4
    assert list(resultado["error"].notna()) == [False, False, True, False]
    assert resultado["gas_name"].iloc[0] == GAS_NAMES[1]
    assert resultado["gas_name"].isna().iloc[2]


def test_predecir_tabla_avisa_de_las_columnas_que_faltan(datos_sinteticos):
    tabla = datos_sinteticos[FEATURE_COLUMNS].head(2).drop(columns=["feature_7"])
    with pytest.raises(ErrorAPI, match="feature_7"):
        predecir_tabla(tabla)


def test_api_disponible_es_falso_si_no_responde(monkeypatch):
    def get_falso(*args, **kwargs):
        raise requests.exceptions.ConnectionError()

    monkeypatch.setattr(requests, "get", get_falso)
    assert api_client.api_disponible() is False


# ---------- Integración (necesita la API arrancada) ----------

@pytest.mark.skipif(not api_client.api_disponible(), reason=f"No hay una API arrancada en {API_URL}")
def test_integracion_con_la_api_real():
    resultado = predecir([0.0] * N_FEATURES)
    assert sorted(resultado) == sorted(API_OUTPUT_KEYS)
    assert resultado["gas_name"] == GAS_NAMES[resultado["gas"]]


'''
ÚLTIMA LINEA QUE ME DEVUELVE:
================================= 28 passed, 27 warnings in 11.13s ==================================
'''