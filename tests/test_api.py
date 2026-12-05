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


class RespuestaDeOtroPrograma(RespuestaFalsa):
    """Imita a otro programa en el mismo puerto: responde 200, pero con una página web y no con JSON."""

    def __init__(self):
        super().__init__(200, '<a href="/login">Found</a>.')

    def json(self):
        raise ValueError("Expecting value")  # requests lanza un JSONDecodeError, que es un ValueError


def respuesta_buena():
    return {"gas": 1, "gas_name": GAS_NAMES[1], "probabilidades": None, "aviso_fuera_de_rango": False}


@pytest.fixture
def api_de_prueba(datos_sinteticos, monkeypatch):
    """El servicio de verdad, pero con un modelo pequeño y rangos sacados de los datos sintéticos."""
    config = {"modelo": "svm", "params": {}, "lotes_train": [1, 2], "lotes_test": [3]}
    pipeline, _ = entrenar(datos_sinteticos, config)
    entrenamiento = datos_sinteticos[datos_sinteticos["batch"].isin([1, 2])][FEATURE_COLUMNS]
    minimos, maximos = entrenamiento.min().to_numpy(), entrenamiento.max().to_numpy()
    info = {"modelo": "svm", "lotes_train": [1, 2], "version": "smartnose_gas:prueba"}

    monkeypatch.setattr(servicio, "cargar_modelo_final", lambda: (pipeline, minimos, maximos, info))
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


def test_sin_modelo_en_bentoml_el_error_dice_como_entrenarlo():
    referencia = servicio.BentoModel("modelo_que_no_existe:latest")
    with pytest.raises(RuntimeError, match="train_final_model"):
        servicio.cargar_modelo_final(referencia)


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
    def post_falso(*args, **kwargs):
        raise requests.exceptions.ConnectionError()

    monkeypatch.setattr(requests, "post", post_falso)
    assert api_client.api_disponible() is False


def test_api_disponible_es_verdadero_con_nuestra_api(monkeypatch):
    preguntado = {}

    def post_falso(url, json, timeout):
        preguntado["url"] = url
        return RespuestaFalsa(200, {"servicio": "SmartNose", "n_features": N_FEATURES})

    monkeypatch.setattr(requests, "post", post_falso)
    assert api_client.api_disponible("http://prueba:1234") is True
    assert preguntado["url"] == "http://prueba:1234/info"


def test_api_disponible_es_falso_si_responde_otro_programa(monkeypatch):
    # El fallo que encontramos: otro programa en el puerto 3000 respondía 200 y la app decía "conectada"
    monkeypatch.setattr(requests, "post", lambda *a, **k: RespuestaDeOtroPrograma())
    assert api_client.api_disponible() is False

    monkeypatch.setattr(requests, "post", lambda *a, **k: RespuestaFalsa(200, {"status": "ok"}))
    assert api_client.api_disponible() is False


def test_predecir_con_otro_programa_en_el_puerto_lanza_error_de_conexion(monkeypatch):
    monkeypatch.setattr(requests, "post", lambda *a, **k: RespuestaDeOtroPrograma())
    with pytest.raises(ErrorConexion, match="otro programa"):
        predecir([0.0] * N_FEATURES)

    monkeypatch.setattr(requests, "post", lambda *a, **k: RespuestaFalsa(404, "Not Found"))
    with pytest.raises(ErrorConexion, match="otro programa"):
        predecir([0.0] * N_FEATURES)


def test_info_identifica_el_servicio(api_de_prueba):
    servicio_api, _ = api_de_prueba
    info = servicio_api.info()
    assert info["servicio"] == "SmartNose"
    assert info["n_features"] == N_FEATURES
    assert info["modelo"]["version"] == "smartnose_gas:prueba"  # dice qué modelo está usando


def test_la_url_de_la_api_se_puede_cambiar_con_una_variable_de_entorno(monkeypatch):
    import importlib

    from src import contracts

    monkeypatch.setenv("SMARTNOSE_API_URL", "http://localhost:3123")
    assert importlib.reload(contracts).API_URL == "http://localhost:3123"
    monkeypatch.delenv("SMARTNOSE_API_URL")
    assert importlib.reload(contracts).API_URL == "http://localhost:3000"


# ---------- Integración (necesita la API arrancada) ----------

@pytest.mark.skipif(not api_client.api_disponible(), reason=f"No hay una API de SmartNose en {API_URL}")
def test_integracion_con_la_api_real():
    resultado = predecir([0.0] * N_FEATURES)
    assert sorted(resultado) == sorted(API_OUTPUT_KEYS)
    assert resultado["gas_name"] == GAS_NAMES[resultado["gas"]]


'''
ÚLTIMA LINEA QUE ME DEVUELVE:
================================= 28 passed, 27 warnings in 11.13s ==================================
'''