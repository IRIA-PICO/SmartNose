"""Cliente HTTP para la API BentoML local.

Responsable: Persona 4 (Ane).
Funciones públicas: predecir(features, url), predecir_tabla(tabla, url), api_disponible(url).
Errores: ErrorAPI (cualquier problema) y ErrorConexion (la API no responde).
"""

# Es como el "MENSAJERO" ENTRE LA APP Y LA API (la app no tiene ni idea de como funciona la api, solo le manda los datos y recibe la predicción)

import math
import numbers
import pandas as pd
import requests
from src.contracts import API_OUTPUT_KEYS, API_SERVICE_NAME, API_URL, FEATURE_COLUMNS, N_FEATURES

# Segundos que esperamos a que la API responda antes de rendirnos
TIEMPO_MAXIMO = 10


class ErrorAPI(Exception):
    """Problema al usar la API. El mensaje está pensado para enseñarlo tal cual en la app."""

class ErrorConexion(ErrorAPI):
    """La API no responde (apagada, puerto equivocado o demasiado lenta)."""

def comprobar_entrada(features):
    """Revisa en el cliente que hay 128 números válidos, antes de molestar a la API.

    Así se ahorra una petición y el mensaje de error sale al momento.
    """
    if len(features) != N_FEATURES:
        raise ErrorAPI(f"La medición debe tener {N_FEATURES} valores y tiene {len(features)}.")
    for valor in features:
        # bool es un tipo de número en Python, pero aquí no tiene sentido
        if isinstance(valor, bool) or not isinstance(valor, numbers.Real) or not math.isfinite(valor):
            raise ErrorAPI("La medición tiene valores vacíos o que no son números.")


def mensaje_de_la_api(respuesta):
    """Saca el texto del error de la respuesta de la API (puede venir de dos formas)."""
    try:
        cuerpo = respuesta.json()
        if isinstance(cuerpo, list) and cuerpo:  # nuestros errores: [{"error": "..."}]
            cuerpo = cuerpo[0]
        return str(cuerpo.get("error", cuerpo))
    except (ValueError, AttributeError):
        return respuesta.text[:200]


def predecir(features, url=API_URL, sesion=None): # FUNCIÓN PRINCIPAL
    """Envía 128 floats a la API y devuelve un dict con contracts.API_OUTPUT_KEYS.

    sesion es opcional: si se predicen muchas filas seguidas, reutilizar una
    requests.Session hace las peticiones bastante más rápidas.
    Lanza ErrorConexion si la API no responde y ErrorAPI para cualquier otro problema.
    """
    comprobar_entrada(features) # Revisa que la entrada es correcta antes de enviar a la API, para no molestarla con algo que sabemos que va a rechazar
    features = [float(valor) for valor in features]  # a floats normales, para poder enviarlos en JSON

    enviar = (sesion or requests).post
    try:
        respuesta = enviar(f"{url}/predict", json={"features": features}, timeout=TIEMPO_MAXIMO)
    except requests.exceptions.ConnectionError:
        # primer tipo de error: la API no está arrancada o el puerto es incorrecto
        raise ErrorConexion(f"No se puede conectar con la API en {url}. ¿Está arrancada? "
                            "Ejecuta: bentoml serve api.service:SmartNoseAPI")
    except requests.exceptions.Timeout:
        # segundo tipo de error: la API tarda demasiado en responder
        raise ErrorConexion(f"La API en {url} tarda demasiado en responder.")

    if respuesta.status_code == 400:
        raise ErrorAPI(f"La API ha rechazado la medición: {mensaje_de_la_api(respuesta)}")
    if respuesta.status_code in (404, 405):
        # nuestra API siempre tiene /predict: si no existe, en esa dirección hay otro programa
        raise ErrorConexion(otro_programa(url))
    if respuesta.status_code != 200:
        raise ErrorAPI(f"La API ha fallado (código {respuesta.status_code}): {mensaje_de_la_api(respuesta)}")

    try:
        resultado = respuesta.json()
    except ValueError:  # ha llegado una página web u otra cosa que no es JSON
        raise ErrorConexion(otro_programa(url))
    if not isinstance(resultado, dict):
        raise ErrorConexion(otro_programa(url))
    faltan = [clave for clave in API_OUTPUT_KEYS if clave not in resultado]
    if faltan:
        raise ErrorAPI(f"La respuesta de la API no trae estos campos: {faltan}")
    return resultado


def predecir_tabla(tabla, url=API_URL): # para el CSV --> recibe tabla (feature_1 ... feature_128) y predice cada fila -> devuelve tabla (gas, gas_name, aviso_fuera_de_rango, error)
    """Predice cada fila de una tabla (por ejemplo, un CSV subido) y devuelve otra tabla.

    La tabla debe tener las columnas feature_1 ... feature_128. Devuelve una fila por
    fila de entrada con gas, gas_name, aviso_fuera_de_rango y error. Si una fila
    tiene un problema (por ejemplo, un valor vacío) esa fila lleva el texto en
    "error" y las demás se predicen igual. Si la API no responde, se lanza
    ErrorConexion, porque no tiene sentido seguir intentándolo.
    """
    faltan = [columna for columna in FEATURE_COLUMNS if columna not in tabla.columns]
    if faltan:
        raise ErrorAPI(f"Al CSV le faltan {len(faltan)} columnas (por ejemplo: {faltan[:3]}). "
                       f"Debe tener {N_FEATURES} columnas, de feature_1 a feature_{N_FEATURES}.")

    filas = []
    with requests.Session() as sesion:
        for valores in tabla[FEATURE_COLUMNS].to_numpy().tolist():
            try:
                resultado = predecir(valores, url, sesion)
                filas.append({"gas": resultado["gas"], "gas_name": resultado["gas_name"],
                              "aviso_fuera_de_rango": resultado["aviso_fuera_de_rango"], "error": None})
            except ErrorConexion:
                raise
            except ErrorAPI as error:
                filas.append({"gas": None, "gas_name": None, "aviso_fuera_de_rango": None,
                              "error": str(error)})
    resultado = pd.DataFrame(filas, index=tabla.index)
    resultado["gas"] = resultado["gas"].astype("Int64")  # entero, aunque haya filas sin resultado
    return resultado


def otro_programa(url):
    """Mensaje para cuando en la dirección de la API contesta otro programa."""
    return (f"En {url} responde otro programa, no la API de SmartNose. Arranca la API en otro puerto "
            "(por ejemplo --port 3123) y define SMARTNOSE_API_URL con esa dirección (ver README).")


def api_disponible(url=API_URL):
    """True solo si en url responde la API de SmartNose (se pregunta a /info).

    No basta con que algo conteste: otros programas también responden a /healthz,
    y entonces la app diría "conectada" y fallaría al predecir.
    """
    try:
        respuesta = requests.post(f"{url}/info", json={}, timeout=2)
        datos = respuesta.json()
    except (requests.exceptions.RequestException, ValueError):
        return False
    return respuesta.status_code == 200 and isinstance(datos, dict) and datos.get("servicio") == API_SERVICE_NAME


'''
PRUEBA A MANO DE LA api_client: - hay que repetirlo cada vez que se reinicia API (se borra memoria) -> test_api es AUTOMÁTICO

TERMINAL/ME DEVUELVE:
>>> import pandas as pd
>>> from src.api_client import predecir, api_disponible
>>> from src.contracts import CLEAN_DATA_PATH, FEATURE_COLUMNS
>>> 
>>> url = "http://localhost:3123"
>>> datos = pd.read_parquet(CLEAN_DATA_PATH)
>>> fila = datos[datos["batch"] == 1].iloc[0]
>>> 
>>> print("API encendida:", api_disponible(url))
API encendida: True
>>> resultado = predecir(fila[FEATURE_COLUMNS].tolist(), url)
>>> print("gas:", resultado["gas"])
gas: 1
>>> print("nombre:", resultado["gas_name"])
nombre: Acetona
>>> print("probabilidades:", resultado["probabilidades"])
probabilidades: None
>>> print("aviso fuera de rango:", resultado["aviso_fuera_de_rango"])
aviso fuera de rango: False
>>> print("El gas real era:", fila["gas_name"])
El gas real era: Acetona
'''