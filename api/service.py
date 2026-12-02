"""Servicio BentoML de SmartNose: recibe una medición y devuelve el gas predicho.

Responsable: Persona 4 (Ane).
Funciones públicas: SmartNoseAPI.predict(features).
Uso: bentoml serve api.service:SmartNoseAPI
"""

#* LA API (por defecto en el puerto 3000; Ane la ejecuta en el 3123)

import numpy as np
import pandas as pd
import bentoml
from bentoml.exceptions import InvalidArgument

from src.contracts import CLEAN_DATA_PATH, FEATURE_COLUMNS, GAS_NAMES, N_FEATURES
from src.training import cargar_modelo

#! PARA LANZAR API --> bentoml serve api.service:SmartNoseAPI
#! API DE ANE (solo en su ordenador, puerto 3123) --> bentoml serve api.service:SmartNoseAPI --port 3123

# Lotes con los que se entrenó el modelo final.
# El rango "normal" de cada variable se calcula solo con ellos.
LOTES_ENTRENAMIENTO = [1, 2, 3, 4, 5, 6, 7, 8, 9]


def calcular_rangos():
    """Mínimo y máximo de cada una de las 128 variables en los lotes de entrenamiento.

    Devuelve (minimos, maximos) como arrays de numpy, o (None, None) si no existe
    la tabla limpia (entonces la API sigue funcionando, pero sin el aviso de rango).
    """
    if not CLEAN_DATA_PATH.exists():
        return None, None
    datos = pd.read_parquet(CLEAN_DATA_PATH)
    entrenamiento = datos[datos["batch"].isin(LOTES_ENTRENAMIENTO)]
    valores = entrenamiento[FEATURE_COLUMNS]
    return valores.min().to_numpy(), valores.max().to_numpy()


def validar_entrada(features):
    """Comprueba que la entrada son exactamente 128 números finitos.

    Si algo está mal lanza InvalidArgument, que BentoML convierte en un error 400
    (petición incorrecta) con un mensaje claro, en vez de un error 500 confuso.
    """
    # si son textos Bentoml los rechaza
    if len(features) != N_FEATURES:
        raise InvalidArgument(f"Se esperaban {N_FEATURES} valores y han llegado {len(features)}.")
    valores = np.asarray(features, dtype=float)
    if not np.isfinite(valores).all():
        raise InvalidArgument("Hay valores vacíos (NaN) o infinitos en la medición.")
    return valores


@bentoml.service # convierte el codigo en un servicio al que se le pueden hacer peticiones HTTP
class SmartNoseAPI:
    def __init__(self):
        # Esto se ejecuta una sola vez, al arrancar la API: se carga el modelo
        # (ya incluye el preprocesado) y se calculan los rangos de entrenamiento.
        self.modelo = cargar_modelo()
        self.minimos, self.maximos = calcular_rangos()

    @bentoml.api # ventana donde llega la petición HTTP y se devuelve la respuesta
    def predict(self, features: list[float]) -> dict:
        valores = validar_entrada(features) # comprueba que la entrada es correcta

        # convierte la lista de floats a -> tabla de 128 columnas (feature_1, feature_2, ..., feature_128) y 1 fila
        medicion = pd.DataFrame([valores], columns=FEATURE_COLUMNS)
        
        # devuelve el codigo de GAS PREDICHO (1=Acetona, 2=Acetaldehído, 3=Etanol, 4=Etileno, 5=Amoníaco, 6=Tolueno)
        gas = int(self.modelo.predict(medicion)[0])

        # Aviso: True si alguna variable se sale del rango visto al entrenar.
        # Significa "medición poco habitual", NO "el modelo está fallando".
        if self.minimos is None:
            aviso = None
        else:
            aviso = bool(((valores < self.minimos) | (valores > self.maximos)).any())

        return {
            "gas": gas,
            "gas_name": GAS_NAMES[gas],
            "probabilidades": None,  # el SVM final no calcula probabilidades
            "aviso_fuera_de_rango": aviso,
        }

    #! Ahora sin el archivo src/api_client.py, la API solo devuelve el gas predicho y error 400 porque solo se mandó 1 medición!!
    # -> ir a src/api_client.py
