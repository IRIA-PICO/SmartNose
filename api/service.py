"""Servicio BentoML de SmartNose: recibe una medición y devuelve el gas predicho.

Responsable: Persona 4 (Ane).
Funciones públicas: SmartNoseAPI.predict(features), SmartNoseAPI.info().
Uso: bentoml serve api.service:SmartNoseAPI   (puerto 3000; con otro puerto, ver README)
Antes hay que entrenar y guardar el modelo: python scripts/train_final_model.py
"""

import numpy as np
import pandas as pd
import bentoml
from bentoml.exceptions import BentoMLException, InvalidArgument
from bentoml.models import BentoModel

from src.contracts import API_SERVICE_NAME, BENTO_MODEL_NAME, FEATURE_COLUMNS, GAS_NAMES, N_FEATURES

# Referencia al modelo guardado en BentoML (la última versión). Al declararla así,
# "bentoml build" mete también el modelo dentro del paquete de la API.
MODELO = BentoModel(f"{BENTO_MODEL_NAME}:latest")


def cargar_modelo_final(referencia=MODELO):
    """Carga del almacén de BentoML el pipeline, los rangos y los metadatos del modelo final.

    Devuelve (pipeline, minimos, maximos, info). Los rangos son el mínimo y el máximo de cada
    variable en los lotes de entrenamiento, guardados junto al modelo al entrenarlo.
    """
    try:
        modelo = referencia.resolve()
    except BentoMLException:
        raise RuntimeError(f"No hay ningún modelo {BENTO_MODEL_NAME} en BentoML. "
                           "Entrénalo primero con: python scripts/train_final_model.py")
    pipeline = bentoml.sklearn.load_model(modelo)
    rangos = modelo.custom_objects["rangos"]
    info = dict(modelo.info.metadata, version=str(modelo.tag))
    return pipeline, np.array(rangos["minimos"]), np.array(rangos["maximos"]), info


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
    modelo_bento = MODELO  # así BentoML sabe que este servicio necesita ese modelo

    def __init__(self):
        # Esto se ejecuta una sola vez, al arrancar la API: se carga el modelo
        # (ya incluye el preprocesado) con sus rangos de entrenamiento y sus metadatos.
        self.modelo, self.minimos, self.maximos, self.info_modelo = cargar_modelo_final()

    @bentoml.api # ventana donde llega la petición HTTP y se devuelve la respuesta
    def predict(self, features: list[float]) -> dict:
        valores = validar_entrada(features) # comprueba que la entrada es correcta

        # convierte la lista de floats a -> tabla de 128 columnas (feature_1, feature_2, ..., feature_128) y 1 fila
        medicion = pd.DataFrame([valores], columns=FEATURE_COLUMNS)
        
        # devuelve el codigo de GAS PREDICHO (1=Acetona, 2=Acetaldehído, 3=Etanol, 4=Etileno, 5=Amoníaco, 6=Tolueno)
        gas = int(self.modelo.predict(medicion)[0])

        # Aviso: True si alguna variable se sale del rango visto al entrenar.
        # Significa "medición poco habitual", NO "el modelo está fallando".
        aviso = bool(((valores < self.minimos) | (valores > self.maximos)).any())

        return {
            "gas": gas,
            "gas_name": GAS_NAMES[gas],
            "probabilidades": None,  # el SVM final no calcula probabilidades
            "aviso_fuera_de_rango": aviso,
        }

    @bentoml.api
    def info(self) -> dict:
        """Dice quién responde. El cliente lo usa para comprobar que en esa dirección está
        esta API y no otro programa que también conteste (por ejemplo, en el puerto 3000).
        También dice qué modelo usa: versión, lotes de entrenamiento y resultado en el lote 10."""
        return {"servicio": API_SERVICE_NAME, "n_features": N_FEATURES, "modelo": self.info_modelo}
