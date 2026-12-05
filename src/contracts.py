"""Contrato técnico compartido: constantes y formatos que usamos todas.

Responsable: Persona 2 (Lucía Díez). Cualquier cambio se avisa al equipo antes de subirlo a main.
Funciones públicas: ninguna (solo constantes).
"""
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
CLEAN_DATA_PATH = PROCESSED_DIR / "gas_drift.parquet"
MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "smartnose_pipeline.joblib"

RANDOM_STATE = 42

# Modelo final: lo entrena scripts/train_final_model.py y lo usa la API.
# C y gamma salen de la validación hacia delante del notebook (sección 6.6), sin mirar el lote 10.
MODELO_FINAL = {"modelo": "svm", "params": {"C": 10, "gamma": 0.01},
                "lotes_train": [1, 2, 3, 4, 5, 6, 7, 8, 9], "lotes_test": [10]}
# Nombre con el que se guarda en el almacén de modelos de BentoML (bentoml models list)
BENTO_MODEL_NAME = "smartnose_gas"
# Dirección de la API. Si el puerto 3000 está ocupado en tu ordenador, arranca la API con --port 3123
API_URL = os.environ.get("SMARTNOSE_API_URL", "http://localhost:3000")
# Lo que responde el endpoint /info: así el cliente sabe que contesta nuestra API y no otro programa
API_SERVICE_NAME = "SmartNose"

N_BATCHES = 10
N_FEATURES = 128
# El orden es fijo: es el mismo en la tabla, en el entrenamiento y en la API
FEATURE_COLUMNS = []
for numero in range(1, N_FEATURES + 1):
    FEATURE_COLUMNS.append(f"feature_{numero}")

TABLE_COLUMNS = ["batch", "gas", "gas_name", "concentration"] + FEATURE_COLUMNS
# Nombre de cada código de gas. Con este orden los recuentos por gas de los archivos cuadran con
# las tablas publicadas. El texto de UCI da otro orden (1=Etanol, 2=Etileno, 3=Amoníaco,
# 4=Acetaldehído, 5=Acetona, 6=Tolueno), pero no coincide con esos recuentos.
# Los modelos usan el código, así que esto solo afecta a los nombres.
GAS_NAMES = {1: "Acetona", 2: "Acetaldehído", 3: "Etanol",
             4: "Etileno", 5: "Amoníaco", 6: "Tolueno"}

# Formato común de métricas (claves del dict) ---
# f1_por_gas: {codigo_gas: f1}
# matriz_confusion: lista de listas (filas = real, columnas = predicho), códigos de menor a mayor
# n_train, n_test: número de filas; train_batches, test_batches: listas de lotes
METRIC_KEYS = ["accuracy", "macro_f1", "f1_por_gas", "matriz_confusion",
               "n_train", "n_test", "train_batches", "test_batches"]

# Tabla de deriva: una fila por (estrategia, lote) ---
DRIFT_COLUMNS = ["estrategia", "lote", "accuracy", "macro_f1"]

# API
# Entrada: lista de N_FEATURES floats en el orden de FEATURE_COLUMNS
# Salida: dict con estas claves (probabilidades = None si el modelo no las ofrece)
API_OUTPUT_KEYS = ["gas", "gas_name", "probabilidades", "aviso_fuera_de_rango"]
