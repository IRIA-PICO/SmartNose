"""Entrena el modelo final y lo guarda para la API (BentoML) y para el notebook y la app (joblib).

Responsable: Persona 2 (Lucía Díez) y Persona 4 (Ane).
Funciones públicas: calcular_rangos(datos, lotes), guardar_en_bentoml(pipeline, metricas, rangos), main().
Uso: python scripts/train_final_model.py   (hace falta antes la tabla limpia, ver README)

Qué guarda en BentoML, todo junto y con una versión propia:
    - el Pipeline completo (log firmada + StandardScaler + SVM),
    - el mínimo y el máximo de cada variable en los lotes de entrenamiento (para el aviso de rango),
    - los metadatos: configuración, lotes y resultado en el lote 10.
Así la API no necesita la tabla de datos para arrancar y siempre usa los rangos del mismo
entrenamiento que el modelo.
"""
import sys
from pathlib import Path

import bentoml
import pandas as pd
import sklearn

# Para poder importar src al ejecutar el script directamente (python scripts/...)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.contracts import BENTO_MODEL_NAME, CLEAN_DATA_PATH, FEATURE_COLUMNS, MODELO_FINAL  # noqa: E402
from src.training import entrenar, guardar_modelo  # noqa: E402


def calcular_rangos(datos, lotes):
    """Mínimo y máximo de cada una de las 128 variables en esos lotes, como listas de floats."""
    valores = datos[datos["batch"].isin(lotes)][FEATURE_COLUMNS]
    return {"minimos": valores.min().tolist(), "maximos": valores.max().tolist()}


def guardar_en_bentoml(pipeline, metricas, rangos, config=MODELO_FINAL):
    """Guarda el modelo en el almacén de BentoML con sus rangos y metadatos. Devuelve la etiqueta."""
    metadatos = {
        "modelo": config["modelo"],
        "params": config["params"],
        "lotes_train": config["lotes_train"],
        "lotes_test": config["lotes_test"],
        "accuracy_test": round(metricas["accuracy"], 4),
        "macro_f1_test": round(metricas["macro_f1"], 4),
        "n_train": metricas["n_train"],
        "version_sklearn": sklearn.__version__,
    }
    modelo = bentoml.sklearn.save_model(
        BENTO_MODEL_NAME,
        pipeline,
        labels={"proyecto": "smartnose"},
        custom_objects={"rangos": rangos},
        metadata=metadatos,
    )
    return modelo.tag


def main():
    if not CLEAN_DATA_PATH.exists():
        raise SystemExit(f"No existe {CLEAN_DATA_PATH}. Genera antes la tabla limpia (ver README).")
    datos = pd.read_parquet(CLEAN_DATA_PATH)

    print(f"Entrenando {MODELO_FINAL['modelo']} {MODELO_FINAL['params']} con los lotes "
          f"{MODELO_FINAL['lotes_train']} y evaluando en {MODELO_FINAL['lotes_test']}...")
    pipeline, metricas = entrenar(datos, MODELO_FINAL)
    print(f"Lote 10: accuracy {metricas['accuracy']:.3f} y F1 macro {metricas['macro_f1']:.3f}")

    rangos = calcular_rangos(datos, MODELO_FINAL["lotes_train"])
    etiqueta = guardar_en_bentoml(pipeline, metricas, rangos)
    print(f"Guardado en BentoML como {etiqueta} (se ve con: bentoml models list)")

    ruta = guardar_modelo(pipeline)  # copia en joblib para el notebook y la app
    print(f"Copia en joblib: {ruta}")


if __name__ == "__main__":
    main()
