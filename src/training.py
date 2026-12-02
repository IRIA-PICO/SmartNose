"""Entrenamiento de modelos.

Responsable: Persona 2 (Lucía Díez).
Funciones públicas: crear_modelo(nombre, params), entrenar(datos, config),
    crear_modelo_regresion(nombre, params), entrenar_concentracion(datos, config),
    calcular_pesos(lotes), guardar_modelo(pipeline, ruta), cargar_modelo(ruta).
"""
from pathlib import Path

import joblib
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.contracts import MODEL_PATH, RANDOM_STATE
from src.evaluation import calcular_error, calcular_metricas
from src.preprocessing import crear_preprocesador, dividir_por_lotes, separar_xy


def crear_modelo(nombre, params):
    """Devuelve un modelo sin entrenar: "logreg", "rf" o "svm".

    params es un dict con los parámetros que se quieran cambiar, por ejemplo
    {"n_estimators": 200}. Con {} no se cambia ninguno.
    """
    if nombre == "logreg":
        modelo = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE) #mas iteraciones para que le de tiempo a converger
    elif nombre == "rf":
        modelo = RandomForestClassifier(random_state=RANDOM_STATE)
    elif nombre == "svm":
        modelo = SVC(random_state=RANDOM_STATE)
    else:
        raise ValueError(f"Modelo desconocido: {nombre}. Usa 'logreg', 'rf' o 'svm'")

    modelo.set_params(**params) #cambia los parametros del dict, si alguno no existe da error
    return modelo


def calcular_pesos(lotes):
    """Da más peso a las mediciones de lotes recientes.

    El peso es proporcional al número de lote y la media de los pesos es 1,
    para que en total pesen lo mismo que sin ponderar.
    """
    pesos = lotes / lotes.mean()
    return pesos


def entrenar(datos, config):
    """Recibe la tabla limpia y un dict de configuración.

    config tiene estas claves:
        "modelo": "logreg", "rf" o "svm"
        "params": dict con parámetros del modelo ({} para no cambiar ninguno)
        "lotes_train": lista de lotes para entrenar
        "lotes_test": lista de lotes para evaluar (posteriores a los de train)
    y estas opcionales:
        "ponderar_recientes": True para dar más peso a los lotes recientes
        "columnas": lista de features a usar (por ejemplo, los sensores elegidos)
        "pca": número de componentes de un PCA entre el preprocesado y el modelo
    Con "columnas" o "pca" el pipeline ya no recibe las 128 features, así que solo
    sirven para comparar: el modelo que usa la API se entrena sin ellas.

    Devuelve (pipeline, metricas): el Pipeline completo ya entrenado
    (preprocesado + modelo) y un dict con las claves de contracts.METRIC_KEYS.
    Si hay varios lotes de test, las métricas son de todos juntos (el macro-F1
    usa los gases que aparecen en ese conjunto).
    """
    train, test = dividir_por_lotes(datos, config["lotes_train"], config["lotes_test"]) #por lotes para no entrenar con el futuro

    columnas = config.get("columnas") #None usa las 128 features
    X_train, y_train = separar_xy(train, columnas) #features y codigo del gas
    X_test, y_test = separar_xy(test, columnas)

    modelo = crear_modelo(config["modelo"], config["params"])
    pasos = [("preproceso", crear_preprocesador())] #dentro del pipeline para que solo aprenda de train
    if config.get("pca"):
        pasos.append(("pca", PCA(n_components=config["pca"], random_state=RANDOM_STATE)))
    pasos.append(("modelo", modelo))
    pipeline = Pipeline(pasos)
    if config.get("ponderar_recientes", False):
        pesos = calcular_pesos(train["batch"])
        pipeline.fit(X_train, y_train, modelo__sample_weight=pesos) #modelo__ manda los pesos al paso "modelo"
    else:
        pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    metricas = calcular_metricas(y_test, y_pred)

    metricas["n_train"] = len(train) #claves del contrato que no pone calcular_metricas
    metricas["n_test"] = len(test)
    metricas["train_batches"] = sorted(train["batch"].unique().tolist())
    metricas["test_batches"] = sorted(test["batch"].unique().tolist())

    return pipeline, metricas


def crear_modelo_regresion(nombre, params):
    """Devuelve un modelo de regresión sin entrenar: "ridge" o "rf"."""
    if nombre == "ridge":
        modelo = Ridge() #regresion lineal con regularizacion, como punto de comparacion
    elif nombre == "rf":
        modelo = RandomForestRegressor(random_state=RANDOM_STATE)
    else:
        raise ValueError(f"Modelo desconocido: {nombre}. Usa 'ridge' o 'rf'")

    modelo.set_params(**params)
    return modelo


def entrenar_concentracion(datos, config):
    """Entrena un Pipeline que estima la concentración (ppmv) a partir de las 128 features.

    config tiene las mismas claves que en entrenar(), con "modelo" igual a
    "ridge" o "rf". El gas no se usa como entrada.

    Devuelve (pipeline, metricas) con mae, mae_referencia, n_train, n_test,
    train_batches y test_batches. mae_referencia es el error de predecir
    siempre la mediana de train: un modelo útil tiene que mejorarlo.
    """
    train, test = dividir_por_lotes(datos, config["lotes_train"], config["lotes_test"])

    X_train, _ = separar_xy(train) #aqui la y es la concentracion y no el gas
    X_test, _ = separar_xy(test)
    y_train = train["concentration"]
    y_test = test["concentration"]

    pipeline = Pipeline([
        ("preproceso", crear_preprocesador()),
        ("modelo", crear_modelo_regresion(config["modelo"], config["params"])),
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    prediccion_referencia = [y_train.median()] * len(y_test) #la misma mediana para todas las filas

    metricas = {
        "mae": calcular_error(y_test, y_pred),
        "mae_referencia": calcular_error(y_test, prediccion_referencia),
        "n_train": len(train),
        "n_test": len(test),
        "train_batches": sorted(train["batch"].unique().tolist()),
        "test_batches": sorted(test["batch"].unique().tolist()),
    }
    return pipeline, metricas


def guardar_modelo(pipeline, ruta=MODEL_PATH):
    """Guarda el Pipeline completo con joblib y devuelve la ruta."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True) #crea la carpeta si no existe
    joblib.dump(pipeline, ruta)
    return ruta


def cargar_modelo(ruta=MODEL_PATH):
    """Carga un Pipeline guardado. Solo se deben cargar archivos creados por el equipo."""
    pipeline = joblib.load(ruta)
    return pipeline
