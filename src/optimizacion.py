"""Ajuste de parámetros, curvas ROC, reducción de dimensión y umbral de confianza.

Responsable: Persona 2 (Lucía Díez).
Funciones públicas: buscar_hiperparametros(datos, modelo, rejilla, pliegues), mejores_parametros(tabla, rejilla),
    comparar_reducciones(datos, modelo, params, pliegues, lotes_train, lotes_test, sensores, componentes),
    puntuaciones(pipeline, X), curvas_roc(pipeline, X, y),
    elegir_umbral(confianza, aciertos, umbrales, objetivo), confianza_por_lote(datos, config, umbral).
"""
import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve
from sklearn.preprocessing import label_binarize

from src import exploratory_analysis as ea
from src.preprocessing import separar_xy, seleccionar_sensores
from src.training import entrenar


def f1_medio_en_pliegues(datos, config, pliegues):
    """Macro-F1 medio de entrenar(config) en cada pliegue (lotes_train, lotes_validacion)."""
    valores = []
    for lotes_train, lotes_validacion in pliegues:
        config_pliegue = dict(config) #copia para no cambiar el config original
        config_pliegue["lotes_train"] = lotes_train
        config_pliegue["lotes_test"] = lotes_validacion
        _, metricas = entrenar(datos, config_pliegue)
        valores.append(metricas["macro_f1"])
    return valores


def buscar_hiperparametros(datos, modelo, rejilla, pliegues):
    """Prueba todas las combinaciones de la rejilla y las ordena por F1 macro de validación.

    rejilla es un dict {parametro: lista de valores}. pliegues es una lista de
    (lotes_train, lotes_validacion) donde la validación es siempre posterior al
    train, así que no se entrena con el futuro y no se toca el lote de test.
    Devuelve un DataFrame con los parámetros, f1_validacion (la media de los
    pliegues) y el F1 de cada pliegue, de mejor a peor.
    """
    nombres = list(rejilla)
    filas = []
    for valores in itertools.product(*rejilla.values()): #todas las combinaciones
        params = dict(zip(nombres, valores))
        config = {"modelo": modelo, "params": params}
        f1_pliegues = f1_medio_en_pliegues(datos, config, pliegues)

        fila = dict(params)
        fila["f1_validacion"] = float(np.mean(f1_pliegues))
        for numero in range(len(f1_pliegues)):
            fila[f"f1_pliegue_{numero + 1}"] = float(f1_pliegues[numero])
        filas.append(fila)

    tabla = pd.DataFrame(filas)
    return tabla.sort_values("f1_validacion", ascending=False).reset_index(drop=True)


def mejores_parametros(tabla, rejilla):
    """Los parámetros de la primera fila de buscar_hiperparametros() como dict.

    Se coge el valor de la rejilla igual al de la tabla, porque pandas convierte
    los enteros en decimales al leer una fila y un parámetro como max_depth=10.0 da error.
    """
    primera = tabla.iloc[0]
    params = {}
    for nombre in rejilla:
        for valor in rejilla[nombre]:
            if valor == primera[nombre]:
                params[nombre] = valor
    return params


def comparar_reducciones(datos, modelo, params, pliegues, lotes_train, lotes_test, sensores, componentes):
    """Compara usar todos los sensores con usar menos, y con o sin PCA.

    sensores es una lista con el número de sensores a conservar (16 es todos) y
    componentes una lista de componentes del PCA (None es sin PCA). El ranking de
    sensores se calcula solo con los lotes de train de cada caso. Devuelve una
    fila por combinación con el F1 macro de validación y el del lote de test.
    """
    filas = []
    for n_sensores in sensores:
        for n_componentes in componentes:
            config = {"modelo": modelo, "params": params, "pca": n_componentes}

            f1_pliegues = []
            for lotes_pliegue, lotes_validacion in pliegues:
                config["columnas"] = columnas_mejores(datos, lotes_pliegue, n_sensores)
                f1_pliegues.append(f1_medio_en_pliegues(datos, config, [(lotes_pliegue, lotes_validacion)])[0])

            config["columnas"] = columnas_mejores(datos, lotes_train, n_sensores)
            config["lotes_train"] = lotes_train
            config["lotes_test"] = lotes_test
            _, metricas = entrenar(datos, config)

            filas.append([n_sensores, n_componentes, float(np.mean(f1_pliegues)), metricas["macro_f1"]])

    columnas = ["sensores", "componentes_pca", "f1_validacion", "f1_test"]
    return pd.DataFrame(filas, columns=columnas)


def columnas_mejores(datos, lotes_train, n_sensores):
    """Columnas de los n sensores mejor puntuados, con un ranking que solo mira los lotes de train."""
    train = datos[datos["batch"].isin(lotes_train)]
    ranking = ea.importancia_sensores(train, metodo="anova")
    return seleccionar_sensores(ranking, n_sensores)


def puntuaciones(pipeline, X):
    """Puntuación de cada gas para cada fila: decision_function si el modelo la tiene (SVM, regresión
    logística) y si no las probabilidades (Random Forest). Las columnas siguen el orden de pipeline.classes_."""
    if hasattr(pipeline, "decision_function"):
        return pipeline.decision_function(X)
    return pipeline.predict_proba(X)


def curvas_roc(pipeline, X, y):
    """Curva ROC de cada gas contra el resto (uno contra todos).

    Devuelve un dict {codigo_gas: (fpr, tpr, auc)} solo con los gases que están
    en y. Un gas que no está no tiene ejemplos positivos y no se puede dibujar.
    """
    clases = list(pipeline.classes_)
    puntos = puntuaciones(pipeline, X)
    gases_presentes = sorted(np.unique(y).tolist())
    reales = label_binarize(y, classes=clases) #una columna de 0 y 1 por gas

    curvas = {}
    for gas in gases_presentes:
        columna = clases.index(gas)
        fpr, tpr, _ = roc_curve(reales[:, columna], puntos[:, columna])
        curvas[gas] = (fpr, tpr, float(auc(fpr, tpr)))
    return curvas


def elegir_umbral(confianza, aciertos, umbrales, objetivo):
    """El umbral más bajo con el que las mediciones aceptadas llegan al objetivo de accuracy.

    confianza es la probabilidad del gas predicho y aciertos si ese gas era el
    correcto. Se usa con datos de validación, nunca con los de test. Si ningún
    umbral llega al objetivo devuelve el más alto.
    """
    confianza = np.asarray(confianza)
    aciertos = np.asarray(aciertos)
    for umbral in sorted(umbrales):
        aceptadas = confianza >= umbral
        if aceptadas.any() and aciertos[aceptadas].mean() >= objetivo:
            return float(umbral)
    return float(max(umbrales))


def confianza_por_lote(datos, config, umbral):
    """Con el modelo fijo, qué parte de cada lote supera el umbral de confianza.

    config es el de entrenar() (con "probability": True en params del SVM).
    Devuelve una fila por lote de test con el porcentaje aceptado, la accuracy de
    todas las mediciones y la de las aceptadas.
    """
    pipeline, _ = entrenar(datos, config)
    filas = []
    for lote in sorted(config["lotes_test"]):
        X, y = separar_xy(datos[datos["batch"] == lote])
        confianza = pipeline.predict_proba(X).max(axis=1)
        aciertos = pipeline.predict(X) == y
        aceptadas = confianza >= umbral
        filas.append([lote, float(aceptadas.mean() * 100), float(aciertos.mean()),
                      float(aciertos[aceptadas].mean()) if aceptadas.any() else np.nan])

    columnas = ["lote", "porcentaje_aceptado", "accuracy_todas", "accuracy_aceptadas"]
    return pd.DataFrame(filas, columns=columnas)
