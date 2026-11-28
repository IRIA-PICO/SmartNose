"""Análisis de la deriva temporal.

Responsable: Persona 2 (Lucía Díez).
Funciones públicas: evolucion_por_lote(datos, config),
    f1_gases_por_lote(datos, config, estrategia),
    indicador_cambio(datos, lotes_train, lotes_test),
    evolucion_concentracion(datos, config).
"""
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.contracts import DRIFT_COLUMNS, GAS_NAMES, RANDOM_STATE
from src.evaluation import calcular_error, calcular_metricas
from src.preprocessing import crear_preprocesador, dividir_por_lotes, separar_xy
from src.training import entrenar, entrenar_concentracion

N_LOTES_RECIENTES = 3 #los mismos que el train inicial
PROPORCION_ANOMALIAS = 0.05 #parte de train que se marca como rara


def lotes_anteriores(datos, lotes_train, lote):
    """Devuelve lotes_train más los lotes intermedios anteriores al lote evaluado."""
    anteriores = sorted(lotes_train) #es una copia, no cambia el config original
    for otro_lote in sorted(datos["batch"].unique().tolist()):
        if otro_lote > max(lotes_train) and otro_lote < lote:
            anteriores.append(otro_lote)
    return anteriores


def metricas_por_lote(datos, config, estrategia):
    """Devuelve un dict {lote: metricas} para una estrategia."""
    lotes_train = config["lotes_train"]
    lotes_test = sorted(config["lotes_test"])
    resultados = {}

    if estrategia == "fijo":
        pipeline, _ = entrenar(datos, config) #se entrena una sola vez
        for lote in lotes_test:
            X, y = separar_xy(datos[datos["batch"] == lote])
            resultados[lote] = calcular_metricas(y, pipeline.predict(X))

    elif estrategia in ["reentrenado", "reciente", "ponderado"]:
        for lote in lotes_test:
            lotes = lotes_anteriores(datos, lotes_train, lote)
            if estrategia == "reciente":
                lotes = lotes[-N_LOTES_RECIENTES:] #solo los ultimos
            config_lote = {
                "modelo": config["modelo"],
                "params": config["params"],
                "lotes_train": lotes,
                "lotes_test": [lote],
                "ponderar_recientes": estrategia == "ponderado",
            }
            _, resultados[lote] = entrenar(datos, config_lote)

    else:
        raise ValueError(f"Estrategia desconocida: {estrategia}")

    return resultados


def evolucion_por_lote(datos, config):
    """Devuelve una tabla (DataFrame) con las columnas de contracts.DRIFT_COLUMNS.

    config es el mismo dict que en entrenar(). Opcionalmente puede llevar
    "estrategias", una lista; si no, se usan "fijo" y "reentrenado".
        "fijo": se entrena una vez con lotes_train y se evalúa lote a lote.
        "reentrenado": antes de cada lote se entrena con lotes_train y todos
        los lotes intermedios anteriores.
        "reciente": igual, pero solo con los 3 últimos de esos lotes.
        "ponderado": como "reentrenado", dando más peso a los lotes recientes.
    Al reentrenar se supone que ya se conoce el gas real de los lotes anteriores.
    El macro-F1 de cada lote usa solo los gases presentes en ese lote.
    """
    estrategias = config.get("estrategias", ["fijo", "reentrenado"])
    filas = []
    for estrategia in estrategias:
        resultados = metricas_por_lote(datos, config, estrategia)
        for lote in resultados:
            metricas = resultados[lote]
            fila = [estrategia, lote, metricas["accuracy"], metricas["macro_f1"]]
            filas.append(fila)

    tabla = pd.DataFrame(filas, columns=DRIFT_COLUMNS)
    return tabla


def f1_gases_por_lote(datos, config, estrategia):
    """Tabla con el F1 de cada gas (columnas) en cada lote (filas).

    Si un gas no está en un lote, su casilla queda vacía (NaN).
    """
    resultados = metricas_por_lote(datos, config, estrategia)
    filas = []
    for lote in resultados:
        fila = {"lote": lote}
        for gas in sorted(GAS_NAMES):
            fila[gas] = resultados[lote]["f1_por_gas"].get(gas) #None si el gas no esta
        filas.append(fila)

    tabla = pd.DataFrame(filas).set_index("lote")
    return tabla.astype(float)


def indicador_cambio(datos, lotes_train, lotes_test):
    """Porcentaje de mediciones de cada lote que se salen de lo visto en train.

    Se ajusta un IsolationForest (detección de anomalías) con los lotes de train,
    con el mismo preprocesado que los modelos. No usa el gas real. En train se
    marca como anómalo alrededor del 5% por construcción.
    """
    train, test = dividir_por_lotes(datos, lotes_train, lotes_test)
    X_train, _ = separar_xy(train)

    preprocesador = crear_preprocesador()
    Z_train = preprocesador.fit_transform(X_train)
    detector = IsolationForest(contamination=PROPORCION_ANOMALIAS, random_state=RANDOM_STATE)
    detector.fit(Z_train)

    filas = []
    for lote in sorted(lotes_test):
        X, _ = separar_xy(test[test["batch"] == lote])
        marcas = detector.predict(preprocesador.transform(X)) #-1 es anomalia y 1 normal
        porcentaje = (marcas == -1).mean() * 100
        filas.append([lote, float(porcentaje)])

    return pd.DataFrame(filas, columns=["lote", "porcentaje_anomalias"])


def evolucion_concentracion(datos, config):
    """Error de la estimación de concentración lote a lote, fijo y reentrenado.

    config es el de entrenar_concentracion(). Devuelve un DataFrame con
    estrategia, lote, mae y mae_referencia.
    """
    lotes_test = sorted(config["lotes_test"])
    filas = []

    pipeline_fijo, _ = entrenar_concentracion(datos, config) #se entrena una sola vez
    train = datos[datos["batch"].isin(config["lotes_train"])]
    mediana_train = train["concentration"].median()

    for lote in lotes_test:
        datos_lote = datos[datos["batch"] == lote]
        X, _ = separar_xy(datos_lote)
        y_real = datos_lote["concentration"]
        mae = calcular_error(y_real, pipeline_fijo.predict(X))
        mae_referencia = calcular_error(y_real, [mediana_train] * len(y_real))
        filas.append(["fijo", lote, mae, mae_referencia])

    for lote in lotes_test:
        config_lote = {
            "modelo": config["modelo"],
            "params": config["params"],
            "lotes_train": lotes_anteriores(datos, config["lotes_train"], lote),
            "lotes_test": [lote],
        }
        _, metricas = entrenar_concentracion(datos, config_lote)
        filas.append(["reentrenado", lote, metricas["mae"], metricas["mae_referencia"]])

    return pd.DataFrame(filas, columns=["estrategia", "lote", "mae", "mae_referencia"])
