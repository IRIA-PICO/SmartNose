"""Entrenamientos con caché y gráficos compartidos por Drift Monitor y Model Lab.

Responsable: Persona 3 (Iria).
Aquí no hay algoritmos: todo el entrenamiento y las métricas salen de src/ (Persona 2).
Este módulo solo guarda en caché los resultados y los dibuja.
"""
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components import theme as t
from components.datos import cargar_datos  # también deja importable el paquete src
from src.contracts import CLEAN_DATA_PATH, GAS_NAMES, ROOT_DIR
from src.drift_analysis import evolucion_concentracion, indicador_cambio, metricas_por_lote
from src.training import entrenar, entrenar_concentracion

MODELOS = {"svm": "SVM", "logreg": "Regresión logística", "rf": "Random Forest"}
# Lo que tardaron las 4 estrategias (lotes 1-3 de partida) en un portátil: sirve de orientación
DURACION_DERIVA = {"svm": "alrededor de medio minuto", "rf": "dos o tres minutos",
                   "logreg": "varios minutos (en la prueba, unos 8)"}
CODIGOS_GAS = sorted(GAS_NAMES)  # orden de filas y columnas de la matriz de confusión
NOMBRES_POR_CODIGO = [GAS_NAMES[c] for c in CODIGOS_GAS]


def version_datos():
    """Cambia si se regeneran los datos o se edita src/: así la caché no se queda antigua."""
    archivos = [CLEAN_DATA_PATH, *(ROOT_DIR / "src").glob("*.py")]
    return max(archivo.stat().st_mtime for archivo in archivos)


def decimal(valor, cifras=3):
    """Número con coma decimal: 0.8734 -> "0,873"."""
    return f"{valor:.{cifras}f}".replace(".", ",")


def miles(numero):
    return f"{int(numero):,}".replace(",", ".")


def lista_lotes(lotes):
    """[1, 2, 3] -> "1–3"; [1, 3] -> "1, 3"."""
    lotes = sorted(int(b) for b in lotes)
    if len(lotes) > 2 and lotes == list(range(lotes[0], lotes[-1] + 1)):
        return f"{lotes[0]}–{lotes[-1]}"
    return ", ".join(map(str, lotes))


# --- Cálculos con caché ------------------------------------------------------
# persist="disk": los resultados de la deriva sobreviven aunque se cierre la app
@st.cache_data(show_spinner=False, persist="disk")
def resultados_estrategia(modelo, params, lotes_train, lotes_test, estrategia, version):
    """Métricas completas de cada lote con una estrategia, y los segundos que ha tardado.

    Usa metricas_por_lote (la base de evolucion_por_lote y f1_gases_por_lote), así con un
    solo entrenamiento salen la evolución, el F1 por gas y las matrices de confusión.
    """
    config = {"modelo": modelo, "params": params,
              "lotes_train": list(lotes_train), "lotes_test": list(lotes_test)}
    inicio = time.perf_counter()
    resultados = metricas_por_lote(cargar_datos(), config, estrategia)
    return resultados, time.perf_counter() - inicio


@st.cache_data(show_spinner="Calculando el indicador de cambio...", max_entries=10)
def cambio_de_distribucion(lotes_train, lotes_test, version):
    return indicador_cambio(cargar_datos(), list(lotes_train), list(lotes_test))


@st.cache_data(show_spinner="Estimando la concentración lote a lote...", persist="disk")
def deriva_concentracion(lotes_train, lotes_test, version):
    config = {"modelo": "rf", "params": {},
              "lotes_train": list(lotes_train), "lotes_test": list(lotes_test)}
    return evolucion_concentracion(cargar_datos(), config)


@st.cache_resource(show_spinner=False, max_entries=20)
def clasificador(config, version):
    """(pipeline, métricas, segundos) de un clasificador de gas."""
    inicio = time.perf_counter()
    pipeline, metricas = entrenar(cargar_datos(), config)
    return pipeline, metricas, time.perf_counter() - inicio


@st.cache_resource(show_spinner=False, max_entries=10)
def regresor(config, version):
    """(pipeline, métricas, segundos) de un estimador de concentración."""
    inicio = time.perf_counter()
    pipeline, metricas = entrenar_concentracion(cargar_datos(), config)
    return pipeline, metricas, time.perf_counter() - inicio


# --- Gráficos compartidos ----------------------------------------------------
def fig_matriz_confusion(matriz, en_porcentaje=True, titulo="Matriz de confusión"):
    """matriz es la 6×6 de calcular_metricas (códigos 1-6, filas = gas real)."""
    matriz = np.array(matriz, dtype=float)
    totales = matriz.sum(axis=1, keepdims=True)
    porcentajes = np.divide(matriz, totales, out=np.zeros_like(matriz), where=totales > 0) * 100
    texto = []
    for i in range(len(matriz)):
        if totales[i, 0] == 0:
            texto.append(["·"] * len(matriz))
        elif en_porcentaje:
            texto.append([f"{v:.0f}%" if v >= 0.5 else "" for v in porcentajes[i]])
        else:
            texto.append([f"{int(v)}" if v else "" for v in matriz[i]])
    filas = [f"{g} (ausente)" if totales[i, 0] == 0 else g for i, g in enumerate(NOMBRES_POR_CODIGO)]
    fig = go.Figure(go.Heatmap(
        z=porcentajes, x=NOMBRES_POR_CODIGO, y=filas, text=texto, texttemplate="%{text}",
        textfont=dict(color=t.TEXTO), customdata=matriz, colorscale=t.ESCALA_CIAN_TEXTO, zmin=0, zmax=100, xgap=3, ygap=3,
        colorbar=dict(title="% fila", thickness=10),
        hovertemplate="Real: %{y}<br>Predicho: %{x}<br>%{customdata:.0f} mediciones "
                      "(%{z:.1f}% de la fila)<extra></extra>",
    ))
    fig.update_layout(title=titulo, xaxis=dict(title="Gas predicho", showgrid=False),
                      yaxis=dict(title="Gas real", autorange="reversed", showgrid=False))
    return fig


def veces(numero):
    return "1 vez" if numero == 1 else f"{numero} veces"


def confusiones_principales(matriz, n=3):
    """Las n confusiones más frecuentes: [(real, predicho, cuántas, % del gas real)]."""
    matriz = np.array(matriz)
    errores = []
    for i, fila in enumerate(matriz):
        for j, cuantas in enumerate(fila):
            if i != j and cuantas > 0:
                errores.append((NOMBRES_POR_CODIGO[i], NOMBRES_POR_CODIGO[j], int(cuantas),
                                cuantas / fila.sum() * 100))
    return sorted(errores, key=lambda e: e[2], reverse=True)[:n]


def fig_f1_por_gas(f1_por_gas, titulo="F1 de cada gas"):
    """Barras horizontales con el F1 de cada gas (los ausentes se indican, no valen 0)."""
    valores = {GAS_NAMES[int(c)]: v for c, v in f1_por_gas.items()}
    gases = t.ORDEN_GASES
    fig = go.Figure(go.Bar(
        y=gases, x=[valores.get(g, 0) for g in gases], orientation="h",
        marker=dict(color=[t.COLORES_GAS[g] for g in gases], cornerradius=4),
        text=[decimal(valores[g], 2) if g in valores else "ausente en test" for g in gases],
        textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{text}<extra></extra>",
    ))
    fig.update_layout(title=titulo, showlegend=False, bargap=0.35,
                      xaxis=dict(range=[0, 1.2], title="F1"), yaxis=dict(autorange="reversed"))
    return fig


def tabla_f1_por_gas(resultados):
    """DataFrame gas × lote con el F1 (NaN si el gas no está en ese lote)."""
    filas = {lote: {GAS_NAMES[c]: m["f1_por_gas"].get(c, np.nan) for c in CODIGOS_GAS}
             for lote, m in resultados.items()}
    return pd.DataFrame(filas)[sorted(filas)].reindex(t.ORDEN_GASES)
