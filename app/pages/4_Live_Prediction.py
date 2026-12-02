"""Live Prediction: envía una medición (o un CSV) a la API de BentoML y muestra el gas predicho.

Responsable: Persona 4 (Ane).
Funciones públicas: ninguna (es una página de Streamlit).

Estructura de la página:
  1. Barra lateral: indicador de si la API está encendida
  2. Pestaña "Una medición": elegir una medición real del dataset, enviarla y ver el resultado
  3. Pestaña "Subir CSV": predecir muchas mediciones de golpe
  4. Pestaña "Cómo funciona": qué se envía a la API y qué devuelve
La página no calcula nada de IA: todo pasa por src/api_client.py, que habla con la API.
"""

#* Plantilla de la APP (se ejecuta en localhost:8501) -> apartado de "Live Prediction" de la app de Streamlit.
#* - No calcula nada de IA (no contiene el modelo): solo pide cosas a tu API a través de api_client y enseña lo que vuelve.
# Abrir la app: run app/Home.py mientras runa la API (bentoml serve api.service:SmartNoseAPI)

import pandas as pd
import plotly.express as px
import streamlit as st

from components import theme as t
from components.datos import N_SENSORES, cargar_datos, columna
from components.ui import cabecera, configurar_pagina, etiqueta, fila_kpis, grafico, nota
from src.api_client import ErrorAPI, ErrorConexion, api_disponible, predecir, predecir_tabla
from src.contracts import API_URL, FEATURE_COLUMNS, GAS_NAMES

# Para no tener la página esperando minutos, solo se predicen las primeras filas de un CSV
MAX_FILAS_CSV = 1000
# Los lotes con los que se entrenó el modelo final: acertar en ellos no demuestra nada
LOTES_ENTRENAMIENTO = range(1, 10)

configurar_pagina("Live Prediction")
datos = cargar_datos()
api_encendida = api_disponible()

with st.sidebar:
    etiqueta("Estado de la API")
    if api_encendida:
        st.success(f"Conectada en {API_URL}")
    else:
        st.error("API apagada")
        st.caption("Arráncala en otra terminal:")
        st.code("bentoml serve api.service:SmartNoseAPI", language="powershell")
        st.caption(f"La app la busca en {API_URL} (se cambia en src/contracts.py).")
    st.button("Comprobar de nuevo")  # cualquier botón vuelve a ejecutar la página

cabecera("04 - Predicción", "Predicción <em>BentoML</em>",
         "Elige una medición del dataset o sube un CSV, envíala a la API y mira el gas predicho.")

if not api_encendida:
    st.warning("La API no responde, así que de momento no se pueden hacer predicciones. "
               "Mira la barra lateral para ver cómo arrancarla.")

st.html('<div style="height:.6rem"></div>')


def color_del_gas(nombre):
    """Color del gas en el tema de la app (gris si no se conoce)."""
    return t.COLORES_GAS.get(nombre, t.TEXTO_APAGADO)


def mostrar_resultado(resultado, gas_real, lote, valores):
    """Pinta el resultado de una predicción: indicadores, avisos y detalle técnico."""
    predicho = resultado["gas_name"]
    acierto = predicho == gas_real
    fila_kpis([
        {"valor": predicho, "etiqueta": "gas predicho", "detalle": "lo que dice el modelo",
         "color": color_del_gas(predicho)},
        {"valor": gas_real, "etiqueta": "gas real", "detalle": "el que había en la medición",
         "color": color_del_gas(gas_real)},
        {"valor": "Acierto" if acierto else "Fallo", "etiqueta": "resultado",
         "detalle": "predicho igual que el real" if acierto else "predicho distinto del real",
         "color": t.VERDE if acierto else t.NARANJA},
    ])
    st.html('<div style="height:.8rem"></div>')

    if resultado["aviso_fuera_de_rango"]:
        nota("Algún valor de esta medición se sale del rango que el modelo vio al entrenar. "
             "Es una medición <b>poco habitual</b>. Esto no quiere decir que el modelo vaya a fallar, "
             "solo que conviene mirar la respuesta con más cuidado.",
             titulo="Aviso de rango", color=t.NARANJA)
    elif resultado["aviso_fuera_de_rango"] is False:
        nota("Todos los valores están dentro del rango que el modelo vio al entrenar.",
             titulo="Aviso de rango", color=t.CIAN)

    if lote in LOTES_ENTRENAMIENTO:
        nota(f"Esta medición es del lote {lote}, que el modelo <b>ya conoce</b> porque se entrenó con los "
             "lotes 1 a 9. Acertar aquí no demuestra mucho. Prueba con el <b>lote 10</b>, que no ha visto, "
             "y verás que falla más: es el efecto de la deriva.",
             titulo="Ojo con esta prueba", color=t.NARANJA)

    sensores = [f"S{s:02d}" for s in range(1, N_SENSORES + 1)]
    delta_r = [valores[FEATURE_COLUMNS.index(columna(s, 1))] for s in range(1, N_SENSORES + 1)]
    figura = px.bar(x=sensores, y=delta_r, title="Lo que midió cada sensor (ΔR estacionario)",
                    color_discrete_sequence=[color_del_gas(predicho)])
    figura.update_layout(xaxis_title="Sensor", yaxis_title="ΔR")
    grafico(figura, alto=320)

    with st.expander("Ver qué se ha enviado a la API y qué ha devuelto"):
        st.caption("Se envían 128 números (aquí solo se ven los 5 primeros) y la API devuelve 4 datos.")
        st.json({"features": [round(v, 4) for v in valores[:5]] + ["... hasta 128 valores"]})
        st.json(resultado)


# Las pestañas se declaran todas aquí: "with" las rellena después
pestana_una, pestana_csv, pestana_info = st.tabs(["Una medición", "Subir CSV", "Cómo funciona"])

# ---------- Una medición ----------
with pestana_una:
    izquierda, derecha = st.columns([2, 3], gap="large")

    with izquierda:
        st.markdown("**1. Elige una medición del dataset**")
        lote = st.selectbox("Lote", list(range(1, 11)), index=9,
                            help="El modelo se entrenó con los lotes 1 a 9. El 10 no lo ha visto nunca.")
        gases_del_lote = [g for g in t.ORDEN_GASES if ((datos["batch"] == lote) & (datos["gas_name"] == g)).any()]
        gas_real = st.selectbox("Gas de la medición", gases_del_lote,
                                help="Es el gas real. Se usa solo para comparar con lo que predice el modelo.")
        candidatas = datos[(datos["batch"] == lote) & (datos["gas_name"] == gas_real)].reset_index(drop=True)
        numero = st.number_input(f"Medición número (hay {len(candidatas)})", 1, len(candidatas), 1)
        enviar = st.button("Enviar a la API", type="primary", disabled=not api_encendida)

    with derecha:
        if enviar:
            valores = candidatas.loc[numero - 1, FEATURE_COLUMNS].astype(float).tolist()
            try:
                with st.spinner("Esperando a la API..."):
                    resultado = predecir(valores)
            except ErrorAPI as error:
                st.error(str(error))
            else:
                mostrar_resultado(resultado, gas_real, lote, valores)
        else:
            nota("Elige un lote, un gas y una medición, y pulsa <b>Enviar a la API</b>. "
                 "La medición viaja a la API de BentoML, el modelo la clasifica y aquí aparece su respuesta.",
                 titulo="Cómo se usa")

# ---------- Subir CSV ----------
with pestana_csv:
    st.markdown("**Predice muchas mediciones de golpe**")
    st.caption(f"El CSV debe tener las 128 columnas feature_1 … feature_128 (una medición por fila). "
               f"Si además trae una columna gas_name con el gas real, se calcula el acierto. "
               f"Se predicen como máximo las primeras {MAX_FILAS_CSV} filas.")

    ejemplo = datos[datos["batch"] == 10].sample(20, random_state=0)[["gas_name"] + FEATURE_COLUMNS]
    st.download_button("Descargar un CSV de ejemplo (20 mediciones del lote 10)",
                       ejemplo.to_csv(index=False).encode("utf-8"), file_name="ejemplo_smartnose.csv",
                       mime="text/csv")

    archivo = st.file_uploader("Sube tu CSV", type="csv")
    if archivo is not None:
        try:
            tabla = pd.read_csv(archivo, sep=None, engine="python")  # adivina si separa con coma o punto y coma
        except Exception:
            st.error("No he podido leer el archivo. Comprueba que es un CSV válido.")
            tabla = None

        if tabla is not None:
            if len(tabla) > MAX_FILAS_CSV:
                st.warning(f"El CSV tiene {len(tabla)} filas. Solo se predicen las primeras {MAX_FILAS_CSV}.")
                tabla = tabla.head(MAX_FILAS_CSV)
            st.caption(f"Archivo leído: {len(tabla)} filas.")

            if st.button("Predecir todo el CSV", type="primary", disabled=not api_encendida):
                try:
                    with st.spinner("Enviando las mediciones a la API..."):
                        predicciones = predecir_tabla(tabla)
                except ErrorConexion as error:
                    st.error(str(error))
                except ErrorAPI as error:
                    st.error(str(error))
                else:
                    resultados = predicciones.copy()
                    if "gas_name" in tabla.columns:
                        resultados.insert(0, "gas_real", tabla["gas_name"])

                    correctas = resultados["error"].isna()
                    tarjetas = [
                        {"valor": len(resultados), "etiqueta": "filas", "color": t.CIAN},
                        {"valor": int(resultados["aviso_fuera_de_rango"].fillna(False).astype(bool).sum()),
                         "etiqueta": "con aviso de rango", "detalle": "mediciones poco habituales",
                         "color": t.NARANJA},
                        {"valor": int((~correctas).sum()), "etiqueta": "con error",
                         "detalle": "filas que la API no ha podido predecir", "color": t.COLORES_GAS["Etanol"]},
                    ]
                    if "gas_real" in resultados.columns and correctas.any():
                        porcentaje = (resultados.loc[correctas, "gas_real"]
                                      == resultados.loc[correctas, "gas_name"]).mean()
                        tarjetas.append({"valor": f"{porcentaje:.0%}", "etiqueta": "aciertos",
                                         "detalle": "sobre las filas sin error", "color": t.VERDE})
                    fila_kpis(tarjetas)
                    st.html('<div style="height:.8rem"></div>')

                    cuenta = resultados["gas_name"].value_counts().reindex(t.ORDEN_GASES).dropna().reset_index()
                    cuenta.columns = ["gas_name", "mediciones"]
                    if not cuenta.empty:
                        figura = px.bar(cuenta, x="gas_name", y="mediciones", color="gas_name",
                                        color_discrete_map=t.COLORES_GAS, title="Gases predichos")
                        figura.update_layout(showlegend=False, xaxis_title=None, yaxis_title="Nº de mediciones")
                        grafico(figura, alto=320)

                    st.dataframe(resultados, width="stretch")
                    st.download_button("Descargar resultados (CSV)",
                                       resultados.to_csv().encode("utf-8"),
                                       file_name="predicciones_smartnose.csv", mime="text/csv")

# ---------- Cómo funciona ----------
with pestana_info:
    nota("La app (Streamlit) <b>no contiene el modelo</b>. Cuando pulsas el botón, envía las 128 variables de la "
         "medición a un servicio aparte, la <b>API de BentoML</b>. La API comprueba que los datos son correctos, "
         "los pasa por el modelo y devuelve la respuesta. Así se puede cambiar el modelo sin tocar la app.",
         titulo="El flujo")
    izquierda, derecha = st.columns(2, gap="large")
    with izquierda:
        st.markdown("**Qué se envía** (petición `POST /predict`)")
        st.code('{"features": [128 números en orden: feature_1 ... feature_128]}', language="json")
    with derecha:
        st.markdown("**Qué devuelve la API**")
        st.code('{\n  "gas": 1,\n  "gas_name": "Acetona",\n  "probabilidades": null,\n'
                '  "aviso_fuera_de_rango": false\n}', language="json")
    nota("<b>gas</b> y <b>gas_name</b>: el código del gas y su nombre. "
         "<b>probabilidades</b>: va vacío porque el SVM final no las calcula. "
         "<b>aviso_fuera_de_rango</b>: es <i>true</i> si algún valor se sale del rango que había "
         "en los lotes de entrenamiento (1 a 9). Indica una medición poco habitual, "
         "<b>no</b> es una alarma de que el modelo esté fallando.",
         titulo="Qué significa cada campo")
    st.caption("Gases que reconoce el modelo: " + ", ".join(f"{c} = {n}" for c, n in GAS_NAMES.items()))