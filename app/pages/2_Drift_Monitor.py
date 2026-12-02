"""Drift Monitor: ¿cuándo deja de ser fiable el modelo y compensa reentrenarlo?

Responsable: Persona 3 (Iria).
Funciones públicas: ninguna (es una página de Streamlit).
Los cálculos son de src/drift_analysis.py (Persona 2), con caché en components/modelos.py.

Estructura:
  1. Barra lateral: modelo, lotes de partida, estrategias, métrica y umbral
  2. KPIs y semáforo de fiabilidad lote a lote
  3. Veredicto: la conclusión y qué decidir
  4. Vistas: evolución, gases, lote a lote, coste, detector de cambio y concentración
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from components import theme as t
from components.datos import cargar_datos
from components.modelos import (DURACION_DERIVA, MODELOS, cambio_de_distribucion, confusiones_principales, decimal,
                                deriva_concentracion, fig_matriz_confusion, lista_lotes, miles,
                                resultados_estrategia, tabla_f1_por_gas, veces, version_datos)
from components.ui import (cabecera, configurar_pagina, etiqueta, fila_kpis, grafico,
                           linea_fiabilidad, nota, titulo_seccion, veredicto)

configurar_pagina("Drift Monitor", "📉")
datos = cargar_datos()
version = version_datos()
LOTES = sorted(int(b) for b in datos["batch"].unique())
METRICAS = {"Macro-F1": "macro_f1", "Accuracy": "accuracy"}
MARGEN_VIGILAR = 0.10  # hasta este margen por debajo del umbral se marca "Vigilar"


def nombre(estrategia):
    return t.ESTRATEGIAS[estrategia]["nombre"]


# ---------------------------------------------------------------- barra lateral
with st.sidebar:
    etiqueta("Experimento")
    modelo = st.selectbox("Algoritmo", list(MODELOS), format_func=MODELOS.get, key="drift_modelo",
                          help="El SVM es el que eligió el equipo. Cambiarlo permite comprobar si las "
                               "conclusiones se repiten con otro modelo.")
    ultimo_train = st.slider("Entrenar al principio con los lotes 1 a…", 1, 8, 3, key="drift_train")
    estrategias = st.pills("Estrategias", list(t.ESTRATEGIAS), selection_mode="multi",
                           default=list(t.ESTRATEGIAS), format_func=nombre, key="drift_estrategias") or []
    etiqueta("Criterio de fiabilidad")
    nombre_metrica = st.segmented_control("Métrica", list(METRICAS), default="Macro-F1", required=True,
                                          key="drift_metrica")
    umbral = st.slider("Mínimo aceptable", 0.50, 0.95, 0.80, 0.05, key="drift_umbral",
                       help="Es una decisión de negocio, no sale de los datos: cuánto error tolera la planta.")
    st.caption(f"Con {MODELOS[modelo]}, calcular las 4 estrategias por primera vez tarda "
               f"**{DURACION_DERIVA[modelo]}**; después queda guardado. La métrica y el umbral son instantáneos.")

metrica = METRICAS[nombre_metrica]
lotes_train = tuple(range(1, ultimo_train + 1))
lotes_test = tuple(b for b in LOTES if b > ultimo_train)

cabecera("02 · Deriva", "Monitor de la <em>Deriva</em>",
         f"Un {MODELOS[modelo]} aprende con los lotes {lista_lotes(lotes_train)}. "
         "¿Hasta cuándo sigue siendo fiable, y qué pasa si lo actualizamos?")

if not estrategias:
    st.warning("Elige al menos una estrategia en la barra lateral.")
    st.stop()

# El modelo fijo se calcula siempre: es la referencia de todas las comparaciones
a_calcular = [e for e in t.ESTRATEGIAS if e in estrategias or e == "fijo"]
resultados, segundos = {}, {}
barra = st.progress(0.0, text="Preparando los modelos...")
for i, estrategia in enumerate(a_calcular):
    barra.progress(i / len(a_calcular), text=f"Calculando: {nombre(estrategia)}...")
    resultados[estrategia], segundos[estrategia] = resultados_estrategia(
        modelo, {}, lotes_train, lotes_test, estrategia, version)
barra.empty()

visibles = [e for e in t.ESTRATEGIAS if e in estrategias]
valores = pd.DataFrame({e: {b: resultados[e][b][metrica] for b in lotes_test} for e in a_calcular})

# En el primer lote de test casi no hay nada nuevo que aprender: la media se calcula a partir del segundo
lotes_media = list(lotes_test[1:]) or list(lotes_test)
media = valores.loc[lotes_media].mean()
mejor = media[visibles].idxmax()
bajo_umbral = valores < umbral
primer_fallo = next((b for b in lotes_test if bajo_umbral.loc[b, "fijo"]), None)
peor_lote = valores["fijo"].idxmin()

# ------------------------------------------------------------------------ KPIs
st.html('<div style="height:1rem"></div>')
ganancia = media[mejor] - media["fijo"]
fila_kpis([
    {"valor": decimal(media["fijo"], 2), "etiqueta": f"{nombre_metrica} medio · modelo fijo",
     "detalle": f"lotes {lista_lotes(lotes_media)}", "color": t.ESTRATEGIAS["fijo"]["color"]},
    {"valor": decimal(media[mejor], 2), "etiqueta": f"{nombre_metrica} medio · {nombre(mejor).lower()}",
     "detalle": "la mejor media de las elegidas", "color": t.ESTRATEGIAS[mejor]["color"]},
    {"valor": f"{ganancia * 100:+.0f}".replace("+0", "0"), "etiqueta": "puntos que se ganan",
     "detalle": "frente a no hacer nada", "color": t.VERDE},
    {"valor": f"L{primer_fallo}" if primer_fallo else "—", "etiqueta": "primer fallo del modelo fijo",
     "detalle": f"primer lote por debajo de {decimal(umbral, 2)}" if primer_fallo else "nunca baja del mínimo",
     "color": t.ROJO},
    {"valor": f"L{peor_lote}", "etiqueta": "peor lote del modelo fijo",
     "detalle": f"{nombre_metrica} {decimal(valores.loc[peor_lote, 'fijo'], 2)}", "color": t.NARANJA},
])

# --------------------------------------------------------- semáforo por lote
titulo_seccion("Semáforo de fiabilidad", "01")


def celda(valor):
    if valor >= umbral:
        estado, icono, color = "Fiable", "✓", t.VERDE
    elif valor >= umbral - MARGEN_VIGILAR:
        estado, icono, color = "Vigilar", "!", t.AMARILLO
    else:
        estado, icono, color = "No fiable", "✕", t.ROJO
    return {"valor": decimal(valor, 2), "estado": estado, "icono": icono, "color": color}


linea_fiabilidad(lotes_test, [
    (nombre(e), t.ESTRATEGIAS[e]["color"], [celda(valores.loc[b, e]) for b in lotes_test]) for e in visibles
])
st.caption(f"Fiable: {nombre_metrica} ≥ {decimal(umbral, 2)} · Vigilar: hasta {decimal(MARGEN_VIGILAR, 2)} "
           "por debajo · No fiable: más abajo. Es una evaluación **a posteriori**: para calcularla hay que "
           "conocer el gas real de cada lote.")

# ------------------------------------------------------------------- veredicto
n_total = len(lotes_test)
fallos_fijo = int(bajo_umbral["fijo"].sum())
fallos_mejor = int(bajo_umbral[mejor].sum())
if mejor == "fijo":
    frase = "Con esta configuración, actualizar el modelo no mejora la media frente a dejarlo fijo."
elif ganancia < 0.02:
    frase = f"Actualizar el modelo apenas cambia el resultado medio ({ganancia * 100:+.1f} puntos)."
else:
    frase = (f"La estrategia «{nombre(mejor)}» sube el {nombre_metrica} medio de {decimal(media['fijo'], 2)} "
             f"a {decimal(media[mejor], 2)}.")

puntos = [f"El <b>modelo fijo</b> queda por debajo del mínimo en <b>{fallos_fijo} de {n_total}</b> lotes."]
if mejor != "fijo":
    empatadas = [nombre(e) for e in visibles if e not in (mejor, "fijo") and media[mejor] - media[e] < 0.01]
    if empatadas:
        puntos.append(f"<b>{', '.join(empatadas)}</b> queda a menos de 1 punto de {nombre(mejor).lower()}: "
                      "con estos datos no se puede decir cuál es mejor.")
    empeora = [b for b in lotes_media if valores.loc[b, mejor] < valores.loc[b, "fijo"] - 0.005]
    if empeora:
        puntos.append(f"<b>No ayuda siempre</b>: en {'el lote' if len(empeora) == 1 else 'los lotes'} "
                      f"{', '.join(map(str, empeora))} queda por debajo del modelo fijo.")
    if fallos_mejor:
        malos = [b for b in lotes_test if bajo_umbral.loc[b, mejor]]
        puntos.append(f"Incluso así falla el mínimo en <b>{fallos_mejor} de {n_total}</b> lotes "
                      f"({', '.join(map(str, malos))}): ahí las predicciones necesitan <b>revisión humana</b>.")
    puntos.append("<b>Decisión:</b> programar mediciones de calibración con gases conocidos en cada periodo. "
                  "Sin el gas real no se puede ni reentrenar ni saber si el modelo está fallando.")
veredicto(frase, puntos)

# ---------------------------------------------------------------------- vistas
titulo_seccion("Investigar la deriva", "02")
VISTAS = [":material/show_chart: Evolución", ":material/science: Gases", ":material/search: Lote a lote",
          ":material/payments: Coste y beneficio", ":material/sensors: Detector de cambio",
          ":material/water_drop: Concentración"]
vista = st.segmented_control("Vista", VISTAS, default=VISTAS[0], required=True, key="drift_vista",
                             label_visibility="collapsed")

if vista == VISTAS[0]:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.07)
    fig.add_hrect(y0=0, y1=umbral, fillcolor=t.ROJO, opacity=0.06, line_width=0, row=1, col=1)
    fig.add_hline(y=umbral, line=dict(color=t.ROJO, width=1, dash="dash"), row=1, col=1,
                  annotation_text=f"mínimo {decimal(umbral, 2)}", annotation_position="bottom left",
                  annotation_font_color=t.TEXTO_SUAVE)
    for e in visibles:
        estilo = t.ESTRATEGIAS[e]
        fig.add_trace(go.Scatter(
            x=list(lotes_test), y=valores[e], name=estilo["nombre"], mode="lines+markers",
            line=dict(color=estilo["color"], width=2.5, dash=estilo["linea"]),
            marker=dict(symbol=estilo["simbolo"], size=10, line=dict(color=t.FONDO, width=1.5)),
            hovertemplate="%{y:.3f}<extra>" + estilo["nombre"] + "</extra>"), row=1, col=1)

    # Debajo, la composición de cada lote: ayuda a no achacarlo todo a la deriva
    composicion = datos[datos["batch"].isin(lotes_test)].groupby(["batch", "gas_name"]).size()
    for gas in t.ORDEN_GASES:
        cuenta = [int(composicion.get((b, gas), 0)) for b in lotes_test]
        fig.add_trace(go.Bar(x=list(lotes_test), y=cuenta, name=gas, legend="legend2",
                             marker=dict(color=t.COLORES_GAS[gas], line=dict(color=t.FONDO, width=1)),
                             hovertemplate="%{y} mediciones<extra>" + gas + "</extra>"), row=2, col=1)
    fig.update_layout(barmode="stack", bargap=0.45, hovermode="x unified",
                      legend=dict(orientation="h", y=1.1, x=0),
                      legend2=dict(orientation="h", y=-0.13, x=0, font=dict(color=t.TEXTO_SUAVE)),
                      margin=dict(l=10, r=10, t=40, b=60))
    fig.update_yaxes(title_text=nombre_metrica, range=[0, 1.04], row=1, col=1)
    fig.update_yaxes(title_text="Mediciones", row=2, col=1)
    fig.update_xaxes(tickmode="array", tickvals=list(lotes_test), title_text="Lote (orden temporal)", row=2, col=1)
    grafico(fig, alto=640, alt=f"Evolución del {nombre_metrica} por lote y estrategia, con la composición de cada lote")

    otras = [e for e in visibles if e != "fijo"]
    if otras:
        fig = go.Figure()
        for e in otras:
            diferencia = (valores[e] - valores["fijo"]) * 100
            fig.add_trace(go.Bar(x=[f"Lote {b}" for b in lotes_test], y=diferencia, name=nombre(e),
                                 marker=dict(color=t.ESTRATEGIAS[e]["color"], cornerradius=4),
                                 hovertemplate="%{y:+.1f} puntos<extra>" + nombre(e) + "</extra>"))
        fig.update_layout(title="Cuánto gana (o pierde) cada estrategia frente al modelo fijo",
                          barmode="group", bargap=0.3, bargroupgap=0.08,
                          yaxis_title=f"Puntos de {nombre_metrica}", legend=dict(orientation="h", y=-0.15))
        grafico(fig, alto=360, alt="Diferencia de cada estrategia frente al modelo fijo en cada lote")
    nota("Arriba, el rendimiento; abajo, qué había en cada lote. Todas las estrategias se evalúan con las "
         "<b>mismas mediciones</b>, así que la diferencia <b>entre líneas</b> no se debe a la mezcla de gases. "
         "En cambio, las subidas y bajadas <b>de un lote a otro</b> sí mezclan deriva, mezcla de gases, "
         "concentración y tamaño del lote. El macro-F1 promedia solo los gases presentes en cada lote.")

    tabla = valores[visibles].rename(columns=nombre)
    tabla.index.name = "Lote"
    with st.expander("Ver los números", icon=":material/table:"):
        st.dataframe(tabla.style.format("{:.3f}"), width="stretch")
        st.download_button("Descargar CSV", tabla.to_csv().encode("utf-8"), "deriva_por_lote.csv",
                           "text/csv", icon=":material/download:")

elif vista == VISTAS[1]:
    c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
    with c1:
        elegida = st.segmented_control("Estrategia", visibles, default=visibles[0], format_func=nombre,
                                       required=True, key="drift_gas_estrategia")
    with c2:
        comparar = st.toggle("Ver la diferencia con el modelo fijo", key="drift_gas_delta",
                             disabled=elegida == "fijo")
    comparar = comparar and elegida != "fijo"
    f1 = tabla_f1_por_gas(resultados[elegida])
    z = (f1 - tabla_f1_por_gas(resultados["fijo"])) * 100 if comparar else f1
    formato = (lambda v: f"{v:+.0f}") if comparar else (lambda v: decimal(v, 2))
    texto = [["ausente" if np.isnan(v) else formato(v) for v in fila] for fila in z.to_numpy()]
    escala = (dict(colorscale=t.ESCALA_DIVERGENTE_TEXTO, zmin=-100, zmax=100) if comparar
              else dict(colorscale=t.ESCALA_CIAN_TEXTO, zmin=0, zmax=1))
    fig = go.Figure(go.Heatmap(
        z=z.to_numpy(), x=[f"Lote {b}" for b in z.columns], y=list(z.index), text=texto,
        texttemplate="%{text}", textfont=dict(color=t.TEXTO), xgap=3, ygap=3, **escala,
        colorbar=dict(thickness=10, title="puntos" if comparar else "F1"),
        hovertemplate="%{y} · %{x}: %{text}<extra></extra>"))
    fig.update_layout(title=(f"{nombre(elegida)}: puntos de F1 ganados frente al modelo fijo" if comparar
                             else f"F1 de cada gas en cada lote · {nombre(elegida)}"),
                      yaxis=dict(autorange="reversed", showgrid=False), xaxis=dict(showgrid=False))
    grafico(fig, alto=420, alt="Mapa de calor del F1 de cada gas en cada lote")

    media_gas = f1.loc[:, lotes_media].mean(axis=1)
    peor_gas, mejor_gas = media_gas.idxmin(), media_gas.idxmax()
    ceros = [f"{gas} (lote {lote})" for gas in f1.index for lote in f1.columns if f1.loc[gas, lote] == 0]
    texto = (f"Estrategia «{nombre(elegida)}», media de los lotes {lista_lotes(lotes_media)}. Gas que más "
             f"cuesta: <b>{peor_gas}</b> (F1 {decimal(media_gas[peor_gas], 2)}). Gas que mejor se reconoce: "
             f"<b>{mejor_gas}</b> ({decimal(media_gas[mejor_gas], 2)}). ")
    if ceros:
        texto += f"F1 igual a 0, es decir, no acierta ni una: <b>{', '.join(ceros)}</b>. "
    texto += "«Ausente» significa que el lote no tiene ese gas: no es un cero. Ojo con los gases con pocas mediciones."
    nota(texto)

elif vista == VISTAS[2]:
    c1, c2, c3 = st.columns([3, 3, 2], vertical_alignment="bottom")
    with c1:
        lote = st.select_slider("Lote", list(lotes_test), value=peor_lote, key="drift_lote") \
            if len(lotes_test) > 1 else lotes_test[0]
    with c2:
        derecha_e = [e for e in visibles if e != "fijo"] or ["fijo"]
        otra = st.segmented_control("Comparar el modelo fijo con", derecha_e,
                                    default=mejor if mejor in derecha_e else derecha_e[0],
                                    format_func=nombre, required=True, key="drift_otra")
    with c3:
        en_pct = st.toggle("En porcentaje", value=True, key="drift_pct")

    info = datos[datos["batch"] == lote]
    fila_kpis([
        {"valor": miles(len(info)), "etiqueta": f"mediciones en el lote {lote}",
         "detalle": "menos de 300: resultado poco fiable" if len(info) < 300 else "tamaño suficiente",
         "color": t.NARANJA if len(info) < 300 else t.CIAN},
        {"valor": info["gas"].nunique(), "etiqueta": "gases presentes", "color": t.COLORES_GAS["Etileno"]},
        {"valor": f"{info['concentration'].median():.0f}", "etiqueta": "ppmv (mediana)",
         "color": t.COLORES_GAS["Acetona"]},
    ])
    columnas = st.columns(2, gap="large")
    for columna, e in zip(columnas, ["fijo", otra]):
        with columna:
            m = resultados[e][lote]
            grafico(fig_matriz_confusion(m["matriz_confusion"], en_pct,
                                         f"{nombre(e)} · {nombre_metrica} {decimal(m[metrica], 2)}"),
                    alto=430, alt=f"Matriz de confusión de {nombre(e)} en el lote {lote}",
                    key=f"matriz_{columna is columnas[0]}")
            errores = confusiones_principales(m["matriz_confusion"])
            if errores:
                nota("<br>".join(f"<b>{real}</b> predicho como <b>{pred}</b>: {veces(n)} ({pct:.0f}% de ese gas)"
                                 for real, pred, n, pct in errores),
                     titulo="Confusiones más frecuentes", color=t.ESTRATEGIAS[e]["color"])

elif vista == VISTAS[3]:
    filas = []
    for e in a_calcular:
        usados = [m.get("n_train") for m in resultados[e].values()]
        if e == "fijo":
            n_entrenamientos, mayor = 1, int(datos["batch"].isin(lotes_train).sum())
        else:
            n_entrenamientos, mayor = len(lotes_test), int(max(usados))
        filas.append({"Estrategia": nombre(e), f"{nombre_metrica} medio": media[e], "Lotes bajo el mínimo": int(bajo_umbral[e].sum()),
                      "Entrenamientos": n_entrenamientos, "Mayor conjunto de train": mayor,
                      "Segundos de cálculo": segundos[e]})
    st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch", column_config={
        f"{nombre_metrica} medio": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f"),
        "Mayor conjunto de train": st.column_config.NumberColumn(format="%d filas"),
        "Segundos de cálculo": st.column_config.NumberColumn(format="%.1f s"),
    })
    st.markdown("\n".join(f"- **{nombre(e)}:** {t.ESTRATEGIAS[e]['texto']}" for e in a_calcular))
    nota("El coste real de actualizar no es el tiempo de cálculo, sino <b>conseguir el gas real</b> de las "
         "mediciones nuevas (muestras de calibración o análisis de laboratorio). «Solo reciente» mantiene el "
         "entrenamiento pequeño, pero puede <b>olvidar un gas</b> que no haya aparecido en los últimos lotes. "
         "Los segundos incluyen entrenar y evaluar, y dependen del ordenador.", titulo="En una planta real")

elif vista == VISTAS[4]:
    st.warning("Esto es un experimento que **no ha funcionado como aviso**. No se debe usar como alarma de que "
               "el modelo está fallando.", title="No es un sistema de alerta", icon=":material/science_off:")
    st.markdown("**La pregunta:** sin conocer el gas real, ¿las mediciones «raras» anuncian que el modelo va mal? "
                "Un IsolationForest aprende cómo son los lotes de partida y marca lo que no se les parece.")
    cambio = cambio_de_distribucion(lotes_train, lotes_test, version)
    x = [f"Lote {b}" for b in cambio["lote"]]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.14,
                        subplot_titles=("Mediciones marcadas como raras (%)",
                                        f"{nombre_metrica} del modelo fijo"))
    fig.add_trace(go.Bar(x=x, y=cambio["porcentaje_anomalias"], marker=dict(color=t.TEXTO_APAGADO, cornerradius=4),
                         text=[f"{v:.1f}%" for v in cambio["porcentaje_anomalias"]], textposition="outside",
                         cliponaxis=False, hovertemplate="%{y:.1f}%<extra></extra>"), row=1, col=1)
    fig.add_hline(y=5, line=dict(color=t.TEXTO_SUAVE, dash="dash", width=1), row=1, col=1,
                  annotation_text="≈5% esperado en train", annotation_font_color=t.TEXTO_SUAVE)
    fig.add_trace(go.Scatter(x=x, y=valores["fijo"], mode="lines+markers+text",
                             line=dict(color=t.ESTRATEGIAS["fijo"]["color"], width=2.5), marker=dict(size=10),
                             text=[decimal(v, 2) for v in valores["fijo"]], textposition="top center",
                             hovertemplate="%{y:.3f}<extra></extra>"), row=2, col=1)
    fig.update_yaxes(range=[0, 1.2], row=2, col=1)
    fig.update_layout(showlegend=False)
    grafico(fig, alto=540, alt="Porcentaje de anomalías y rendimiento del modelo fijo en cada lote")
    if len(cambio) >= 3:
        r = pd.Series(cambio["porcentaje_anomalias"].to_numpy()).rank().corr(
            pd.Series(valores["fijo"].to_numpy()).rank())
        mas_raro = int(cambio.loc[cambio["porcentaje_anomalias"].idxmax(), "lote"])
        raro_peor = cambio.set_index("lote").loc[peor_lote, "porcentaje_anomalias"]
        nota(f"Si sirviera de aviso, más rarezas irían con peor rendimiento (correlación cercana a −1). Aquí la "
             f"correlación de Spearman es <b>{decimal(r, 2)}</b>, con solo {len(cambio)} lotes. El lote con más rarezas es el "
             f"<b>{mas_raro}</b>; en el peor lote del modelo fijo (el {peor_lote}) se marca un "
             f"<b>{raro_peor:.1f}%</b>. Una medición rara no es lo mismo que una medición mal clasificada.",
             titulo="Qué nos dice", color=t.NARANJA)

else:
    st.markdown("Además de **qué** gas es, importa **cuánto** hay. Un Random Forest estima la concentración "
                "(regresión) y se mide su error medio (MAE, en ppmv; **más bajo es mejor**).")
    if st.toggle("Calcular la deriva de la concentración (puede tardar un poco)", key="drift_conc"):
        mae = deriva_concentracion(lotes_train, lotes_test, version)
        fig = go.Figure()
        for e in ["fijo", "reentrenado"]:
            parte = mae[mae["estrategia"] == e]
            estilo = t.ESTRATEGIAS[e]
            fig.add_trace(go.Scatter(x=parte["lote"], y=parte["mae"], name=estilo["nombre"], mode="lines+markers",
                                     line=dict(color=estilo["color"], width=2.5),
                                     marker=dict(symbol=estilo["simbolo"], size=10),
                                     hovertemplate="%{y:.1f} ppmv<extra>" + estilo["nombre"] + "</extra>"))
        referencia = mae[mae["estrategia"] == "fijo"]
        fig.add_trace(go.Scatter(x=referencia["lote"], y=referencia["mae_referencia"],
                                 name="Referencia (decir siempre la mediana)", mode="lines",
                                 line=dict(color=t.TEXTO_APAGADO, dash="dash"),
                                 hovertemplate="%{y:.1f} ppmv<extra>Referencia</extra>"))
        fig.update_layout(hovermode="x unified", yaxis=dict(title="MAE (ppmv)", rangemode="tozero"),
                          xaxis=dict(title="Lote", tickmode="array", tickvals=list(lotes_test)),
                          legend=dict(orientation="h", y=1.12))
        grafico(fig, alto=430, alt="Error de la estimación de concentración por lote")
        resumen = mae[mae["lote"].isin(lotes_media)].groupby("estrategia")["mae"].mean()
        nota(f"MAE medio en los lotes {lista_lotes(lotes_media)}: <b>{resumen['fijo']:.1f} ppmv</b> con el modelo "
             f"fijo y <b>{resumen['reentrenado']:.1f} ppmv</b> reentrenando. La línea de referencia usa la mediana "
             "del modelo fijo. Cada lote tiene concentraciones distintas, así que los errores de lotes distintos no "
             "son del todo comparables. Antes de usarlo para vigilar un límite de seguridad habría que exigir un "
             "error mucho menor que el margen de ese límite.")
