"""Model Lab: entrenar, evaluar, optimizar y comparar modelos desde la app.

Responsable: Persona 3 (Iria).
Funciones públicas: ninguna (es una página de Streamlit).
Todo se entrena con entrenar() y entrenar_concentracion() de src/training.py (Persona 2).
Esta página no guarda modelos: el que usa la API no se puede pisar desde aquí.

Estructura:
  1. Barra lateral: tarea, recetas, algoritmo, variables (sensores y PCA), parámetros y lotes
  2. Resultado del último experimento entrenado
  3. Vistas: diagnóstico, curvas ROC y umbral, ajuste de parámetros y comparación
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import auc, roc_curve

from components import theme as t
from components.datos import N_SENSORES, cargar_datos
from components.modelos import (CODIGOS_GAS, MODELOS, clasificador, confusiones_principales, decimal,
                                fig_f1_por_gas, fig_matriz_confusion, lista_lotes, miles, regresor,
                                veces, version_datos)
from components.ui import cabecera, configurar_pagina, etiqueta, fila_kpis, grafico, nota, titulo_seccion
from src.contracts import GAS_NAMES
from src.exploratory_analysis import importancia_sensores
from src.preprocessing import columnas_de_sensores, seleccionar_sensores, sensor_y_caracteristica, separar_xy

configurar_pagina("Model Lab", "🧪")
datos = cargar_datos()
version = version_datos()
LOTES = sorted(int(b) for b in datos["batch"].unique())

CLASIFICAR, ESTIMAR = "Qué gas es", "Cuánto hay"
MODELOS_REGRESION = {"rf": "Random Forest", "ridge": "Ridge"}
# Valores de partida (los de scikit-learn)
PARTIDA = {"logreg": {"C": 1.0}, "svm": {"C": 1.0, "kernel": "rbf", "gamma": "scale"},
           "rf": {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1}, "ridge": {"alpha": 1.0}}
# Qué parámetros se pueden barrer y con qué valores
BARRIDOS = {"svm": {"C": [0.1, 1.0, 10.0, 100.0], "gamma": [0.001, 0.003, 0.01, 0.03, "scale"]},
            "logreg": {"C": [0.01, 0.1, 1.0, 10.0]},
            "rf": {"n_estimators": [25, 50, 100, 200], "max_depth": [5, 10, 20, None],
                   "min_samples_leaf": [1, 3, 10]}}
RECETAS = {
    "Comparativa del equipo (1–3 → 4)": ([1, 2, 3], [4]),
    "Prueba de deriva (1–3 → 10)": ([1, 2, 3], [10]),
    "Modelo final (1–9 → 10)": (list(range(1, 10)), [10]),
}

# Cómo se eligen las variables (solo para "Qué gas es")
TODOS, MEJORES, A_MANO = "Todos", "Los mejores", "A mano"
SENSORES = list(range(1, N_SENSORES + 1))

st.session_state.setdefault("lab_experimentos", [])
st.session_state.setdefault("lab_train", [1, 2, 3])
st.session_state.setdefault("lab_test", [4])


def texto_valor(valor):
    return "sin límite" if valor is None else str(valor)


def texto_params(modelo, params):
    cambiados = [f"{k}={texto_valor(v)}" for k, v in params.items() if v != PARTIDA[modelo][k]]
    return ", ".join(cambiados) or "de partida"


def texto_variables(config):
    """Resumen de las variables de un experimento: "16 sensores", "4 sensores (1, 2, 5, 7) · PCA 10"."""
    columnas = config.get("columnas")
    if columnas is None:
        texto = f"{N_SENSORES} sensores"
    else:
        sensores = sorted({sensor_y_caracteristica(c)[0] for c in columnas})
        texto = f"{len(sensores)} sensores ({lista_lotes(sensores)})"
    if config.get("pca"):
        texto += f" · PCA {config['pca']}"
    return texto


@st.cache_data(show_spinner=False)
def ranking_sensores(lotes_train, version):
    """Importancia de cada sensor (ANOVA) calculada SOLO con los lotes de entrenamiento."""
    return importancia_sensores(cargar_datos(), lotes=list(lotes_train))


def columnas_elegidas(modo, n_mejores, a_mano, lotes_train):
    """Lista de columnas para entrenar, o None para usar las 128."""
    if modo == MEJORES and n_mejores < N_SENSORES:
        return seleccionar_sensores(ranking_sensores(tuple(lotes_train), version), n_mejores)
    if modo == A_MANO and 0 < len(a_mano) < N_SENSORES:
        return columnas_de_sensores(sorted(a_mano))
    return None


def aplicar_receta():
    receta = st.session_state.lab_receta
    if receta:
        st.session_state.lab_train, st.session_state.lab_test = (list(v) for v in RECETAS[receta])


# ---------------------------------------------------------------- barra lateral
with st.sidebar:
    etiqueta("Tarea")
    tarea = st.segmented_control("Tarea", [CLASIFICAR, ESTIMAR], default=CLASIFICAR, required=True,
                                 key="lab_tarea", label_visibility="collapsed")
    es_clasificacion = tarea == CLASIFICAR
    st.selectbox("Receta de lotes", list(RECETAS), index=None, placeholder="Elige una (opcional)",
                 key="lab_receta", on_change=aplicar_receta)

    etiqueta("Modelo")
    catalogo = MODELOS if es_clasificacion else MODELOS_REGRESION
    modelo = st.selectbox("Algoritmo", list(catalogo), format_func=catalogo.get,
                          key=f"lab_modelo_{'clas' if es_clasificacion else 'reg'}")

    # Fuera del formulario para que los controles aparezcan al momento al cambiar de opción
    modo_variables, n_mejores, a_mano, usar_pca, n_pca = TODOS, N_SENSORES, SENSORES, False, 10
    if es_clasificacion:
        etiqueta("Variables")
        modo_variables = st.segmented_control("Sensores", [TODOS, MEJORES, A_MANO], default=TODOS, required=True,
                                              key="lab_modo_variables",
                                              help="Menos sensores: una nariz más barata y sencilla. ¿Cuánto se pierde?")
        if modo_variables == MEJORES:
            n_mejores = st.slider("Cuántos sensores", 1, N_SENSORES, 8, key="lab_n_mejores",
                                  help="Se ordenan por importancia (ANOVA) usando solo los lotes de "
                                       "entrenamiento, para no mirar el test.")
        elif modo_variables == A_MANO:
            a_mano = st.pills("Sensores que se usan", SENSORES, selection_mode="multi", default=SENSORES,
                              key="lab_sensores") or []
            if not a_mano:
                st.caption("Sin ningún sensor elegido se usan los 16.")
        usar_pca = st.toggle("Comprimir con PCA", key="lab_usar_pca",
                             help="Resume las variables en unas pocas componentes antes del modelo. "
                                  "El PCA se ajusta solo con los lotes de entrenamiento.")
        if usar_pca:
            n_pca = st.slider("Componentes del PCA", 2, 40, 10, key="lab_n_pca")

    with st.form("lab_formulario", border=False):
        params = {}
        if modelo in ("logreg", "svm"):
            params["C"] = st.select_slider("C (cuánto se penaliza cada error)", [0.01, 0.1, 1.0, 10.0, 100.0],
                                           value=1.0, key=f"lab_{modelo}_C",
                                           help="C alto: se ajusta más a los datos de train. C bajo: fronteras más suaves.")
        if modelo == "svm":
            params["kernel"] = st.segmented_control("Kernel", ["rbf", "linear", "poly"], default="rbf",
                                                    required=True, key="lab_kernel")
            params["gamma"] = st.select_slider("Gamma (alcance de cada muestra)",
                                               [0.001, 0.003, 0.01, 0.03, "scale", 0.1], value="scale",
                                               key="lab_gamma", help="No se usa con el kernel lineal.")
        if modelo == "rf":
            params["n_estimators"] = st.slider("Número de árboles", 25, 300, 100, 25, key="lab_arboles")
            params["max_depth"] = st.select_slider("Profundidad máxima", [5, 10, 20, 30, None], value=None,
                                                   format_func=texto_valor, key="lab_profundidad")
            params["min_samples_leaf"] = st.slider("Mínimo de muestras por hoja", 1, 20, 1, key="lab_hoja")
        if modelo == "ridge":
            params["alpha"] = st.select_slider("Alpha (regularización)", [0.01, 0.1, 1.0, 10.0, 100.0],
                                               value=1.0, key="lab_alpha")

        etiqueta("Lotes")
        lotes_train = st.pills("Entrenar con", LOTES, selection_mode="multi", key="lab_train") or []
        lotes_test = st.pills("Evaluar en", LOTES, selection_mode="multi", key="lab_test") or []
        ponderar = False
        if es_clasificacion:
            ponderar = st.toggle("Dar más peso a los lotes recientes", key="lab_ponderar")
        entrenar_ya = st.form_submit_button("Entrenar", type="primary", icon=":material/play_arrow:",
                                            width="stretch")
    if modelo == "logreg":
        st.caption("La regresión logística es la que más tarda aquí: con muchos lotes puede pasar de medio minuto.")

cabecera("03 · Modelos", "Laboratorio de <em>Modelos</em>",
         "Elige algoritmo, parámetros y lotes. Entrena, mira dónde se equivoca y compara experimentos.")
st.caption("Los lotes de entrenamiento tienen que ser **anteriores** a los de prueba: así se imita la realidad, "
           "donde no se puede aprender del futuro.")


def entrenar_experimento(config, es_clas):
    """Entrena (con caché) y apunta el experimento en la tabla de la sesión."""
    funcion = clasificador if es_clas else regresor
    pipeline, metricas, segundos = funcion(config, version)
    fila = {"Tarea": CLASIFICAR if es_clas else ESTIMAR,
            "Modelo": (MODELOS if es_clas else MODELOS_REGRESION)[config["modelo"]],
            "Parámetros": texto_params(config["modelo"], config["params"]),
            "Variables": texto_variables(config),
            "Train": lista_lotes(config["lotes_train"]), "Test": lista_lotes(config["lotes_test"]),
            "Ponderado": "sí" if config.get("ponderar_recientes") else "no"}
    if not any(all(e[k] == v for k, v in fila.items()) for e in st.session_state.lab_experimentos):
        if es_clas:
            fila.update({"Macro-F1": metricas["macro_f1"], "Accuracy": metricas["accuracy"]})
        else:
            fila.update({"MAE (ppmv)": metricas["mae"], "MAE referencia": metricas["mae_referencia"]})
        fila.update({"Filas train": metricas["n_train"], "Segundos": segundos})
        st.session_state.lab_experimentos.append(fila)
    return pipeline, metricas, segundos


clave_actual = "lab_actual_clas" if es_clasificacion else "lab_actual_reg"
if entrenar_ya or clave_actual not in st.session_state:
    if entrenar_ya:
        config = {"modelo": modelo, "params": params,
                  "lotes_train": sorted(lotes_train), "lotes_test": sorted(lotes_test)}
        if es_clasificacion:
            config["ponderar_recientes"] = ponderar
            columnas = columnas_elegidas(modo_variables, n_mejores, a_mano, config["lotes_train"])
            if columnas is not None:
                config["columnas"] = columnas
            if usar_pca:
                # el PCA no puede tener más componentes que variables
                config["pca"] = min(n_pca, len(columnas) if columnas else 128)
    else:  # primera visita: un ejemplo rápido para que la página no salga vacía
        config = {"modelo": "svm" if es_clasificacion else "rf", "params": {},
                  "lotes_train": [1, 2, 3], "lotes_test": [4]}
    pendiente = config
else:
    pendiente = st.session_state[clave_actual]

if (pendiente["lotes_train"] and pendiente["lotes_test"]
        and max(pendiente["lotes_train"]) >= min(pendiente["lotes_test"])):
    st.warning(f"Hay lotes de entrenamiento iguales o posteriores a los de prueba (se entrena hasta el "
               f"{max(pendiente['lotes_train'])} y se evalúa desde el {min(pendiente['lotes_test'])}). "
               "Sería aprender del futuro: elige lotes de prueba posteriores.",
               title="Fuga temporal", icon=":material/block:")
    st.stop()

try:
    with st.spinner("Entrenando el modelo..."):
        pipeline, metricas, segundos = entrenar_experimento(pendiente, es_clasificacion)
    st.session_state[clave_actual] = pendiente
except ValueError as error:
    st.warning(str(error), title="No se puede entrenar con esa selección", icon=":material/block:")
    st.stop()

config = st.session_state[clave_actual]
nombre_modelo = (MODELOS if es_clasificacion else MODELOS_REGRESION)[config["modelo"]]
test = datos[datos["batch"].isin(config["lotes_test"])]

titulo_seccion(f"{nombre_modelo} · train {lista_lotes(config['lotes_train'])} → test "
               f"{lista_lotes(config['lotes_test'])}", "01")
st.caption(f"Variables: {texto_variables(config)} · Parámetros: {texto_params(config['modelo'], config['params'])}"
           f"{' · con más peso a lo reciente' if config.get('ponderar_recientes') else ''}. "
           "Para cambiar algo, ajústalo en la barra lateral y pulsa **Entrenar**.")


# ========================================================= CONCENTRACIÓN
if not es_clasificacion:
    mejora = 1 - metricas["mae"] / metricas["mae_referencia"]
    fila_kpis([
        {"valor": decimal(metricas["mae"], 1), "etiqueta": "MAE en test (ppmv)",
         "detalle": "error medio: más bajo es mejor", "color": t.CIAN},
        {"valor": decimal(metricas["mae_referencia"], 1), "etiqueta": "MAE de la referencia",
         "detalle": "decir siempre la mediana de train", "color": t.TEXTO_APAGADO},
        {"valor": f"{mejora:.0%}", "etiqueta": "menos error que la referencia",
         "detalle": "negativo = peor que no usar modelo", "color": t.VERDE if mejora > 0 else t.ROJO},
        {"valor": miles(metricas["n_test"]), "etiqueta": "mediciones de test",
         "detalle": f"{miles(metricas['n_train'])} de train", "color": t.NARANJA},
    ])
    X_test, _ = separar_xy(test)
    resultado = pd.DataFrame({"real": test["concentration"].to_numpy(), "predicha": pipeline.predict(X_test),
                              "gas_name": test["gas_name"].to_numpy()})
    resultado["error"] = (resultado["predicha"] - resultado["real"]).abs()
    izquierda, derecha = st.columns([3, 2], gap="large")
    with izquierda:
        fig = px.scatter(resultado, x="real", y="predicha", color="gas_name", opacity=0.65,
                         color_discrete_map=t.COLORES_GAS, category_orders={"gas_name": t.ORDEN_GASES},
                         title="Concentración real frente a estimada", render_mode="webgl",
                         labels={"real": "Real (ppmv)", "predicha": "Estimada (ppmv)", "gas_name": "Gas"})
        tope = float(max(resultado["real"].max(), resultado["predicha"].max()))
        fig.add_trace(go.Scatter(x=[0, tope], y=[0, tope], mode="lines", name="Acierto perfecto",
                                 line=dict(color=t.TEXTO_SUAVE, dash="dash"), hoverinfo="skip"))
        fig.update_layout(legend=dict(orientation="h", y=-0.2, title=None))
        grafico(fig, alto=470, alt="Concentración estimada frente a la real")
    with derecha:
        por_gas = resultado.groupby("gas_name")["error"].mean().sort_values()
        fig = go.Figure(go.Bar(y=por_gas.index, x=por_gas, orientation="h",
                               marker=dict(color=[t.COLORES_GAS[g] for g in por_gas.index], cornerradius=4),
                               text=[decimal(v, 1) for v in por_gas], textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}: %{x:.1f} ppmv<extra></extra>"))
        fig.update_layout(title="Error medio por gas", xaxis=dict(title="MAE (ppmv)",
                                                                 range=[0, por_gas.max() * 1.25]))
        grafico(fig, alto=470, alt="Error medio de la concentración por gas")
    nota(f"Cuanto más cerca de la diagonal, mejor. El modelo se equivoca de media <b>{metricas['mae']:.1f} ppmv</b> "
         f"y la mediana real del test es de <b>{test['concentration'].median():.0f} ppmv</b>. El gas con más error "
         f"es <b>{por_gas.index[-1]}</b>. El modelo no sabe qué gas es: solo ve las 128 variables. "
         "<b>Decisión:</b> para vigilar un límite de seguridad, el error tendría que ser mucho menor que el margen "
         "de ese límite.", titulo="Interpretación")

    titulo_seccion("Experimentos de la sesión", "02")
    historial = pd.DataFrame([e for e in st.session_state.lab_experimentos if e["Tarea"] == ESTIMAR])
    historial = historial.dropna(axis=1, how="all").drop(columns="Tarea")
    st.dataframe(historial, hide_index=True, width="stretch", column_config={
        "MAE (ppmv)": st.column_config.NumberColumn(format="%.1f"),
        "MAE referencia": st.column_config.NumberColumn(format="%.1f"),
        "Segundos": st.column_config.NumberColumn(format="%.1f s")})
    st.caption("Compara solo experimentos con el **mismo test**: cada lote tiene concentraciones distintas.")
    st.stop()


# ========================================================= CLASIFICACIÓN
codigos_presentes = sorted(int(c) for c in test["gas"].unique())
mayoritaria = test["gas"].value_counts(normalize=True).max()
fila_kpis([
    {"valor": decimal(metricas["macro_f1"]), "etiqueta": "macro-F1",
     "detalle": f"todos los gases pesan igual ({len(codigos_presentes)} en test)", "color": t.CIAN},
    {"valor": decimal(metricas["accuracy"]), "etiqueta": "accuracy",
     "detalle": f"decir siempre el gas más común: {decimal(mayoritaria, 2)}", "color": t.COLORES_GAS["Etileno"]},
    {"valor": miles(round((1 - metricas["accuracy"]) * metricas["n_test"])), "etiqueta": "fallos",
     "detalle": f"de {miles(metricas['n_test'])} mediciones", "color": t.ROJO},
    {"valor": miles(metricas["n_train"]), "etiqueta": "mediciones de train", "color": t.NARANJA},
    {"valor": f"{decimal(segundos, 1)} s", "etiqueta": "entrenar y evaluar", "color": t.VERDE},
])
avisos = []
if metricas["n_test"] < 300:
    avisos.append(f"el test tiene solo {metricas['n_test']} mediciones, así que unos pocos aciertos cambian la nota")
faltan_test = [GAS_NAMES[c] for c in CODIGOS_GAS if c not in codigos_presentes]
if faltan_test:
    avisos.append(f"en el test no hay {', '.join(faltan_test)}: no se puede saber si lo reconoce")
en_train = set(int(c) for c in datos.loc[datos["batch"].isin(config["lotes_train"]), "gas"].unique())
no_aprendidos = [GAS_NAMES[c] for c in codigos_presentes if c not in en_train]
if no_aprendidos:
    avisos.append(f"el modelo nunca ha visto {', '.join(no_aprendidos)} al entrenar")
if avisos:
    st.warning("Léelo con cuidado: " + "; ".join(avisos) + ".", icon=":material/warning:")

st.html('<div style="height:.8rem"></div>')
VISTAS = [":material/grid_on: Diagnóstico", ":material/ssid_chart: ROC y umbral",
          ":material/tune: Ajustar parámetros", ":material/leaderboard: Comparar experimentos"]
vista = st.segmented_control("Vista", VISTAS, default=VISTAS[0], required=True, key="lab_vista",
                             label_visibility="collapsed")

# ------------------------------------------------------------- diagnóstico
if vista == VISTAS[0]:
    izquierda, derecha = st.columns([3, 2], gap="large")
    with izquierda:
        en_pct = st.toggle("Matriz en porcentaje de cada fila", value=True, key="lab_pct")
        grafico(fig_matriz_confusion(metricas["matriz_confusion"], en_pct), alto=470,
                alt="Matriz de confusión del experimento")
    with derecha:
        grafico(fig_f1_por_gas(metricas["f1_por_gas"]), alto=525, alt="F1 de cada gas")

    f1 = {GAS_NAMES[c]: v for c, v in metricas["f1_por_gas"].items()}
    peor, mejor = min(f1, key=f1.get), max(f1, key=f1.get)
    texto = (f"Reconoce mejor <b>{mejor}</b> (F1 {decimal(f1[mejor], 2)}) y peor <b>{peor}</b> "
             f"(F1 {decimal(f1[peor], 2)}).")
    errores = confusiones_principales(metricas["matriz_confusion"])
    if errores:
        texto += " Las confusiones más frecuentes: " + "; ".join(
            f"<b>{real}</b> → {pred} ({veces(n)}, {pct:.0f}% de ese gas)" for real, pred, n, pct in errores) + "."
    texto += (" <b>En planta:</b> las predicciones del gas que peor se reconoce, y las de los gases con los que se "
              "confunde, deberían confirmarse con otra medida antes de actuar.")
    nota(texto, titulo="Interpretación")
    with st.expander("Qué métrica mirar y por qué", icon=":material/help:"):
        st.markdown(
            "- **Accuracy:** porcentaje de aciertos. Con clases desbalanceadas puede esconder un gas que falla siempre.\n"
            "- **F1 de un gas:** combina *precision* (cuando dice ese gas, ¿acierta?) y *recall* (de las veces que "
            "había ese gas, ¿cuántas lo ve?).\n"
            "- **Macro-F1:** la media del F1 de los gases presentes en el test, todos con el mismo peso. Es la métrica "
            "principal del proyecto: no detectar un gas poco frecuente puede ser igual de grave.")

# ------------------------------------------------------------ ROC y umbral
elif vista == VISTAS[1]:
    X_test, y_test = separar_xy(test, config.get("columnas"))  # las mismas variables que al entrenar
    if hasattr(pipeline, "decision_function"):
        puntuaciones = pipeline.decision_function(X_test)
    else:
        puntuaciones = pipeline.predict_proba(X_test)
    y_test = y_test.to_numpy()

    curvas = {}
    for posicion, codigo in enumerate(pipeline.classes_):
        reales = y_test == codigo
        if 0 < reales.sum() < len(reales):
            falsos, aciertos, cortes = roc_curve(reales, puntuaciones[:, posicion])
            curvas[GAS_NAMES[int(codigo)]] = (falsos, aciertos, cortes, reales)
    if not curvas:
        st.info("Con este test no se pueden dibujar curvas ROC: hacen falta al menos dos gases.")
        st.stop()

    izquierda, derecha = st.columns([3, 2], gap="large")
    with derecha:
        # Primero el gas más difícil (menor AUC): es donde el umbral importa de verdad
        por_dificultad = sorted(curvas, key=lambda g: auc(curvas[g][0], curvas[g][1]))
        gas = st.selectbox("Gas que quieres detectar", por_dificultad, key="lab_roc_gas",
                           help="Ordenados del más difícil al más fácil de separar.")
        objetivo = st.slider("Detectar al menos este % de sus mediciones", 50, 100, 90, 1, key="lab_roc_objetivo")
    falsos, aciertos, cortes, reales = curvas[gas]
    punto = int(np.argmax(aciertos >= objetivo / 100))
    with izquierda:
        fig = go.Figure()
        for g in t.ORDEN_GASES:
            if g in curvas:
                f, a = curvas[g][0], curvas[g][1]
                fig.add_trace(go.Scatter(
                    x=f, y=a, mode="lines", name=f"{g} · AUC {decimal(auc(f, a), 2)}",
                    line=dict(color=t.COLORES_GAS[g], width=3.5 if g == gas else 1.5),
                    opacity=1 if g == gas else 0.45,
                    hovertemplate="Falsas alarmas %{x:.1%}<br>Detección %{y:.1%}<extra>" + g + "</extra>"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Al azar",
                                 line=dict(color=t.TEXTO_APAGADO, dash="dash"), hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[falsos[punto]], y=[aciertos[punto]], mode="markers", name="Umbral elegido",
                                 marker=dict(size=15, color=t.FONDO, line=dict(color=t.TEXTO, width=3)),
                                 hoverinfo="skip"))
        fig.update_layout(title="Curvas ROC (cada gas contra el resto)",
                          xaxis=dict(title="Falsas alarmas (FPR)", range=[-0.02, 1.02]),
                          yaxis=dict(title="Detección (TPR)", range=[-0.02, 1.03]),
                          legend=dict(x=0.98, y=0.03, xanchor="right", yanchor="bottom"))
        grafico(fig, alto=500, alt="Curvas ROC de cada gas contra el resto")
    with derecha:
        detectadas = int(round(aciertos[punto] * reales.sum()))
        alarmas = int(round(falsos[punto] * (~reales).sum()))
        a, b = st.columns(2)
        a.metric("Detectadas", f"{miles(detectadas)} / {miles(reales.sum())}", border=True)
        b.metric("Se escapan", miles(reales.sum() - detectadas), border=True)
        a.metric("Falsas alarmas", miles(alarmas), border=True)
        precision = detectadas / (detectadas + alarmas) if detectadas + alarmas else 0
        b.metric("Alarmas ciertas", f"{precision:.0%}", border=True)
        nota(f"Para detectar al menos el <b>{objetivo}%</b> del {gas.lower()} hay que aceptar "
             f"<b>{miles(alarmas)}</b> falsas alarmas. Con un gas peligroso se prefiere no dejar escapar ninguno; "
             "si parar la línea es caro, se baja la exigencia.", titulo="La decisión")
    st.caption("El AUC va de 0,5 (azar) a 1 (separa perfectamente). El umbral se aplica a la puntuación del modelo "
               "para **un** gas y no cambia las predicciones de la matriz. Aquí se explora sobre el propio test: "
               "en producción habría que fijarlo con un lote de validación anterior.")

# ------------------------------------------------------- ajustar parámetros
elif vista == VISTAS[2]:
    entrenamiento = config["lotes_train"]
    if len(entrenamiento) < 2:
        st.info("Para ajustar parámetros hacen falta al menos **2 lotes de entrenamiento**: el último se reserva "
                "para validar.")
        st.stop()
    ajuste, validacion = entrenamiento[:-1], entrenamiento[-1]
    st.markdown(f"**Validación temporal sin tocar el test:** se aprende con los lotes **{lista_lotes(ajuste)}**, "
                f"se elige el valor en el lote **{validacion}** y solo después se mira el test "
                f"(**{lista_lotes(config['lotes_test'])}**).")
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    with c1:
        parametro = st.segmented_control("Parámetro a explorar", list(BARRIDOS[config["modelo"]]),
                                         default=list(BARRIDOS[config["modelo"]])[0], required=True,
                                         key=f"lab_barrido_param_{config['modelo']}")
    with c2:
        lanzar = st.button("Buscar el mejor", type="primary", icon=":material/search:", width="stretch")

    firma = str((config, parametro, version))
    if lanzar:
        filas = []
        valores_barrido = BARRIDOS[config["modelo"]][parametro]
        barra = st.progress(0.0)
        try:
            for i, valor in enumerate(valores_barrido):
                barra.progress(i / len(valores_barrido), text=f"Probando {parametro} = {texto_valor(valor)}...")
                prueba = {**config, "params": {**config["params"], parametro: valor},
                          "lotes_train": ajuste, "lotes_test": [validacion]}
                _, m, s = clasificador(prueba, version)
                filas.append({"valor": valor, "macro_f1": m["macro_f1"], "accuracy": m["accuracy"], "segundos": s})
            st.session_state.lab_barrido = (firma, filas)
        except ValueError as error:
            st.warning(str(error), title="No se ha podido completar la búsqueda")
        barra.empty()

    guardado = st.session_state.get("lab_barrido")
    if not guardado or guardado[0] != firma:
        st.info("Pulsa **Buscar el mejor**. Cada valor es un entrenamiento.", icon=":material/info:")
        st.stop()

    filas = guardado[1]
    mejor_fila = max(filas, key=lambda f: f["macro_f1"])
    etiquetas = [texto_valor(f["valor"]) for f in filas]
    fig = go.Figure(go.Bar(
        x=etiquetas, y=[f["macro_f1"] for f in filas], text=[decimal(f["macro_f1"]) for f in filas],
        textposition="outside", cliponaxis=False,
        marker=dict(color=[t.CIAN if f is mejor_fila else t.BORDE for f in filas], cornerradius=4),
        hovertemplate=parametro + " = %{x}<br>macro-F1 %{y:.3f}<extra></extra>"))
    fig.update_layout(title=f"Macro-F1 en el lote de validación ({validacion}) · en cian, el elegido",
                      xaxis=dict(title=parametro, type="category"), yaxis=dict(range=[0, 1.1]), bargap=0.4)
    grafico(fig, alto=360, alt="Macro-F1 de validación para cada valor del parámetro")

    elegido = {**config, "params": {**config["params"], parametro: mejor_fila["valor"]}}
    with st.spinner("Comprobando el valor elegido en el test..."):
        _, m_nuevo, _ = clasificador(elegido, version)
    cambio = m_nuevo["macro_f1"] - metricas["macro_f1"]
    a, b, c = st.columns(3)
    a.metric("Valor elegido en validación", f"{parametro} = {texto_valor(mejor_fila['valor'])}", border=True)
    b.metric("Macro-F1 en test · antes", decimal(metricas["macro_f1"]), border=True)
    c.metric("Macro-F1 en test · con el elegido", decimal(m_nuevo["macro_f1"]), f"{cambio:+.3f}", border=True)
    if cambio > 0.005:
        lectura = "El valor elegido en validación <b>también mejora en el test</b>."
    elif cambio < -0.005:
        lectura = ("El mejor valor en validación <b>empeora en el test</b>. Es lo que provoca la deriva: lo óptimo "
                   "en un lote no tiene por qué serlo en el siguiente.")
    else:
        lectura = "En el test <b>no hay una diferencia apreciable</b>: no compensa cambiar este parámetro."
    nota(lectura + " Si eliges el valor mirando el test, el resultado saldrá demasiado optimista.",
         titulo="Qué nos dice", color=t.NARANJA)

# --------------------------------------------------- comparar experimentos
else:
    historial = pd.DataFrame([e for e in st.session_state.lab_experimentos if e["Tarea"] == CLASIFICAR])
    historial = historial.dropna(axis=1, how="all").drop(columns="Tarea")
    historial.insert(0, "Nº", range(1, len(historial) + 1))

    c1, c2 = st.columns([3, 1], vertical_alignment="center")
    with c1:
        st.markdown("Entrena con otras opciones y aquí se irán acumulando. O compara de golpe los tres "
                    "algoritmos con los lotes y las variables del experimento actual. Para ver cuánto se pierde "
                    "con menos sensores o con PCA, entrena el mismo modelo cambiando solo **Variables**.")
    with c2:
        if st.button("Comparar los 3", icon=":material/compare_arrows:", width="stretch"):
            with st.spinner("Entrenando los tres algoritmos..."):
                for otro in MODELOS:
                    variables = {k: config[k] for k in ("columnas", "pca") if k in config}  # las mismas
                    entrenar_experimento({"modelo": otro, "params": {}, "lotes_train": config["lotes_train"],
                                          "lotes_test": config["lotes_test"], **variables}, True)
            st.rerun()

    st.dataframe(historial, hide_index=True, width="stretch", column_config={
        "Modelo": st.column_config.TextColumn(width="medium"),
        "Macro-F1": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f"),
        "Accuracy": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f"),
        "Segundos": st.column_config.NumberColumn(format="%.1f s")})

    comparables = historial[historial["Test"] == lista_lotes(config["lotes_test"])]
    st.markdown(f"**Calidad frente a coste** · solo experimentos evaluados en el test "
                f"{lista_lotes(config['lotes_test'])}")
    fig = go.Figure(go.Scatter(
        x=comparables["Segundos"], y=comparables["Macro-F1"], mode="markers+text",
        text=[f"#{n} {m}" for n, m in zip(comparables["Nº"], comparables["Modelo"])], textposition="top center",
        marker=dict(size=16, color=t.CIAN, line=dict(color=t.FONDO, width=2)),
        customdata=comparables[["Train", "Parámetros", "Ponderado", "Variables"]],
        hovertemplate="%{text}<br>Train %{customdata[0]} · %{customdata[1]} · ponderado: %{customdata[2]}"
                      "<br>%{customdata[3]}"
                      "<br>macro-F1 %{y:.3f} en %{x:.1f} s<extra></extra>"))
    margen = max(float(comparables["Segundos"].max()), 1.0)
    fig.update_layout(xaxis=dict(title="Segundos (entrenar y evaluar)", range=[-0.15 * margen, 1.2 * margen]),
                      yaxis=dict(title="Macro-F1", range=[max(0, comparables["Macro-F1"].min() - 0.1),
                                                          min(1.08, comparables["Macro-F1"].max() + 0.1)]))
    grafico(fig, alto=420, alt="Macro-F1 frente al tiempo de cada experimento")
    ganador = comparables.loc[comparables["Macro-F1"].idxmax()]
    nota(f"En este test, el mejor macro-F1 es el del experimento <b>#{ganador['Nº']}</b> "
         f"({ganador['Modelo']}, train {ganador['Train']}): <b>{decimal(ganador['Macro-F1'])}</b>. "
         "Lo ideal está arriba a la izquierda. Pero elegir el ganador mirando el test da un resultado optimista, "
         "y una ventaja pequeña en un test pequeño no demuestra que un modelo sea mejor.",
         titulo="Interpretación")
    a, b = st.columns([1, 1])
    with a:
        st.download_button("Descargar la tabla (CSV)", historial.to_csv(index=False).encode("utf-8"),
                           "experimentos_smartnose.csv", "text/csv", icon=":material/download:")
    with b:
        if st.button("Vaciar la tabla", icon=":material/delete:"):
            st.session_state.lab_experimentos = []
            st.rerun()
