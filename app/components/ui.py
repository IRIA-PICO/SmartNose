"""Piezas de interfaz reutilizables de SmartNose (cabeceras, tarjetas, notas...).

Responsable: Persona 3 (Iria).

Idea general: cada función devuelve o pinta un trozo de HTML con clases CSS
("sn-tarjeta", "sn-kpi"...). El aspecto de esas clases se define UNA vez en
ESTILO_CSS, así todas las páginas se ven iguales.

Uso típico al principio de cada página:

    from components.ui import configurar_pagina, cabecera
    configurar_pagina("Sensor Explorer", "🔬")
    cabecera("01 · Exploración", "Sensor Explorer", "Texto de introducción")
"""
from pathlib import Path

import streamlit as st

from components import theme as t

CARPETA_ASSETS = Path(__file__).resolve().parents[1] / "assets"

ESTILO_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,700;9..40,800&display=swap');

:root {{
  --sn-fondo: {t.FONDO};
  --sn-tarjeta: {t.TARJETA};
  --sn-borde: {t.BORDE};
  --sn-texto: {t.TEXTO};
  --sn-suave: {t.TEXTO_SUAVE};
  --sn-apagado: {t.TEXTO_APAGADO};
  --sn-cian: {t.CIAN};
  --sn-naranja: {t.NARANJA};
  --sn-verde: {t.VERDE};
}}

/* Fondo con "estrellas" de colores, como en las diapositivas */
[data-testid="stAppViewContainer"] {{
  background:
    radial-gradient(1.5px 1.5px at 8% 12%, rgba(79,201,240,.55), transparent 60%),
    radial-gradient(1.5px 1.5px at 22% 78%, rgba(255,111,168,.45), transparent 60%),
    radial-gradient(1.5px 1.5px at 37% 34%, rgba(255,212,92,.40), transparent 60%),
    radial-gradient(1.5px 1.5px at 58% 8%, rgba(181,140,255,.45), transparent 60%),
    radial-gradient(1.5px 1.5px at 71% 63%, rgba(182,240,106,.40), transparent 60%),
    radial-gradient(1.5px 1.5px at 86% 22%, rgba(255,138,76,.45), transparent 60%),
    radial-gradient(1.5px 1.5px at 93% 88%, rgba(79,201,240,.40), transparent 60%),
    radial-gradient(1.5px 1.5px at 48% 92%, rgba(239,235,227,.30), transparent 60%),
    radial-gradient(900px 500px at 85% -10%, rgba(79,201,240,.07), transparent 70%),
    var(--sn-fondo);
  background-attachment: fixed;
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stMainBlockContainer"] {{ padding-top: 2.2rem; max-width: 1320px; }}

/* Barra lateral */
[data-testid="stSidebar"] {{ border-right: 1px solid var(--sn-borde); }}
[data-testid="stSidebarNav"] a span {{ font-weight: 500; }}

/* Títulos con la tipografía de la presentación */
h1, h2, h3 {{ letter-spacing: -0.02em; font-weight: 800 !important; }}

/* ---- Cabecera de página: "SMARTNOSE ........ 01 · DATASET" ---- */
.sn-barra {{
  display: flex; justify-content: space-between; align-items: center;
  font-size: .72rem; font-weight: 700; letter-spacing: .28em;
  text-transform: uppercase; color: var(--sn-texto); margin-bottom: 1.2rem;
}}
.sn-barra .sn-seccion {{ color: var(--sn-cian); }}
.sn-titulo {{
  font-size: clamp(2rem, 4vw, 3rem); font-weight: 800; line-height: 1.05;
  letter-spacing: -0.03em; color: var(--sn-texto); margin: 0 0 .5rem 0;
}}
.sn-titulo em {{ font-style: normal; color: var(--sn-naranja); }}
.sn-subtitulo {{ color: var(--sn-suave); font-size: 1.05rem; max-width: 60ch; margin: 0; }}

/* ---- Portada (Home) ---- */
.sn-eyebrow {{
  font-size: .72rem; font-weight: 700; letter-spacing: .28em;
  text-transform: uppercase; color: var(--sn-cian);
}}
.sn-hero {{
  font-size: clamp(3.4rem, 9vw, 6.8rem); font-weight: 800; line-height: .92;
  letter-spacing: -0.045em; color: var(--sn-texto); margin: .6rem 0 1rem 0;
}}
.sn-hero span {{ color: var(--sn-cian); }}
.sn-pregunta {{ font-size: 1.35rem; color: var(--sn-texto); max-width: 28ch; line-height: 1.35; }}

/* ---- Títulos de sección ---- */
.sn-h2 {{
  display: flex; align-items: baseline; gap: .8rem;
  font-size: 1.35rem; font-weight: 800; color: var(--sn-texto);
  margin: 2.2rem 0 .9rem 0; letter-spacing: -0.02em;
}}
.sn-h2 .sn-num {{ font-size: .75rem; letter-spacing: .2em; color: var(--sn-cian); font-weight: 700; }}

/* ---- Tarjetas genéricas ---- */
.sn-tarjeta {{
  background: linear-gradient(180deg, rgba(255,255,255,.02), rgba(255,255,255,0)), var(--sn-tarjeta);
  border: 1px solid var(--sn-borde); border-radius: 14px;
  padding: 1.1rem 1.2rem; height: 100%;
}}

/* ---- KPI: línea de color arriba + número grande (diapositiva 2) ---- */
.sn-kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 14px; }}
.sn-kpi {{ position: relative; padding-top: .9rem; min-width: 0; container-type: inline-size; }}
/* la línea de color se "dibuja" de izquierda a derecha al aparecer */
.sn-kpi::before {{
  content: ""; position: absolute; top: 0; left: 0; right: 0; height: 2px; border-radius: 2px;
  background: linear-gradient(90deg, var(--kpi-color, var(--sn-cian)) 55%, transparent);
  transform-origin: left; animation: sn-linea .9s .15s cubic-bezier(.2,.7,.2,1) both;
}}
.sn-kpi .valor {{ font-size: 2.6rem; font-weight: 800; line-height: 1; color: var(--sn-texto); letter-spacing: -0.03em;
  overflow-wrap: anywhere; }}
/* valores con palabras (por ejemplo, el nombre de un gas): más pequeños para que quepan */
.sn-kpi .valor.texto {{ font-size: clamp(1.2rem, 13cqi, 1.85rem); line-height: 1.1; letter-spacing: -0.02em;
  overflow-wrap: break-word; }}
.sn-kpi .etiqueta {{ color: var(--sn-suave); font-size: .85rem; margin-top: .45rem; }}
.sn-kpi .detalle {{ color: var(--sn-apagado); font-size: .75rem; margin-top: .15rem; }}

/* ---- Pasos "cómo funciona" ---- */
.sn-pasos {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 14px; }}
.sn-paso .num {{ color: var(--sn-cian); font-weight: 700; font-size: .8rem; letter-spacing: .15em; }}
.sn-paso .nombre {{ color: var(--sn-texto); font-weight: 700; font-size: 1.05rem; margin: .35rem 0 .3rem 0; }}
.sn-paso .texto {{ color: var(--sn-suave); font-size: .9rem; line-height: 1.45; }}

/* ---- Tarjetas de módulo con su estado ---- */
.sn-modulo .cabeza {{ display: flex; flex-direction: column; align-items: flex-start; gap: .55rem; }}
.sn-modulo .nombre {{ font-weight: 700; font-size: 1.1rem; color: var(--sn-texto); }}
.sn-modulo {{ min-height: 205px; }}
.sn-modulo .texto {{ color: var(--sn-suave); font-size: .88rem; margin: .5rem 0 .6rem 0; line-height: 1.45; }}
.sn-modulo .quien {{ color: var(--sn-apagado); font-size: .75rem; }}
.sn-estado {{
  display: inline-flex; align-items: center; gap: .4rem; white-space: nowrap;
  font-size: .72rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
  padding: .22rem .6rem; border-radius: 999px; border: 1px solid currentColor;
}}
.sn-estado::before {{
  content: ""; width: 7px; height: 7px; border-radius: 50%;
  background: currentColor; box-shadow: 0 0 8px currentColor;
}}
.sn-estado.ok {{ color: var(--sn-verde); }}
.sn-estado.dev {{ color: var(--sn-cian); }}
.sn-estado.pend {{ color: var(--sn-naranja); }}

/* ---- Línea de tiempo de fiabilidad: un "sensor" por lote ---- */
.sn-pista {{ overflow-x: auto; padding: .6rem .8rem; }}
.sn-fila {{
  display: grid; grid-template-columns: 140px repeat(var(--n), minmax(66px, 1fr));
  align-items: center; min-width: calc(140px + var(--n) * 66px);
}}
.sn-fila .rotulo {{ font-size: .85rem; font-weight: 700; color: var(--sn-texto);
  border-left: 3px solid var(--c); padding-left: .6rem; }}
.sn-fila .lote {{ font-size: .66rem; font-weight: 700; letter-spacing: .16em; text-transform: uppercase;
  color: var(--sn-apagado); text-align: center; }}
.sn-nodo {{ position: relative; display: flex; flex-direction: column; align-items: center; padding: .55rem 0; }}
.sn-nodo::before {{ content: ""; position: absolute; left: 0; right: 0; top: calc(.55rem + 20px);
  height: 2px; background: var(--sn-borde); }}
.sn-nodo .bola {{
  position: relative; width: 42px; height: 42px; border-radius: 50%; display: grid; place-items: center;
  font-weight: 800; font-size: 1.05rem; color: var(--e); background: var(--sn-fondo);
  border: 2px solid var(--e); box-shadow: 0 0 14px -2px var(--e), inset 0 0 12px -6px var(--e);
}}
.sn-nodo .val {{ font-size: .85rem; font-weight: 700; color: var(--sn-texto); margin-top: .3rem; }}
.sn-nodo .est {{ font-size: .6rem; letter-spacing: .06em; text-transform: uppercase; color: var(--sn-suave); }}

/* ---- Veredicto: la conclusión principal de la pantalla ---- */
.sn-veredicto {{
  border: 1px solid var(--sn-borde); border-radius: 16px; padding: 1.2rem 1.4rem;
  background: radial-gradient(600px 200px at 0% 0%, rgba(79,201,240,.12), transparent 70%), var(--sn-tarjeta);
  margin: .6rem 0 1rem 0;
}}
.sn-veredicto .tit {{ font-size: .68rem; font-weight: 700; letter-spacing: .24em; text-transform: uppercase;
  color: var(--sn-cian); }}
.sn-veredicto .frase {{ font-size: 1.35rem; font-weight: 800; color: var(--sn-texto); line-height: 1.35;
  margin: .35rem 0 .6rem 0; }}
.sn-veredicto ul {{ margin: 0; padding-left: 1.1rem; color: var(--sn-suave); line-height: 1.6; font-size: .93rem; }}
.sn-veredicto b {{ color: var(--sn-texto); }}

/* ---- Chips de gases con punto brillante ---- */
.sn-chips {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.sn-chip {{
  display: inline-flex; align-items: center; gap: .45rem; font-size: .85rem;
  padding: .3rem .75rem; border-radius: 999px; border: 1px solid var(--sn-borde);
  color: var(--sn-texto); background: rgba(255,255,255,.02);
}}
.sn-chip {{ transition: border-color .25s, background .25s, transform .25s; }}
.sn-chip:hover {{ border-color: var(--c); background: color-mix(in srgb, var(--c) 10%, transparent); transform: translateY(-2px); }}
.sn-chip i {{ width: 9px; height: 9px; border-radius: 50%; background: var(--c); box-shadow: 0 0 10px var(--c);
  animation: sn-respirar 3.2s ease-in-out infinite; animation-delay: var(--retraso, 0s); }}

/* ---- Notas de interpretación ---- */
.sn-nota {{
  border-left: 3px solid var(--nota-color, var(--sn-cian));
  background: rgba(79,201,240,.05); border-radius: 0 10px 10px 0;
  padding: .75rem 1rem; color: var(--sn-suave); font-size: .92rem; line-height: 1.5;
  margin: .4rem 0 1rem 0;
}}
.sn-nota b {{ color: var(--sn-texto); }}
.sn-nota .tit {{ display: block; font-size: .68rem; font-weight: 700; letter-spacing: .2em;
  text-transform: uppercase; color: var(--nota-color, var(--sn-cian)); margin-bottom: .25rem; }}

/* ---- Etiqueta pequeña tipo "FILTROS" en la barra lateral ---- */
.sn-etiqueta {{ font-size: .7rem; font-weight: 700; letter-spacing: .24em;
  text-transform: uppercase; color: var(--sn-cian); margin: .4rem 0 .2rem 0; }}

/* Pestañas (st.tabs) con subrayado cian, como la navegación de las diapositivas */
/* (el color del subrayado sale de primaryColor en .streamlit/config.toml) */
[data-testid="stTab"] p {{ font-weight: 600; font-size: .95rem; }}
.st-key-sn_pestanas [role="tablist"] {{ flex-wrap: wrap; row-gap: .15rem; overflow: visible; }}
.st-key-sn_pestanas [role="tab"] {{ transition: color .2s; }}

/* Contenedores con borde (st.container(border=True)) como tarjetas */
[data-testid="stVerticalBlockBorderWrapper"] {{ background: rgba(22,27,39,.55); border-radius: 14px; }}

/* Botones de navegación (st.page_link) */
[data-testid="stPageLink"] a {{ border: 1px solid var(--sn-borde); border-radius: 10px; }}
[data-testid="stPageLink"] a {{ transition: border-color .25s, background .25s; }}
[data-testid="stPageLink"] a:hover {{ border-color: var(--sn-cian); background: rgba(79,201,240,.06); }}

/* ================= Movimiento =================
   Todo aparece con un fundido suave hacia arriba; las tarjetas se elevan al pasar el ratón.
   Si el sistema pide "reducir movimiento", se desactiva todo (al final). */
@keyframes sn-entrar {{ from {{ opacity: 0; transform: translateY(12px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes sn-linea {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
@keyframes sn-respirar {{ 0%, 100% {{ transform: scale(1); opacity: .85; }} 50% {{ transform: scale(1.35); opacity: 1; }} }}
@keyframes sn-latido {{ 0%, 100% {{ box-shadow: 0 0 4px currentColor; }} 50% {{ box-shadow: 0 0 12px currentColor; }} }}
@keyframes sn-degradado {{ from {{ background-position: 0% 50%; }} to {{ background-position: 300% 50%; }} }}
@keyframes sn-flotar {{
  0%, 100% {{ transform: translate(0, 0); }}
  33% {{ transform: translate(var(--dx, 12px), calc(var(--dy, 10px) * -1)); }}
  66% {{ transform: translate(calc(var(--dx, 12px) * -.6), var(--dy, 10px)); }}
}}
@keyframes sn-onda {{ from {{ transform: scale(.35); opacity: .9; }} to {{ transform: scale(1.9); opacity: 0; }} }}

.sn-barra, .sn-titulo, .sn-subtitulo, .sn-h2, .sn-tarjeta, .sn-nota, .sn-veredicto, .sn-kpi, .sn-chips, .sn-olfato > div {{
  animation: sn-entrar .55s cubic-bezier(.2,.7,.2,1) both;
}}
.sn-titulo {{ animation-delay: .05s; }}
.sn-subtitulo {{ animation-delay: .1s; }}
/* las tarjetas de una fila entran una detrás de otra */
.sn-kpis > :nth-child(2), .sn-pasos > :nth-child(2), .sn-olfato > :nth-child(2) {{ animation-delay: .07s; }}
.sn-kpis > :nth-child(3), .sn-pasos > :nth-child(3) {{ animation-delay: .14s; }}
.sn-kpis > :nth-child(4), .sn-pasos > :nth-child(4) {{ animation-delay: .21s; }}
.sn-kpis > :nth-child(5), .sn-pasos > :nth-child(5) {{ animation-delay: .28s; }}

.sn-paso, .sn-modulo {{ transition: transform .25s ease, border-color .25s ease, box-shadow .25s ease; }}
.sn-paso:hover, .sn-modulo:hover {{
  transform: translateY(-4px); border-color: rgba(79,201,240,.5);
  box-shadow: 0 14px 34px -16px rgba(79,201,240,.45);
}}
.sn-estado::before {{ animation: sn-latido 2.4s ease-in-out infinite; }}

/* "Nose" de la portada con los colores de los 6 gases, desplazándose despacio */
.sn-hero span {{
  background: linear-gradient(90deg, {t.COLORES_GAS["Amoníaco"]}, {t.COLORES_GAS["Etileno"]}, {t.COLORES_GAS["Etanol"]},
    {t.COLORES_GAS["Acetaldehído"]}, {t.COLORES_GAS["Tolueno"]}, {t.COLORES_GAS["Acetona"]}, {t.COLORES_GAS["Amoníaco"]});
  background-size: 300% 100%; -webkit-background-clip: text; background-clip: text; color: transparent;
  animation: sn-degradado 14s linear infinite;
}}
/* "moléculas" de colores que flotan detrás del título */
.sn-portada {{ position: relative; }}
.sn-moleculas {{ position: absolute; inset: -10px 0 0 0; pointer-events: none; z-index: 0; }}
.sn-moleculas i {{
  position: absolute; left: var(--x); top: var(--y); width: var(--t, 8px); height: var(--t, 8px); border-radius: 50%;
  background: var(--c); box-shadow: 0 0 14px var(--c), 0 0 2px var(--c); opacity: .75;
  animation: sn-flotar var(--d, 9s) ease-in-out infinite;
}}
.sn-portada > :not(.sn-moleculas) {{ position: relative; z-index: 1; }}

/* ---- Resultado de Live Prediction: el gas "olido" con ondas de su color ---- */
.sn-olfato {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; }}
.sn-olfato > div {{
  min-width: 0; border: 1px solid var(--sn-borde); border-radius: 16px; padding: 1.1rem 1.2rem;
  container-type: inline-size; overflow: hidden;
  background: radial-gradient(420px 180px at 0% 0%, color-mix(in srgb, var(--c) 16%, transparent), transparent 70%),
              var(--sn-tarjeta);
}}
.sn-olfato .principal {{ display: flex; align-items: center; gap: 1.3rem;
  border-color: color-mix(in srgb, var(--c) 45%, var(--sn-borde)); }}
.sn-olfato .tit {{ font-size: .68rem; font-weight: 700; letter-spacing: .22em; text-transform: uppercase; color: var(--c); }}
.sn-olfato .nombre {{ font-size: clamp(1.25rem, 9.5cqi, 2.2rem); font-weight: 800; line-height: 1.1;
  letter-spacing: -0.02em; color: var(--sn-texto); margin: .3rem 0 .25rem 0; overflow-wrap: break-word; }}
.sn-olfato .sub {{ color: var(--sn-apagado); font-size: .8rem; }}
.sn-ondas {{ position: relative; flex: 0 0 64px; height: 64px; display: grid; place-items: center; }}
.sn-ondas i {{ position: absolute; inset: 0; border-radius: 50%; border: 2px solid var(--c);
  animation: sn-onda 2.4s cubic-bezier(.2,.6,.3,1) infinite; }}
.sn-ondas i:nth-child(2) {{ animation-delay: .8s; }}
.sn-ondas i:nth-child(3) {{ animation-delay: 1.6s; }}
.sn-ondas b {{ width: 18px; height: 18px; border-radius: 50%; background: var(--c);
  box-shadow: 0 0 18px var(--c), 0 0 4px var(--c); }}

@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{ animation: none !important; transition: none !important; }}
}}
</style>
"""


def configurar_pagina(titulo, icono="🔬"):
    """Primera llamada de cada página: título de pestaña, ancho, logo, CSS y plantilla de gráficos."""
    st.set_page_config(
        page_title=f"{titulo} · SmartNose",
        page_icon=str(CARPETA_ASSETS / "icono.svg"),
        layout="wide",
    )
    st.logo(str(CARPETA_ASSETS / "logo.svg"), size="large",
            icon_image=str(CARPETA_ASSETS / "icono.svg"))
    st.html(ESTILO_CSS)
    t.registrar_plantilla_plotly()


def cabecera(seccion, titulo, subtitulo=""):
    """Cabecera de página: barra "SMARTNOSE · sección", título grande y subtítulo.

    En el título puedes resaltar una palabra en naranja con <em>palabra</em>.
    """
    st.html(
        f'<div class="sn-barra"><span>SmartNose</span>'
        f'<span class="sn-seccion">{seccion}</span></div>'
        f'<h1 class="sn-titulo">{titulo}</h1>'
        f'<p class="sn-subtitulo">{subtitulo}</p>'
    )


def titulo_seccion(texto, numero=""):
    """Título de un bloque dentro de la página, con un número opcional ("01")."""
    st.html(f'<div class="sn-h2"><span class="sn-num">{numero}</span>{texto}</div>')


def fila_kpis(kpis):
    """Pinta una fila de indicadores.

    kpis es una lista de diccionarios, por ejemplo:
        [{"valor": "13.910", "etiqueta": "mediciones", "detalle": "...", "color": "#4FC9F0"}]
    """
    tarjetas = ""
    for kpi in kpis:
        color = kpi.get("color", t.CIAN)
        detalle = kpi.get("detalle", "")
        # con letras (un nombre de gas, "Acierto"...) el número grande no cabe: va más pequeño
        clase = "valor texto" if sum(c.isalpha() for c in str(kpi["valor"])) > 3 else "valor"
        tarjetas += (
            f'<div class="sn-kpi" style="--kpi-color:{color}">'
            f'<div class="{clase}">{kpi["valor"]}</div>'
            f'<div class="etiqueta">{kpi["etiqueta"]}</div>'
            f'<div class="detalle">{detalle}</div></div>'
        )
    st.html(f'<div class="sn-kpis">{tarjetas}</div>')


def nota(texto, titulo="Cómo leerlo", color=None):
    """Caja de interpretación debajo de un gráfico. Admite <b>negritas</b> en HTML."""
    color = color or t.CIAN
    st.html(
        f'<div class="sn-nota" style="--nota-color:{color}">'
        f'<span class="tit">{titulo}</span>{texto}</div>'
    )


def chips_gases(gases=None):
    """Fila de "chips" con el color de cada gas (sirve de leyenda)."""
    gases = gases or t.ORDEN_GASES
    chips = ""
    for numero, gas in enumerate(gases):
        chips += (f'<span class="sn-chip" style="--c:{t.COLORES_GAS[gas]};--retraso:{numero * .45:.2f}s">'
                  f'<i></i>{gas}</span>')
    st.html(f'<div class="sn-chips">{chips}</div>')


def moleculas():
    """HTML de las "moléculas" de colores que flotan detrás del título de la portada (decorativas)."""
    # (gas, posición x, posición y, tamaño, duración, desplazamiento x, desplazamiento y)
    puntos = [("Amoníaco", "62%", "8%", 9, 11, 16, 12), ("Etanol", "88%", "30%", 7, 9, 12, 16),
              ("Etileno", "74%", "62%", 11, 13, 18, 10), ("Acetaldehído", "82%", "95%", 6, 8, 10, 14),
              ("Tolueno", "93%", "80%", 8, 12, 14, 9), ("Acetona", "70%", "2%", 6, 10, 12, 12)]
    return '<div class="sn-moleculas" aria-hidden="true">' + "".join(
        f'<i style="--c:{t.COLORES_GAS[gas]};--x:{x};--y:{y};--t:{tam}px;--d:{dur}s;--dx:{dx}px;--dy:{dy}px"></i>'
        for gas, x, y, tam, dur, dx, dy in puntos) + "</div>"


def resultado_gas(predicho, real, acierto):
    """Resultado de una predicción: el gas que "huele" el modelo, con ondas de su color, y el gas real."""
    color_predicho = t.COLORES_GAS.get(predicho, t.TEXTO_APAGADO)
    color_real = t.COLORES_GAS.get(real, t.TEXTO_APAGADO)
    estado = ('<span class="sn-estado ok">Acierto</span>' if acierto
              else '<span class="sn-estado pend">Fallo</span>')
    st.html(
        '<div class="sn-olfato">'
        f'<div class="principal" style="--c:{color_predicho}">'
        '<div class="sn-ondas" aria-hidden="true"><i></i><i></i><i></i><b></b></div>'
        f'<div><span class="tit">La nariz huele</span><div class="nombre">{predicho}</div>'
        '<div class="sub">gas predicho por el modelo</div></div></div>'
        f'<div style="--c:{color_real}"><span class="tit">Gas real</span><div class="nombre">{real}</div>'
        f'{estado}</div>'
        '</div>'
    )


def etiqueta(texto):
    """Rótulo pequeño en mayúsculas (útil en la barra lateral)."""
    st.html(f'<div class="sn-etiqueta">{texto}</div>')


def grafico(figura, alto=None, alt=None, key=None):
    """Muestra un gráfico de Plotly respetando NUESTRA plantilla.

    Importante: theme=None evita que Streamlit sustituya nuestros colores
    por los suyos.
    """
    if alto is not None:
        figura.update_layout(height=alto)
    st.plotly_chart(figura, theme=None, config={"displaylogo": False}, alt=alt, key=key)


def linea_fiabilidad(lotes, filas):
    """Un "semáforo" por lote para cada estrategia.

    filas es una lista de (nombre, color, celdas), y celdas una lista (una por lote) de
    diccionarios {"valor": "0,87", "estado": "Fiable", "icono": "✓", "color": "#B6F06A"}.
    El estado va con color, icono y texto, para que no dependa solo del color.
    """
    columnas = f'style="--n:{len(lotes)}"'
    cabeza = "".join(f'<div class="lote">Lote {lote}</div>' for lote in lotes)
    html = f'<div class="sn-fila" {columnas}><div></div>{cabeza}</div>'
    for nombre, color, celdas in filas:
        nodos = "".join(
            f'<div class="sn-nodo" style="--e:{c["color"]}"><div class="bola">{c["icono"]}</div>'
            f'<div class="val">{c["valor"]}</div><div class="est">{c["estado"]}</div></div>'
            for c in celdas
        )
        html += (f'<div class="sn-fila" {columnas}>'
                 f'<div class="rotulo" style="--c:{color}">{nombre}</div>{nodos}</div>')
    st.html(f'<div class="sn-tarjeta sn-pista">{html}</div>')


def veredicto(frase, puntos, titulo="Veredicto"):
    """Caja destacada con la conclusión y las decisiones que se desprenden de ella."""
    lista = "".join(f"<li>{p}</li>" for p in puntos)
    st.html(f'<div class="sn-veredicto"><span class="tit">{titulo}</span>'
            f'<div class="frase">{frase}</div><ul>{lista}</ul></div>')
