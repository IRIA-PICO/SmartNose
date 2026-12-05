"""Colores, fuentes y plantilla de gráficos de SmartNose.

Responsable: Persona 3 (Iria).
Todo sale de la presentación del Grupo 15. Si quieres cambiar un color,
cámbialo SOLO aquí y se actualiza en toda la app. Los colores de los gases están en
src/eda_plots.py, porque también los usa el notebook.
"""
import plotly.graph_objects as go
import plotly.io as pio

from src.eda_plots import COLORES_GAS  # colores de los gases: un solo sitio para la app y el notebook
from src.exploratory_analysis import ORDEN_GASES  # orden de los códigos: 1 Acetona ... 6 Tolueno

FONDO = "#0B0D13"
FONDO_PANEL = "#10141E"
TARJETA = "#161B27"
BORDE = "#262C3A"
REJILLA = "#232937"
TEXTO = "#EFEBE3"
TEXTO_SUAVE = "#AEB6C6"
TEXTO_APAGADO = "#6B7385"
CIAN = "#4FC9F0"
NARANJA = "#FF8A4C"
VERDE = "#B6F06A"

ROJO = "#FF5C6C"
AMARILLO = "#FFD45C"

# Colores de las 4 estrategias de deriva (paleta comprobada para daltonismo sobre el fondo oscuro).
# Además del color, cada una tiene su símbolo y su tipo de línea.
ESTRATEGIAS = {
    "fijo": {"nombre": "Modelo fijo", "color": "#E8743B", "simbolo": "circle", "linea": "solid",
             "texto": "Se entrena una vez y no se vuelve a tocar."},
    "reentrenado": {"nombre": "Reentrenado", "color": "#1FA8D8", "simbolo": "square", "linea": "solid",
                    "texto": "Antes de cada lote aprende de todos los anteriores."},
    "reciente": {"nombre": "Solo reciente", "color": "#9A6BF0", "simbolo": "diamond", "linea": "dash",
                 "texto": "Antes de cada lote aprende solo de los 3 anteriores."},
    "ponderado": {"nombre": "Ponderado", "color": "#6FAE2E", "simbolo": "triangle-up", "linea": "dot",
                  "texto": "Usa todos los anteriores y da más peso a los recientes."},
}

FUENTE = "DM Sans, Helvetica, Arial, sans-serif"


ESCALA_CIAN = [[0.0, TARJETA], [0.5, "#1F6F8F"], [1.0, CIAN]]
# Para mapas con números encima: el extremo es más oscuro para que el texto blanco se lea
ESCALA_CIAN_TEXTO = [[0.0, TARJETA], [0.5, "#1B5873"], [1.0, "#16809F"]]
ESCALA_DIVERGENTE_TEXTO = [[0.0, "#B4561F"], [0.5, TARJETA], [1.0, "#16809F"]]
ESCALA_DIVERGENTE = [[0.0, NARANJA], [0.5, TARJETA], [1.0, CIAN]]


def registrar_plantilla_plotly():
    """Crea la plantilla "smartnose" de Plotly y la deja como predeterminada.

    Así cada gráfico sale ya con fondo transparente, la fuente DM Sans y
    la rejilla discreta, sin repetir esa configuración en cada página.
    """
    eje = dict(
        automargin=True,
        gridcolor=REJILLA,
        zerolinecolor=BORDE,
        linecolor=BORDE,
        tickfont=dict(color=TEXTO_SUAVE, size=12),
        title=dict(font=dict(color=TEXTO_SUAVE, size=13)),
    )
    plantilla = go.layout.Template(
        layout=dict(
            font=dict(family=FUENTE, color=TEXTO, size=13),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            colorway=list(COLORES_GAS.values()),
            xaxis=eje,
            yaxis=eje,
            legend=dict(font=dict(color=TEXTO_SUAVE), bgcolor="rgba(0,0,0,0)", itemsizing="constant"),
            hoverlabel=dict(bgcolor=TARJETA, bordercolor=BORDE,
                            font=dict(family=FUENTE, color=TEXTO)),
            margin=dict(l=10, r=10, t=30, b=10),
            title=dict(font=dict(size=15, color=TEXTO)),
        )
    )
    pio.templates["smartnose"] = plantilla
    pio.templates.default = "smartnose"
