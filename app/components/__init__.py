"""Componentes de interfaz compartidos por todas las páginas de SmartNose.

Responsable: Persona 3 (Iria).
- theme.py: colores, fuente y plantilla de Plotly.
- ui.py: cabeceras, tarjetas, KPIs y notas con el estilo de la presentación.
- datos.py: carga del Parquet (con caché) y nombres legibles de sensores.
"""
import sys
from pathlib import Path

# La app se lanza con "streamlit run app/Home.py": para poder importar src/ se añade la raíz del proyecto
RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))
