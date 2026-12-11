# SmartNose

Proyecto final de Analítica de Datos para la Industria (Universidad de Deusto, curso 2026-27). Grupo 15.

Una nariz electrónica reconoce gases con 16 sensores químicos, pero con el tiempo los sensores envejecen y su señal
cambia (deriva). Nuestra pregunta es: **¿hasta cuándo podemos fiarnos de una nariz electrónica?** Queremos ver cuándo
empieza a fallar un modelo que reconoce gases y si reentrenarlo con datos nuevos recupera el rendimiento.

El proyecto tiene tres partes que usan el mismo código de `src/`:

- **Notebook** (`notebooks/SmartNose_Analysis.ipynb`): es el informe. Tiene la preparación de los datos, el análisis
  exploratorio, los experimentos, los resultados y las conclusiones, con las decisiones explicadas.
- **App de Streamlit** (`app/`): para explorar los datos, ver la deriva y entrenar y comparar modelos.
- **API de BentoML** (`api/`): sirve el modelo final en local. La app le pide las predicciones por HTTP.

## Dataset

**Gas Sensor Array Drift Dataset at Different Concentrations** (UCI Machine Learning Repository, id 270). Es la versión
*con* concentraciones: en UCI hay otra del mismo experimento que no las tiene.

- Página: https://archive.ics.uci.edu/dataset/270/gas+sensor+array+drift+dataset+at+different+concentrations
- Archivo exacto que usamos: https://archive.ics.uci.edu/static/public/270/gas+sensor+array+drift+dataset+at+different+concentrations.zip
- DOI: [10.24432/C5MK6M](https://doi.org/10.24432/C5MK6M). Licencia CC BY 4.0.
- Contenido: 13.910 mediciones de 6 gases (acetona, acetaldehído, etanol, etileno, amoníaco y tolueno), 16 sensores con
  8 variables cada uno (128 en total) y 10 lotes recogidos a lo largo de 36 meses.

UCI no pone número de versión. Lo descargamos el 25/11/2026 y los archivos `.dat` del zip tienen fecha 23/10/2013. Para
asegurar que se usa exactamente la misma versión, `data/checksums.txt` guarda el SHA-256 de los 10 archivos, y
`scripts/download_data.py` los comprueba cada vez que descarga: si alguno no coincide, se para y avisa.

Los datos no están en el repositorio: se descargan con el script (ver abajo). Si la web de UCI no responde, se puede
bajar el zip a mano desde el enlace de arriba y pasárselo al script: `python scripts/download_data.py ruta/al/archivo.zip`.

En [data/README.md](data/README.md) está el formato de los archivos, los recuentos por lote y cómo comprobamos qué gas
es cada código (el texto de UCI y sus propias tablas no coinciden).

## Cómo ejecutarlo

Hace falta **Git y Python 3.12**. Las versiones de todas las librerías están fijadas en `requirements.txt`. Lo hemos
probado en Windows y el notebook también en Google Colab.

### 1. Crear el entorno (solo la primera vez)

En una terminal (PowerShell):

    git clone https://github.com/IRIA-PICO/SmartNose.git
    cd SmartNose
    py -3.12 -m venv nose
    nose\Scripts\Activate.ps1
    pip install -r requirements.txt

- En macOS o Linux: `python3.12 -m venv nose` y `source nose/bin/activate`.
- La instalación tarda unos minutos. Con el entorno activado sale `(nose)` al principio de la línea.
- Si PowerShell no deja activar el entorno: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` y se
  vuelve a activar (solo afecta a esa terminal).
- Si la carpeta está dentro de OneDrive y la instalación da errores de rutas o de archivos bloqueados, es mejor clonar
  el proyecto fuera de OneDrive.

Todos los comandos de abajo se lanzan desde la raíz del proyecto y con el entorno `nose` activado.

### 2. Arrancar la app y la API con una sola orden

    python scripts/run_app.py

El script hace todo lo necesario y abre la app en el navegador:

1. Si faltan, descarga los datos, crea la tabla limpia y entrena el modelo final (solo la primera vez, unos minutos).
2. Busca un puerto libre para la API: el 3000 o, si está ocupado, el siguiente libre.
3. Arranca la API de BentoML y espera a que responda.
4. Arranca la app de Streamlit ya conectada a esa API.

Para pararlo todo, `Ctrl+C` en esa terminal.

### 3. Lo mismo, paso a paso

1. Descargar los datos y comprobar los hashes: `python scripts/download_data.py`
2. Crear la tabla limpia (`data/processed/gas_drift.parquet`): `python -m src.data_loader`
3. Entrenar y guardar el modelo final: `python scripts/train_final_model.py`. Se guarda en el almacén de modelos de
   BentoML (`bentoml models list`), que es lo que usa la API, y una copia en `models/smartnose_pipeline.joblib` para el
   notebook y la app. Más detalles en [models/README.md](models/README.md).
4. API, en una terminal: `bentoml serve api.service:SmartNoseAPI` (queda en http://localhost:3000)
5. App, en otra terminal: `streamlit run app/Home.py` (se abre en http://localhost:8501)

Si el puerto 3000 lo usa otro programa, se arranca la API en otro puerto y se le dice a la app dónde está con la
variable `SMARTNOSE_API_URL`, en la misma terminal en la que se lanza la app:

    bentoml serve api.service:SmartNoseAPI --port 3123      # terminal 1
    $env:SMARTNOSE_API_URL = "http://localhost:3123"        # terminal 2 (PowerShell)
    streamlit run app/Home.py

En macOS o Linux: `SMARTNOSE_API_URL=http://localhost:3123 streamlit run app/Home.py`.

### 4. Notebook

- **En Colab:** abrir `notebooks/SmartNose_Analysis.ipynb` desde GitHub
  ([enlace directo](https://colab.research.google.com/github/IRIA-PICO/SmartNose/blob/main/notebooks/SmartNose_Analysis.ipynb))
  y ejecutar todo. La primera celda clona el repositorio, instala `requirements.txt` y descarga los datos. Si Colab pide
  reiniciar el entorno después de instalar, se reinicia y se vuelve a ejecutar desde el principio.
- **En local:** abrirlo con el entorno `nose` (en VS Code, `Ctrl+Shift+P`, *Python: Select Interpreter* y el de la
  carpeta `nose`) y ejecutar todo. La primera celda descarga los datos si no están.

La primera vez tarda bastante, sobre todo las secciones 4 y 6, que entrenan muchos modelos. La sección 7 arranca la API
en el puerto 3123 y la apaga al final.

### 5. Tests

    python -m pytest

Comprueban la carga de datos, el preprocesado, el análisis exploratorio, el entrenamiento, la deriva, la API y el
script de arranque. Los que necesitan los datos reales se saltan si no se han descargado.

## Qué hay en el repositorio

    notebooks/   el notebook (informe del proyecto)
    src/         todo el código de datos, análisis y modelos (lo usan el notebook, la app y la API)
    app/         la app de Streamlit: Home.py, las 4 páginas de pages/ y las piezas comunes de components/
    api/         el servicio de BentoML
    scripts/     descargar los datos, entrenar el modelo final y arrancar la app con la API
    tests/       tests con pytest
    data/        checksums.txt y la explicación del dataset (los datos se descargan aquí)
    models/      la explicación del modelo final (el modelo se genera aquí)
    .streamlit/  el tema de la app
    requirements.txt, bentofile.yaml, pytest.ini

Dentro de `src/`:

| Archivo | Qué hace |
|---|---|
| `contracts.py` | Constantes comunes: rutas, nombres de los gases, orden de las 128 variables, semilla y configuración del modelo final |
| `data_loader.py` | Lee los 10 archivos, comprueba la calidad y guarda la tabla limpia |
| `preprocessing.py` | Separar por lotes (avisa si se entrena con el futuro), log firmada y escalado, selección de sensores |
| `exploratory_analysis.py` | Recuentos, calidad, estadísticas, atípicos, correlaciones, PCA, deriva por sensor e importancia de sensores |
| `eda_plots.py` | Gráficos de Plotly del análisis exploratorio para la app |
| `training.py` | `entrenar()` para el gas y `entrenar_concentracion()` para la concentración |
| `evaluation.py` | Métricas: accuracy, F1 macro, F1 de cada gas y matriz de confusión |
| `drift_analysis.py` | Evolución lote a lote con las 4 estrategias (fijo, reentrenado, reciente y ponderado) y detector de anomalías |
| `optimizacion.py` | Ajuste de parámetros, curvas ROC, reducción de sensores y PCA, umbral de confianza |
| `api_client.py` | Cliente que habla con la API |

## Experimentos y dónde verlos

| Experimento | Notebook | App |
|---|---|---|
| E1: comparar regresión logística, Random Forest y SVM | sección 4 | Model Lab |
| E2: entrenar con los primeros lotes y medir la caída en los siguientes | sección 5 | Drift Monitor |
| E3: modelo fijo frente a modelo reentrenado | sección 6 | Drift Monitor |
| Ampliación: avisar de la deriva sin conocer el gas real | secciones 5.3 a 5.5 | Drift Monitor (Detector de cambio) |
| Extra: usar menos sensores o PCA | sección 4.5 | Sensor Explorer y Model Lab (Variables) |
| Extra: estimar la concentración | secciones 4.7 y 6.5 | Model Lab ("Cuánto hay") y Drift Monitor |
| Despliegue del modelo final | secciones 6.6 y 7 | Live Prediction |

## La app

1. **Sensor Explorer:** filtrar las mediciones por gas, lote, sensor y concentración, y ver cómo responde cada sensor a
   cada gas. Incluye el análisis exploratorio (PCA, correlaciones, atípicos, deriva por sensor y selección de sensores).
2. **Drift Monitor:** cómo cambia el rendimiento del modelo lote a lote con las 4 estrategias, un semáforo de
   fiabilidad, la conclusión y varias vistas para investigar la deriva (por gas, por lote, coste, detector de cambio y
   concentración).
3. **Model Lab:** elegir algoritmo, parámetros, lotes y sensores, entrenar, ver la matriz de confusión, las curvas ROC y
   el umbral, ajustar parámetros con validación temporal y comparar experimentos. También estima la concentración.
4. **Live Prediction:** elegir una medición del dataset o subir un CSV, mandarlo a la API y ver el gas predicho.

Debajo de cada gráfico hay una nota que explica cómo leerlo y qué supondría en una planta. La primera vez que se calcula
la deriva tarda (con el SVM, medio minuto; con la regresión logística, varios minutos), pero se guarda en la caché y
luego es inmediato. Más detalles de cómo está hecha en [app/README.md](app/README.md).

## La API

- `POST /predict` recibe `{"features": [128 números]}` (de `feature_1` a `feature_128`, sin escalar, porque el modelo ya
  incluye el preprocesado) y devuelve `gas`, `gas_name`, `probabilidades` y `aviso_fuera_de_rango`.
- `probabilidades` va siempre vacío porque el SVM final no las calcula. `aviso_fuera_de_rango` es `True` si algún valor
  se sale del mínimo o del máximo de los lotes 1 a 9 (con los que se entrenó). Indica una medición poco habitual, no
  que el modelo vaya a fallar.
- Si la medición no son 128 números válidos, responde con un error 400 y un mensaje claro.
- `POST /info` dice qué versión del modelo usa, con qué lotes se entrenó y su resultado en el lote 10. La app lo usa para
  comprobar que en esa dirección está nuestra API y no otro programa.
- Con la API encendida, en http://localhost:3000 hay una página de BentoML para probar las peticiones a mano.
- `bentoml build` empaqueta la API con el modelo según `bentofile.yaml`, y `bentoml serve smartnose_api:latest` la
  arranca desde ese paquete.

## Criterios que hemos seguido

- Se respeta el orden temporal: se entrena con lotes anteriores y se evalúa en posteriores, nunca con una división
  aleatoria. Lo mismo al ajustar parámetros (validación hacia delante) y al elegir sensores.
- El preprocesado (log firmada y escalado) va dentro del `Pipeline` y se ajusta solo con los datos de entrenamiento.
- Usamos el F1 macro y el F1 de cada gas, no solo la accuracy, porque las clases no están equilibradas. En los lotes sin
  tolueno (3, 4 y 5) el F1 macro se calcula con los gases presentes.
- No eliminamos atípicos: muchos son respuestas a concentraciones altas o la propia deriva.
- Distinguimos la deriva de los cambios en la mezcla de gases y en la concentración entre lotes.
- Semilla fija (`RANDOM_STATE = 42`), versiones fijadas, rutas relativas y caché en Streamlit.

## Resultados principales

- El SVM es el que mejor F1 macro tiene al comparar los tres modelos (0,874 en el lote 4), y la elección se mantiene con
  validación.
- Un SVM entrenado con los lotes 1 a 3 y sin actualizar se hunde con el tiempo: F1 macro medio de 0,592 en los lotes 5
  a 10 y 0,362 en el lote 8.
- Reentrenarlo antes de cada lote sube esa media a 0,799. Pasa lo mismo con los otros dos modelos, aunque no ayuda en
  todos los lotes.
- No hemos encontrado una señal fiable que avise de la deriva sin conocer el gas real.
- El modelo final (SVM con los lotes 1 a 9) saca un F1 macro de 0,704 en el lote 10.

Las conclusiones completas y las limitaciones están en la sección 8 del notebook.

## Versión entregada

La versión entregada es la etiqueta `v1.0-final` del repositorio, del 19 de diciembre de 2026. No hay commits después
de esa fecha.
