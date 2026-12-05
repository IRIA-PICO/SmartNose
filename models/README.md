# Modelos

**Responsable:** Persona 2 (Lucía Díez).

El modelo final se entrena y se guarda con un script, desde la raíz del proyecto (antes hace falta la tabla limpia,
ver el README principal):

```powershell
python scripts/train_final_model.py
```

El script usa la configuración `MODELO_FINAL` de `src/contracts.py` y guarda el modelo en dos sitios:

- **En el almacén de modelos de BentoML** (`bentoml models list`), con el nombre `smartnose_gas` y una versión nueva cada
  vez. Junto al pipeline guarda los rangos de los lotes 1 a 9 y los metadatos (configuración y resultado en el lote 10).
  Esto es lo que usa la API, y lo que `bentoml build` mete en el paquete.
- **En esta carpeta**, como `smartnose_pipeline.joblib` (ver `MODEL_PATH`), para el notebook y la app.

Los dos son el pipeline completo (preprocesado y modelo), así que se le mandan las 128 features originales sin escalar
nada a mano. Ninguno se sube a git: cada persona ejecuta el script en su ordenador.

## Modelo final

| Dato | Valor |
|---|---|
| Modelo | SVM (`SVC` con C=10 y gamma=0,01) |
| Preprocesado | log firmada y `StandardScaler`, dentro del pipeline |
| Lotes de train | 1 a 9 (10.310 mediciones) |
| Lote de test | 10 (3.600 mediciones) |
| Semilla | `RANDOM_STATE = 42` (en `src/contracts.py`) |
| Resultado en el lote 10 | accuracy 0,709 y F1 macro 0,704 |

Se eligió el SVM porque tenía el mejor F1 macro en E1 (train con los lotes 1 a 3, test en el 4). Los parámetros (C y gamma)
se eligieron con validación hacia delante en los lotes 3 a 9, sin usar el lote 10 (sección 6.6 del notebook). Con los
parámetros de partida el resultado en el lote 10 era de 0,693 de accuracy y 0,694 de F1 macro. Este modelo no ofrece
probabilidades (no tiene `predict_proba`), así que en la API ese campo debe ir como `None`.

El modelo conoce las mediciones de los lotes 1 a 9, así que acertar en ellas no sirve para evaluarlo.

## Cómo cargarlo

```python
from src.training import cargar_modelo

pipeline = cargar_modelo()
prediccion = pipeline.predict([features])  # features: lista de 128 floats en el orden de FEATURE_COLUMNS
```

- Hay que cargarlo desde un código que pueda importar `src`, porque el pipeline usa `log_firmada` de
  `src/preprocessing.py`.
- Se necesitan las mismas versiones de `requirements.txt`.
- Solo se deben cargar archivos joblib generados por el equipo.
