"""Arranca SmartNose con una sola orden: prepara lo que falte, la API de BentoML y la app de Streamlit.

Responsable: Persona 4 (Ane).
Funciones públicas: puerto_ocupado(puerto), elegir_puerto(), main().
Uso: python scripts/run_app.py      (se para con Ctrl+C, que apaga la API y la app)

Pasos:
    1. Si faltan, descarga los datos, crea la tabla limpia y entrena el modelo final.
    2. Busca un puerto para la API: el 3000 o, si lo usa otro programa, el siguiente libre.
       Si la API de SmartNose ya está encendida en alguno, la reutiliza.
    3. Arranca la API y espera a que responda.
    4. Arranca la app ya apuntando a esa API (variable SMARTNOSE_API_URL), sin configurar nada a mano.
"""
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))  # para poder importar src al ejecutar el script directamente

from src.api_client import api_disponible  # noqa: E402
from src.contracts import BENTO_MODEL_NAME, CLEAN_DATA_PATH, RAW_DIR  # noqa: E402

PUERTOS = range(3000, 3011)  # se prueban del 3000 al 3010
ESPERA_MAXIMA = 120  # segundos que se espera a que arranque la API


def ejecutar(*argumentos):
    """Ejecuta un paso de preparación con el mismo Python de este entorno y para si falla."""
    subprocess.run([sys.executable, *argumentos], cwd=RAIZ, check=True)


def hay_modelo():
    """True si el modelo final ya está guardado en BentoML."""
    import bentoml  # se importa aquí porque tarda unos segundos
    try:
        bentoml.models.get(f"{BENTO_MODEL_NAME}:latest")
        return True
    except bentoml.exceptions.NotFound:
        return False


def preparar():
    """Paso 1: crea solo lo que falte (la primera vez tarda unos minutos; después, nada)."""
    if not (RAW_DIR / "batch1.dat").exists():
        print("[1/4] Descargando los datos...")
        ejecutar("scripts/download_data.py")
    if not CLEAN_DATA_PATH.exists():
        print("[1/4] Creando la tabla limpia...")
        ejecutar("-m", "src.data_loader")
    if not hay_modelo():
        print("[1/4] Entrenando el modelo final...")
        ejecutar("scripts/train_final_model.py")
    print("[1/4] Datos y modelo listos.")


def puerto_ocupado(puerto):
    """True si algún programa está escuchando ya en ese puerto."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as conexion:
        conexion.settimeout(0.5)
        return conexion.connect_ex(("127.0.0.1", puerto)) == 0


def elegir_puerto():
    """Paso 2: devuelve (puerto, ya_encendida).

    Si en algún puerto ya responde la API de SmartNose, se usa esa. Si no, el primero libre.
    """
    for puerto in PUERTOS:
        if api_disponible(f"http://localhost:{puerto}"):
            return puerto, True
    for puerto in PUERTOS:
        if not puerto_ocupado(puerto):
            return puerto, False
    raise SystemExit(f"Los puertos {PUERTOS.start} a {PUERTOS.stop - 1} están ocupados. Cierra algún programa.")


def arrancar_api(puerto, registro):
    """Paso 3: arranca la API en segundo plano y espera a que responda."""
    url = f"http://localhost:{puerto}"
    proceso = subprocess.Popen(
        [sys.executable, "-m", "bentoml", "serve", "api.service:SmartNoseAPI", "--port", str(puerto)],
        cwd=RAIZ, stdout=registro, stderr=subprocess.STDOUT,
    )
    inicio = time.time()
    while time.time() - inicio < ESPERA_MAXIMA:
        if proceso.poll() is not None:  # la API se ha cerrado sola: algo ha fallado
            break
        if api_disponible(url):
            return proceso
        time.sleep(1)
    proceso.terminate()
    registro.seek(0)
    print(registro.read()[-2000:])
    raise SystemExit("La API no ha arrancado. Arriba está el final de su registro.")


def main():
    sys.stdout.reconfigure(line_buffering=True)  # que los mensajes salgan al momento, también en un registro
    print("SmartNose: preparando todo. Para pararlo, pulsa Ctrl+C.\n")
    preparar()

    puerto, ya_encendida = elegir_puerto()
    url = f"http://localhost:{puerto}"
    if puerto != PUERTOS.start and not ya_encendida:
        print(f"[2/4] El puerto {PUERTOS.start} lo usa otro programa: la API irá en el {puerto}.")

    procesos = []
    registro = tempfile.TemporaryFile(mode="w+")  # lo que escribe la API, para no llenar la terminal
    try:
        if ya_encendida:
            print(f"[3/4] La API de SmartNose ya estaba encendida en {url}: se usa esa.")
        else:
            print(f"[3/4] Arrancando la API en {url} (tarda unos segundos)...")
            procesos.append(arrancar_api(puerto, registro))
            print(f"[3/4] API lista en {url}")

        print("[4/4] Abriendo la app en el navegador...\n")
        entorno = dict(os.environ, SMARTNOSE_API_URL=url)  # la app buscará la API en este puerto
        app = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app/Home.py"], cwd=RAIZ, env=entorno)
        procesos.append(app)
        app.wait()
    except KeyboardInterrupt:
        print("\nApagando...")
    finally:
        for proceso in procesos:
            if proceso.poll() is None:
                proceso.terminate()
                proceso.wait()
        registro.close()
        print("SmartNose apagado.")


if __name__ == "__main__":
    main()
