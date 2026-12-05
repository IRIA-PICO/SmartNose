"""Tests del script de arranque (scripts/run_app.py): la elección del puerto de la API.

Responsable: Persona 4 (Ane).
Funciones públicas: ninguna (tests de pytest).
"""
import socket

import scripts.run_app as arranque


def test_puerto_ocupado_detecta_un_programa_escuchando():
    with socket.socket() as servidor:
        servidor.bind(("127.0.0.1", 0))  # el sistema da un puerto libre
        servidor.listen()
        puerto = servidor.getsockname()[1]
        assert arranque.puerto_ocupado(puerto) is True
    assert arranque.puerto_ocupado(puerto) is False  # al cerrarlo, queda libre


def test_si_el_3000_esta_ocupado_elige_el_siguiente_libre(monkeypatch):
    monkeypatch.setattr(arranque, "api_disponible", lambda url: False)
    monkeypatch.setattr(arranque, "puerto_ocupado", lambda puerto: puerto in (3000, 3001))
    assert arranque.elegir_puerto() == (3002, False)


def test_si_nuestra_api_ya_esta_encendida_la_reutiliza(monkeypatch):
    monkeypatch.setattr(arranque, "api_disponible", lambda url: url == "http://localhost:3004")
    monkeypatch.setattr(arranque, "puerto_ocupado", lambda puerto: True)
    assert arranque.elegir_puerto() == (3004, True)
