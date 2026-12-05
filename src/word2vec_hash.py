"""Función de inicialización que Gensim referencia al guardar y cargar el modelo."""

import zlib


def stable_hash(text):
    """Hash determinista para inicializar los vectores de gensim."""
    return zlib.crc32(text.encode("utf-8"))
