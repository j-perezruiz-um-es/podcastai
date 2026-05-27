"""
validador_aprendizaje.py — Validacion estructural de recursos de aprendizaje
=============================================================================
Validacion sin LLM: comprueba que el JSON generado tenga la forma correcta
para cada tipo de recurso (tarjetas, test). No valida el resumen (es texto).

No usa LLM para evitar depender de un segundo modelo y reducir latencia.
Solo comprueba invariantes estructurales que el LLM podria violar.
"""


class AgenteValidadorAprendizaje:
    """
    Valida la estructura de los recursos generados por AgenteGeneradorAprendizaje.
    """

    def validar(self, tipo: str, contenido) -> dict:
        """
        Valida el contenido segun su tipo.

        Devuelve:
          {es_valido: bool, motivo: str, contenido_corregido}
          contenido_corregido: version filtrada/corregida o el original si es valido
        """
        if tipo == "tarjetas":
            return self._validar_tarjetas(contenido)
        elif tipo == "test":
            return self._validar_test(contenido)
        elif tipo == "resumen":
            return self._validar_resumen(contenido)
        else:
            return {"es_valido": False, "motivo": f"Tipo desconocido: {tipo}", "contenido_corregido": contenido}

    # ─────────────────────────────────────────────────────────────────
    # Validadores por tipo
    # ─────────────────────────────────────────────────────────────────

    def _validar_tarjetas(self, contenido) -> dict:
        if not isinstance(contenido, list) or len(contenido) == 0:
            return {
                "es_valido": False,
                "motivo": "El generador no devolvio una lista de tarjetas.",
                "contenido_corregido": [],
            }

        validas = []
        for t in contenido:
            if (
                isinstance(t, dict)
                and isinstance(t.get("frente"), str)
                and isinstance(t.get("dorso"), str)
                and t["frente"].strip()
                and t["dorso"].strip()
            ):
                validas.append(t)

        if not validas:
            return {
                "es_valido": False,
                "motivo": "Ninguna tarjeta tiene la estructura {frente, dorso} correcta.",
                "contenido_corregido": [],
            }

        return {
            "es_valido": True,
            "motivo": f"{len(validas)} tarjetas validas.",
            "contenido_corregido": validas,
        }

    def _validar_test(self, contenido) -> dict:
        if not isinstance(contenido, list) or len(contenido) == 0:
            return {
                "es_valido": False,
                "motivo": "El generador no devolvio una lista de preguntas.",
                "contenido_corregido": [],
            }

        validas = []
        for p in contenido:
            if not isinstance(p, dict):
                continue
            opciones = p.get("opciones", [])
            correcta = p.get("correcta", "")
            if (
                isinstance(p.get("pregunta"), str)
                and p["pregunta"].strip()
                and isinstance(opciones, list)
                and len(opciones) == 4
                and isinstance(correcta, str)
                and correcta.upper() in ("A", "B", "C", "D")
            ):
                # Normalizar correcta a mayusculas
                p["correcta"] = correcta.upper()
                validas.append(p)

        if not validas:
            return {
                "es_valido": False,
                "motivo": "Ninguna pregunta tiene la estructura correcta.",
                "contenido_corregido": [],
            }

        return {
            "es_valido": True,
            "motivo": f"{len(validas)} preguntas validas.",
            "contenido_corregido": validas,
        }

    def _validar_resumen(self, contenido) -> dict:
        if not isinstance(contenido, str) or len(contenido.strip()) < 50:
            return {
                "es_valido": False,
                "motivo": "El resumen esta vacio o es demasiado corto.",
                "contenido_corregido": contenido,
            }
        return {
            "es_valido": True,
            "motivo": "Resumen con longitud suficiente.",
            "contenido_corregido": contenido,
        }
