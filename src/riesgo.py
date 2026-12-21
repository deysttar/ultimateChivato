"""Índice de riesgo de copia de un examen (0–100 %) y sus motivos.

NO es una probabilidad de que el alumno haya copiado: es un indicador orientativo para
ordenar qué exámenes revisar primero. La decisión es siempre del docente, mirando las
capturas (sistema de alto riesgo según el RIA: supervisión humana obligatoria).

Cada incidencia aporta un valor c en [0, 1]:

    c = peso[tipo] × (0,6 + 0,4 × min(1, duración / 10 s)) × (0,5 si es dudosa)

y se combinan como "O ruidoso" (cada incidencia es una prueba independiente):

    riesgo = 1 − Π (1 − c)

Así una sola incidencia fuerte (móvil) ya pesa mucho, varias débiles (giros de cabeza)
van sumando poco a poco, y el resultado nunca pasa del 100 %. Los pesos reflejan lo
sospechosa que es cada señal y lo fiable que es su detector; se revisan con validación.
"""
from __future__ import annotations

PESOS = {
    "movil": 0.60,        # objeto prohibido y el detector más fiable
    "papel": 0.50,        # chuleta / apuntes
    "auriculares": 0.45,  # pueden dictarle respuestas
    "ausente": 0.20,      # se levanta del puesto
    "mirada": 0.18,       # girar la cabeza un rato: sospechoso pero frecuente sin copiar
    "hablar": 0.15,       # la boca se mueve (sin audio): muchos falsos positivos
}

MENSAJES = {
    "movil": "Ha mirado o usado el teléfono móvil",
    "papel": "Papel o chuleta a la vista",
    "auriculares": "Lleva auriculares puestos",
    "ausente": "Se ha ausentado del puesto",
    "mirada": "Giro de cabeza sospechoso",
    "hablar": "Parece estar hablando",
}

TITULOS = {
    "movil": "Teléfono móvil", "papel": "Papel", "auriculares": "Auriculares",
    "ausente": "Ausencia", "mirada": "Giro de cabeza", "hablar": "Habla",
}

UMBRALES = (25, 60)  # < 25 bajo · < 60 medio · resto alto


def aporte(tipo: str, duracion_s: float, nivel: str = "aviso") -> float:
    c = PESOS.get(tipo, 0.1) * (0.6 + 0.4 * min(1.0, max(0.0, duracion_s) / 10.0))
    return c * (0.5 if nivel == "dudoso" else 1.0)


def nivel_de(pct: float) -> str:
    return "bajo" if pct < UMBRALES[0] else "medio" if pct < UMBRALES[1] else "alto"


def calcular_riesgo(incidencias: list[dict]) -> dict:
    """incidencias: dicts con tipo, duracion_s y nivel ("aviso" | "dudoso").

    Devuelve {pct, nivel, motivos: [{tipo, titulo, mensaje, veces, dudosas, segundos, aporte_pct}]}
    con los motivos ordenados de más a menos peso."""
    limpio = 1.0
    por_tipo: dict[str, dict] = {}
    for i in incidencias:
        c = aporte(i["tipo"], i.get("duracion_s", 0.0), i.get("nivel", "aviso"))
        limpio *= 1.0 - c
        m = por_tipo.setdefault(i["tipo"], {"limpio": 1.0, "veces": 0, "dudosas": 0, "segundos": 0.0})
        m["limpio"] *= 1.0 - c
        m["dudosas" if i.get("nivel") == "dudoso" else "veces"] += 1
        m["segundos"] += i.get("duracion_s", 0.0)
    pct = round(100 * (1.0 - limpio), 1)
    motivos = [{"tipo": t, "titulo": TITULOS.get(t, t), "mensaje": MENSAJES.get(t, t), "veces": m["veces"],
                "dudosas": m["dudosas"], "segundos": round(m["segundos"], 1),
                "aporte_pct": round(100 * (1.0 - m["limpio"]), 1)}
               for t, m in por_tipo.items()]
    motivos.sort(key=lambda m: m["aporte_pct"], reverse=True)
    return {"pct": pct, "nivel": nivel_de(pct), "motivos": motivos}
