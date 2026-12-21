"""Demo web para el profesor: sube el vídeo de webcam de un examen y revisa las incidencias.

  streamlit run app/app.py
  # desde el móvil (misma red): streamlit run app/app.py --server.address 0.0.0.0

Modo EN DIRECTO con la webcam: python -m src.webcam
"""
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src.procesar_video import procesar_video  # noqa: E402

st.set_page_config(page_title="Examen por webcam", page_icon="📝", layout="wide")
st.title("Examen por webcam")
st.caption("Detecta **móvil**, **auriculares**, **papel**, **mirar a otro lado**, **hablar** y **ausencia** en el vídeo "
           "de la webcam del alumno. El sistema **solo señala**: cada incidencia la revisa y decide el profesor.")

with st.sidebar:
    st.header("Configuración")
    pesos_disp = sorted(str(p.relative_to(RAIZ)) for p in (RAIZ / "weights").glob("*.pt"))
    pesos = st.selectbox("Modelo", pesos_disp + ["yolo11n.pt (referencia COCO: solo móvil)"],
                         help="best.pt = elegido en validación")
    pesos = "yolo11n.pt" if pesos.startswith("yolo11n.pt") else str(RAIZ / pesos)
    usar_pose = st.checkbox("Pose: mirada, ausente y hablar", True)
    stride = st.slider("Procesar 1 de cada N fotogramas", 1, 6, 2, help="Más alto = más rápido, menos fino")
    difuminar = st.checkbox("Difuminar caras", True)
    sin_regla = st.checkbox("Desactivar regla temporal (comparación)", False)
    st.info("Modo en directo: `python -m src.webcam`")

video_sub = st.file_uploader("Vídeo del examen (webcam)", type=["mp4", "mov", "avi", "mkv", "webm"])

if video_sub and st.button("Analizar", type="primary"):
    tmp = Path(tempfile.mkdtemp(prefix="examen_"))
    ruta = tmp / video_sub.name
    ruta.write_bytes(video_sub.getvalue())
    barra = st.progress(0.0, text="Analizando…")
    try:
        res = procesar_video(ruta, pesos, tmp / "salida", stride=stride, usar_pose=usar_pose,
                             difuminar_caras=difuminar, sin_regla_temporal=sin_regla,
                             progreso=lambda f: barra.progress(f, text=f"Analizando… {f:.0%}"))
    except Exception as e:
        st.error(f"No se pudo procesar el vídeo: {e}")
        st.stop()
    barra.empty()
    st.session_state["res"] = res

res = st.session_state.get("res")
if res:
    r, rend = res["resumen"], res["rendimiento"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Incidencias", r["incidencias"])
    c2.metric("Dudosas", r["dudosos"], help="Confianza entre 0,25 y 0,5: revisar con menor prioridad")
    c3.metric("Tiempo sin incidencias", f"{r['pct_sin_incidencias']} %")
    c4.metric("FPS del modelo", rend["fps_modelo"], help=f"Objetivo en directo: {rend['fps_objetivo']}")

    izq, der = st.columns([3, 2])
    with izq:
        st.subheader("Vídeo anotado")
        st.video(res["video_anotado"])
    with der:
        st.subheader("Incidencias")
        if res["avisos"]:
            df = pd.DataFrame(res["avisos"])
            st.dataframe(df[["tipo", "nivel", "inicio_s", "duracion_s", "conf_media"]], hide_index=True,
                         use_container_width=True)
            if r["por_tipo"]:
                st.bar_chart(pd.DataFrame({k: [v["veces"]] for k, v in r["por_tipo"].items()}, index=["veces"]).T)
            st.download_button("Descargar avisos.csv", df.to_csv(index=False), "avisos.csv", "text/csv")
        else:
            st.success("Sin incidencias en este examen.")

    if res["clips"]:
        st.subheader("Clip de cada incidencia")
        cols = st.columns(3)
        for i, (clip, a) in enumerate(zip(res["clips"], res["avisos"])):
            with cols[i % 3]:
                st.markdown(f"{'🔴' if a['nivel'] == 'aviso' else '🟡'} **{a['tipo']}** · {a['inicio_s']} s · {a['duracion_s']} s")
                st.video(clip)
    with st.expander("Resumen y rendimiento (JSON)"):
        st.code(json.dumps({"resumen": r, "rendimiento": rend}, indent=2, ensure_ascii=False), language="json")
