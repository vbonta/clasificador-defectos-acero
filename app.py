"""
Clasificador de defectos superficiales en acero laminado en caliente
Proyecto final — Machine Learning 2026 — Victor Bonta

Despliegue con Streamlit de una CNN entrenada sobre la
NEU Surface Defect Database (6 clases, 1.800 imágenes de 200x200 px).
"""

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

# ----------------------------------------------------------------------
# Configuración de la página
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Clasificador de defectos en acero",
    page_icon="🔩",
    layout="wide",
)

RUTA_MODELO = "cnn_defectos_acero_seleccionado.keras"

# Orden de las clases: el mismo en que fueron codificadas al entrenar.
# Ese orden determina a qué clase corresponde cada índice de la salida softmax.
CLASES = ["crazing", "inclusion", "patches",
          "pitted_surface", "rolled-in_scale", "scratches"]

NOMBRES = {
    "crazing":         "Agrietamiento",
    "inclusion":       "Inclusión de material",
    "patches":         "Parches o manchas",
    "pitted_surface":  "Superficie con picaduras",
    "rolled-in_scale": "Cascarilla incrustada",
    "scratches":       "Rayas o arañazos",
}

DESCRIPCIONES = {
    "crazing":         "Red de grietas finas sobre la superficie del material.",
    "inclusion":       "Material extraño incrustado durante la fabricación.",
    "patches":         "Zonas de tonalidad o textura distinta al resto.",
    "pitted_surface":  "Superficie con cavidades o picaduras localizadas.",
    "rolled-in_scale": "Óxido adherido y aplastado durante el laminado.",
    "scratches":       "Marcas lineales producidas por abrasión.",
}


# ----------------------------------------------------------------------
# Carga del modelo
# ----------------------------------------------------------------------
@st.cache_resource
def cargar_modelo():
    """Carga el modelo una sola vez y lo mantiene en memoria entre ejecuciones."""
    return keras.models.load_model(RUTA_MODELO)


modelo = cargar_modelo()
ALTO, ANCHO = modelo.input_shape[1], modelo.input_shape[2]


# ----------------------------------------------------------------------
# Preprocesamiento e inferencia
# ----------------------------------------------------------------------
def preprocesar(imagen_pil):
    """Convierte una imagen PIL en el tensor que espera el modelo.

    IMPORTANTE: no se divide por 255. El modelo incluye una capa
    Rescaling(1./255) en su arquitectura, de modo que normaliza
    internamente. Dividir aquí produciría valores en el rango 0-0,004
    y predicciones erráticas.
    """
    img = imagen_pil.convert("RGB")          # garantiza 3 canales
    img = img.resize((ANCHO, ALTO))          # resolución de entrenamiento
    arr = np.asarray(img, dtype="float32")   # valores 0-255
    return np.expand_dims(arr, axis=0)       # (1, alto, ancho, 3)


def clasificar(imagen_pil):
    """Devuelve el vector de probabilidades de las seis clases."""
    return modelo.predict(preprocesar(imagen_pil), verbose=0)[0]


# ----------------------------------------------------------------------
# Interfaz
# ----------------------------------------------------------------------
st.title("Clasificador de defectos superficiales en acero")
st.caption(
    "CNN entrenada sobre la NEU Surface Defect Database · "
    "6 categorías · 422.086 parámetros · F1 macro de 0,92 en validación"
)

with st.sidebar:
    st.header("Sobre el modelo")
    st.write(
        "Red neuronal convolucional de 4 bloques (32 → 64 → 128 → 256 filtros), "
        "con GlobalAveragePooling2D, capa densa de 128 neuronas y Dropout de 0,40."
    )
    st.subheader("Categorías")
    for c in CLASES:
        st.markdown(f"**{NOMBRES[c]}**  \n{DESCRIPCIONES[c]}")
    st.divider()
    st.caption(
        "El modelo fue entrenado con imágenes de laboratorio en escala de grises "
        "a 200×200 px. Fotografías tomadas en otras condiciones pueden clasificarse "
        "de forma incorrecta: la aplicación demuestra el flujo de inferencia, "
        "no la exactitud del modelo."
    )

archivo = st.file_uploader(
    "Sube una fotografía de una superficie metálica",
    type=["jpg", "jpeg", "png", "bmp"],
)

if archivo is None:
    st.info("Selecciona una imagen para ejecutar la clasificación.")
else:
    imagen = Image.open(archivo)
    probabilidades = clasificar(imagen)

    orden = np.argsort(probabilidades)[::-1]
    clase_top = CLASES[orden[0]]
    confianza_top = float(probabilidades[orden[0]])

    col1, col2 = st.columns([1, 1.2])

    with col1:
        st.image(imagen, caption=archivo.name, use_container_width=True)

    with col2:
        st.subheader(NOMBRES[clase_top])
        st.caption(DESCRIPCIONES[clase_top])
        st.metric("Confianza", f"{confianza_top:.1%}")
        st.divider()

        st.write("**Distribución de probabilidad**")
        for i in orden:
            st.write(f"{NOMBRES[CLASES[i]]} — {probabilidades[i]:.1%}")
            st.progress(float(probabilidades[i]))

    with st.expander("Detalle técnico del procesamiento"):
        st.write(
            f"""
            1. **Entrada:** {imagen.size[0]}×{imagen.size[1]} px, modo `{imagen.mode}`
            2. **convert("RGB"):** garantiza 3 canales
            3. **resize:** {ANCHO}×{ALTO} px, la resolución de entrenamiento
            4. **float32:** valores 0–255, sin normalizar
            5. **expand_dims:** forma final `(1, {ALTO}, {ANCHO}, 3)`
            6. **Rescaling(1./255):** aplicado **dentro** del modelo
            7. **Salida softmax:** {len(CLASES)} probabilidades que suman
               {probabilidades.sum():.4f}
            """
        )
