# Clasificador de defectos superficiales en acero

Proyecto final — Machine Learning 2026 — Victor Bonta

Aplicación de despliegue de una red neuronal convolucional que clasifica
defectos superficiales en láminas de acero laminado en caliente.

## El modelo

Entrenado sobre la **NEU Surface Defect Database** (Northeastern University):
1.800 imágenes en escala de grises de 200×200 px, seis clases con 300 imágenes
cada una.

- 4 bloques convolucionales: 32 → 64 → 128 → 256 filtros
- `GlobalAveragePooling2D` + `Dense(128)` + `Dropout(0,40)`
- Salida `softmax` de 6 clases
- 422.086 parámetros
- F1-score macro en validación: 0,92

## Categorías

| Clase | Descripción |
|---|---|
| `crazing` | Agrietamiento fino de la superficie |
| `inclusion` | Material extraño incrustado |
| `patches` | Manchas o parches irregulares |
| `pitted_surface` | Superficie con picaduras |
| `rolled-in_scale` | Cascarilla incrustada durante el laminado |
| `scratches` | Rayas o arañazos |

## Preprocesamiento

La aplicación convierte cada imagen a RGB, la redimensiona a 200×200 y la entrega
al modelo con los valores de píxel en el rango **0–255**. La normalización no se
aplica en la aplicación, porque el modelo incluye una capa `Rescaling(1./255)`
dentro de su arquitectura.

## Ejecución local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitación conocida

El modelo fue entrenado con imágenes de laboratorio en escala de grises bajo
iluminación controlada. Fotografías tomadas en otras condiciones quedan fuera de
la distribución de entrenamiento y pueden clasificarse de forma incorrecta.
