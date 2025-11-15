"""
app.py
Funcionalidad del prototipo:
- Detecta líneas y circunferencias en la imagen suministrada.
- Refina la detección para seleccionar el aro grande (círculo principal) usando un ROI
- Guarda imágenes de salida y un archivo de texto con las coordenadas detectadas.

Instrucciones:
- Colocar la imagen proporcionada en la misma carpeta o indicar su ruta con la variable `dir_imagen`.
- Ejecutar: py app.py (trabajar con python 3.12)
- Al ejecutarse el codigo, se guardan los resultados en la carpeta ./salida por defecto.
"""

import cv2
import numpy as np
from pathlib import Path


# Configuración
dir_imagen = Path("./imagen.png")
salida = Path("./salida")
salida.mkdir(parents=True, exist_ok=True)

# Nombre de archivos de salida
sal_lineas = salida / "Hough_lineas_detectadas.png"
sal_circulos = salida / "Hough_circulos_detectados.png"
sal_centro_marcado = salida / "Hough_centro_circulos_marcados.png"
sal_refinada = salida / "Hough_circulos_refinados.png"
sal_coordenadas = salida / "Hough_coordenadas_detectadas.txt"


# Funciones auxiliares
def clamp(v, a, b):
    return max(a, min(b, v))


# Cargamos la imagen
if not dir_imagen.exists():
    raise FileNotFoundError(f"Imagen no encontrada en {dir_imagen}.")

img_color = cv2.imread(str(dir_imagen), cv2.IMREAD_COLOR)
img_gris = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
h, w = img_gris.shape


# Preprocesado

# Aca realizamos un suavizado para reducir ruido y ecualización para mejorar contraste
blur = cv2.GaussianBlur(img_gris, (5,5), 0)
ecualizado = cv2.equalizeHist(blur)

# 1) Detección de líneas (Hough probabilística) - esto nos va a servir para análisis y como apoyo

bordes = cv2.Canny(ecualizado, 50, 150, apertureSize=3)

rho = 1
theta = np.pi/180
limite = 80
long_minima_linea = int(min(w,h) * 0.12)  # relativo al tamaño de la imagen
separacion_maxima_lineas = 10

lineas = cv2.HoughLinesP(bordes, rho, theta, limite, minLineLength=long_minima_linea, maxLineGap=separacion_maxima_lineas)
img_lineas = img_color.copy()
if lineas is not None:
    for linea in lineas:
        x1, y1, x2, y2 = linea[0]
        cv2.line(img_lineas, (x1,y1), (x2,y2), (0,255,0), 2)
cv2.imwrite(str(sal_lineas), img_lineas)


# 2) Detección inicial de circunferencias (búsqueda amplia)
radioMinimo = int(min(h,w) * 0.05)
radioMaximo = int(min(h,w) * 0.6)

circulos = cv2.HoughCircles(ecualizado,
                           cv2.HOUGH_GRADIENT,
                           dp=1.2,
                           minDist=50,
                           param1=100,
                           param2=30,
                           minRadius=radioMinimo,
                           maxRadius=radioMaximo)

img_circulos = img_color.copy()
centros_detectados = []

if circulos is not None:
    circulos = np.uint16(np.around(circulos))
    for i in circulos[0,:]:
        cx, cy, r = int(i[0]), int(i[1]), int(i[2])
        centros_detectados.append((cx, cy, r))
        cv2.circle(img_circulos, (cx,cy), 2, (0,255,0), 3)
        cv2.circle(img_circulos, (cx,cy), r, (255,0,0), 2)

cv2.imwrite(str(sal_circulos), img_circulos)

# Guardamos coordenadas iniciales, si es que las hay
with open(sal_coordenadas, "w") as f:
    f.write(f"Imagen: {dir_imagen.name}\n")
    f.write(f"Dimensiones: width={w}, height={h}\n")
    f.write(f"Busqueda inicial - rango radios: minRadius={radioMinimo}, maxRadius={radioMaximo}\n\n")
    f.write("Centros detectados (x, y, radius):\n")
    for c in centros_detectados:
        f.write(f"{c[0]}, {c[1]}, {c[2]}\n")


# ========================================================================================
# 3) Selección del aro grande y refinamiento (ROI)
#    Estrategia:
#    - Si se detectaron círculos inicialmente, elegir el de mayor radio como candidato.
#    - Definir un ROI centrado en ese candidato con margen y volver a aplicar Hough con parámetros más estrictos.
# ========================================================================================
resultado_refinado = None
if centros_detectados:
    # Elegimos la circunferencia de mayor radio
    candidato = max(centros_detectados, key=lambda x: x[2])
    cx, cy, r = candidato
    # Definimos margen para ROI (en píxeles)
    margen = int(r * 0.6)
    x1 = clamp(cx - r - margen, 0, w-1)
    x2 = clamp(cx + r + margen, 0, w-1)
    y1 = clamp(cy - r - margen, 0, h-1)
    y2 = clamp(cy + r + margen, 0, h-1)

    roi = ecualizado[y1:y2, x1:x2].copy()
    # Ajustamos rango de radios para la ROI (más estricto)
    roi_h, roi_w = roi.shape
    roi_minR = max(3, int(r * 0.6))
    roi_maxR = int(r * 1.4)

    # Aplicamos HoughCircles en ROI con parámetros más estrictos
    roi_circulos = cv2.HoughCircles(roi,
                                   cv2.HOUGH_GRADIENT,
                                   dp=1.2,
                                   minDist=roi_minR,
                                   param1=100,
                                   param2=25,
                                   minRadius=roi_minR,
                                   maxRadius=roi_maxR)

    img_refinada = img_color.copy()
    if roi_circulos is not None:
        roi_circulos = np.uint16(np.around(roi_circulos))
        # Seleccionamos el círculo con mayor radio dentro de la ROI
        best = max(roi_circulos[0,:], key=lambda x: x[2])
        bx, by, br = int(best[0]), int(best[1]), int(best[2])
        # Coordenadas en imagen completa
        final_cx = bx + x1
        final_cy = by + y1
        final_r = br
        resultado_refinado = (final_cx, final_cy, final_r)

        # Dibujamos resultado refinado
        cv2.circle(img_refinada, (final_cx, final_cy), 2, (0,0,255), 4)  # centro
        cv2.circle(img_refinada, (final_cx, final_cy), final_r, (0,0,255), 2)  # circunferencia
        # Guardamos imagen de ROI por referencia 
        cv2.imwrite(str(salida / "Hough_ROI.png"), roi)
        cv2.imwrite(str(sal_refinada), img_refinada)

        # Añadimos al archivo de coordenadas
        with open(sal_coordenadas, "a") as f:
            f.write("\nRefinamiento (ROI) aplicado\n")
            f.write(f"ROI coords: x1={x1}, y1={y1}, x2={x2}, y2={y2}\n")
            f.write(f"Resultado refinado: {final_cx}, {final_cy}, {final_r}\n")
    else:
        with open(sal_coordenadas, "a") as f:
            f.write("\nRefinamiento (ROI) aplicado, pero no se detectó círculo en ROI con parámetros actuales.\n")
else:
    with open(sal_coordenadas, "a") as f:
        f.write("\nNo se detectaron círculos en la búsqueda inicial. Probar ajustar parámetros o mejorar preprocesado.\n")

# 4) Salida en consola de los resultados
print("Resultados guardados en:", salida)
print("1 - Líneas detectadas : ", sal_lineas.name)
print("2 - Círculos detectados (inicial) : ", sal_circulos.name)
print("3 - Centro marcado (inicial / seleccionado) : ", sal_centro_marcado.name, "(si hubo detecciones)")
print("4 - Resultado refinado : ", sal_refinada.name if resultado_refinado else "No hubo resultado refinado")
print("5 - Coordenadas : ", sal_coordenadas.name)


