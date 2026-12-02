# Detección de Objetos DKC

Proyecto de detección de objetos con YOLOv8 para tres clases: **Aliado**, **Enemigo** y **Protagonista**.

## Archivos y estructura del dataset

El dataset está disponible en Google Drive: [Dataset DKC (ZIP)](https://drive.google.com/file/d/1HZY-x8nXKggkOboJjzTB7XO7pqjjsV4R/view?usp=sharing)

```text
dataset/
└── Dataset DKC/
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── valid/
    │   ├── images/
    │   └── labels/
    ├── test/
    │   ├── images/
    │   └── labels/
    ├── data.yaml
    └── README.roboflow.txt
```

En la sección **Descargar el dataset desde Google Drive** del notebook se descarga el ZIP desde ese enlace con `gdown` hacia `/content/dataset.zip` y luego **Descomprimir el dataset** lo extrae con `unzip -q -o` en `/content/dataset`. El notebook busca automáticamente la carpeta raíz que contiene `train/images`, aunque esté dentro de una subcarpeta.

Una vez detectada la raíz, las rutas quedan como `<dataset_dir>/train/images`, `<dataset_dir>/valid/images` y `<dataset_dir>/test/images`. Con esa base y las clases `Aliado`, `Enemigo` y `Protagonista`, el notebook genera `/content/dataset.yaml`.

El gráfico de proporciones cuenta solo las imágenes originales y deja fuera las variantes con prefijo `aug_`: `train` tiene 1.887, `valid` 536 y `test` 270, cerca de un 70/20/10. Las 1.614 variantes aumentadas entran únicamente a `train`, por lo que el entrenamiento en disco queda con 3.501 imágenes y se reporta aparte sin mover la proporción original de los splits.

## Requisitos

* Python 3.10 o superior; conviene usar Google Colab con GPU T4.
* Librerías instaladas en la primera celda: `ultralytics`, `gdown` y `opencv-python`.
* El resto (`torch`, `numpy`, `matplotlib`, `Pillow`, `scikit-learn`, `google.colab`) ya vienen en el entorno de Colab o se instalan si hace falta.

## Entrenamiento y evaluación

### Configuración y métricas base

Corre las celdas del notebook en orden. Se carga `yolov8s.pt` y se entrena durante 30 épocas (`imgsz=960`, `batch=8`, optimizador `AdamW`, `lr0=0.001`, `cos_lr=True`, `close_mosaic=10`, `patience=20`). Debido al tamaño de imagen de 960 px, conviene ejecutarlo en Google Colab con GPU. El mejor peso queda guardado en:

```text
/content/runs/detect/dkc/weights/best.pt
```

Antes de evaluar en `test`, el notebook calibra el umbral de confianza sobre `valid` buscando alcanzar al menos 95% de precisión global, y usa ese umbral en las métricas detalladas y en la inferencia de imágenes y videos. Luego ejecuta `best_model.val(..., split='test', plots=True)` y calcula precisión, recall, F1 y matriz de confusión con IoU >= 0.5, además de mostrar ejemplos de falsos positivos.

Con `plots=True`, Ultralytics genera el gráfico de evolución por época en `/content/runs/detect/dkc/results.png`, que se muestra en la sección **Gráfico de evolución por época** al terminar el entrenamiento.

### Negativos sintéticos y muestras del 101%

El dataset base no trae etiquetas vacías. En la sección **Negativos sintéticos y fondos**, si el dataset aún no tiene imágenes `synthetic_dkc_scene_*.png` en `train/images` ni archivos en `/content/hard_negatives/images` o `/content/hard_negatives_dkc.zip`, el notebook pedirá subir `hard_negatives_dkc.zip` desde el equipo.

Ese paquete reúne 132 fotogramas sintéticos hechos a partir de láminas de escenarios y fondos, cada uno con su etiqueta YOLO vacía (`.txt`). El notebook valida cada etiqueta y copia los ejemplos a `train` con el prefijo `synthetic_`, evitando duplicados si ya estaban cargados. Son ejemplos de apoyo y no capturas reales; para reducir falsos positivos persistentes conviene sumar capturas del juego sin objetivos y volver a evaluar sin reutilizar `test`.

Como trabajo complementario previo/externo a este notebook, para las imágenes que sirvieron como co-muestra de entrenamiento se adjuntó un video de cómo se completó Donkey Kong Country al 101%. De ese video se extrajeron 216 fotogramas cada 30 segundos: 204 fotogramas etiquetados suman 423 instancias (55 Aliados, 92 Enemigos y 276 Protagonistas), incluyendo 16 escenas negativas con etiquetas vacías. Como una exportación manual previa mezclaba frames cercanos en el tiempo de un mismo video entre `train`, `valid` y `test`, se juntaron todos en `train` para evitar fuga entre splits, dejando el registro de origen, timestamp y clases en su manifiesto y los 12 frames restantes sin etiquetar fuera de los splits (`video_101_review/`). También se corrió `best.pt` sobre los 216 frames para obtener propuestas preliminares (56 cajas en 39 imágenes; las otras 177 con etiqueta vacía significan "sin propuesta", no "sin personajes"), que deben revisarse y corregirse antes de usarlas para entrenar.

## Inferencia con datos nuevos

En **Cargar video desde la carpeta videos**, deja un archivo llamado `video_1` o `video_2` (con extensión `.mp4`, `.avi`, `.mov` o `.mkv`) en `/content/videos` y ajusta `video_name` para elegir cuál procesar. Si quieres subir el archivo desde tu equipo, pon `upload_videos_now = True`; déjalo en `False` si ya está en la carpeta para evitar cargarlo por duplicado en memoria.

Luego, en **Predicciones YOLO + OpenCV con datos nuevos**, puedes agregar imágenes externas en `/content/nuevos_datos` (`.jpg`, `.jpeg`, `.png`, `.bmp` o `.webp`). El video se lee en streaming mostrando el avance cada 100 fotogramas y se guarda en `/content/inferencias/<nombre>_inferido.mp4`, mientras que las imágenes se guardan como `/content/inferencias/<nombre>_inferida.jpg`.

El notebook carga `/content/runs/detect/dkc/weights/best.pt` y dibuja cajas, etiquetas y confianza con OpenCV (`cv2.rectangle` y `cv2.putText`). En video usa `bytetrack.yaml` (`minimum_track_hits = 3`) para filtrar qué cajas se dibujan en pantalla según persistencia entre fotogramas; esto ayuda con detecciones transitorias, pero no reemplaza limpiar datos ni corrige errores recurrentes. Al terminar el video, la sección **Resumen gráfico del video** genera y guarda `/content/inferencias/<nombre>_resumen_detecciones.png` con las detecciones confirmadas por minuto y los totales por clase (conteos por fotograma, no objetos únicos ni métricas de precisión).

Revisa casos difíciles como cambios de iluminación, distintas escalas, oclusiones, desenfoque y movimiento, anotando aciertos, falsos positivos, objetos que faltaron y confusiones entre clases. Sin etiquetas de referencia en esos datos, contar detecciones no equivale a medir precisión ni recall.

Al final, la sección **Descargar el modelo entrenado** descarga `best.pt` desde `/content/runs/detect/dkc/weights/best.pt`.

### Evaluación de muestra realizada

Se probaron `video_1.mp4` y `video_2.mp4`, confirmados como videos nuevos fuera del dataset original, tomando un frame cada 30 segundos: 72 muestras en `video_1` y 28 en `video_2`. Con el umbral calibrado `conf=0.500`, hubo al menos una detección en 47/72 y 18/28 muestras respectivamente (75 y 30 cajas en total). Estos conteos describen solo el muestreo y no son métricas de precisión o recall sobre los videos.

La calibración en `valid` dio precisión `0.985`, recall `0.987` y F1 `0.986`, mientras que en `test` la evaluación global dio precisión, recall y F1 de `0.993`, con 3 objetos sin detectar y 3 falsas detecciones a IoU `0.5`. Esos números son del dataset etiquetado, no de los videos nuevos.

En frames de gameplay oscuro, como `video_1` en el 02:00, las cajas de Protagonista y Enemigo calzan visualmente con los sprites. En `video_2` en el 01:00, con umbral `0.25` salía una detección de Aliado con `0.305` de confianza sobre el arte de la pantalla de título, y al pasar a `0.500` desaparece. Esto muestra cómo el umbral filtra detecciones de baja confianza, pero por sí solo no confirma si algo descartado era un falso positivo. También hay muestras sin detecciones y el muestreo cada 30 segundos puede dejar pasar eventos cortos; sin etiquetas manuales no se pueden contar objetos omitidos.

Las imágenes anotadas y el resumen por frame están en [`inferencias_muestra/`](./inferencias_muestra/), y el CSV guarda los tiempos, clases y confianzas de las 100 muestras. Esta revisión es cualitativa y no reemplaza probar con cajas anotadas de referencia.

## Ejemplo visual

Inferencia de `video_1.mp4` en el 02:00, con cajas, etiquetas y confianza dibujadas por OpenCV sobre el fotograma.

![Inferencia YOLO sobre una escena de Donkey Kong Country](./inferencias_muestra/ejemplo_inferencia.jpg)