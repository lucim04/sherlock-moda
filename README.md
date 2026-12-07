# Sherlock de la moda · ¿Qué prendas confunde una máquina y por qué?

**Proyecto 9** del Tema 3 "Imágenes como datos visuales" de Algoritmos y Arquitecturas para Procesado de Imágenes (AAPI), Grado en Ciencia de Datos e Inteligencia Artificial, Universidad Politécnica de Madrid, curso 2026–2027.

**Pareja:** Lucía Martínez Miramontes · Ada Moral Merino

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lucim04/sherlock-moda/blob/main/sherlock_moda.ipynb)

---

## El reto

> Explicad con descriptores por qué la **camisa** y la **camiseta** se confunden tanto.

Fashion-MNIST tiene 10 clases de prendas, y los clasificadores suelen acertar casi siempre con pantalones, bolsos o calzado, pero se equivocan una y otra vez entre *Shirt* (camisa) y *T-shirt/top* (camiseta). Comparamos qué información captura cada tipo de descriptor (píxeles, bordes, forma, textura y embeddings de redes preentrenadas) para entender **qué distingue a esas dos prendas y qué se pierde a 28 × 28 píxeles**.

## La solución

1. **Bloque A · Características.** Píxeles, HOG, forma (área, compacidad, ejes…), LBP, ResNet50 y CLIP ViT-B/32, comparados con el mismo SVM lineal y las mismas particiones. Visualización con PCA y t-SNE, y un mapa de pesos que muestra en qué zonas de la imagen se fija un clasificador para separar camisa y camiseta.
2. **Bloque B · Anotación semántica.** CLIP *zero-shot* con 4 estrategias de prompt, matriz de confusión, 5 fallos comentados y tres hipótesis puestas a prueba, describir atributos (cuello, botones, manga), describir solo la manga e invertir el fondo de la imagen.
3. **Bloque C · Índice y reto.** kNN con FAISS (votación de k = 5 vecinos) con las 10 clases y solo con camiseta y camisa, tiempo de consulta frente a búsqueda exhaustiva con índices exactos y aproximados (recall@5), y k-means sin etiquetas con ARI, NMI y silueta.

## Dataset

| | |
|---|---|
| **Fuente original** | [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (Zalando Research), licencia MIT |
| **Subconjunto usado** | 10.000 imágenes equilibradas, con semilla fija, 9.000 de train y 1.000 de test (900 y 100 por clase), de 28 × 28 en escala de grises |
| **Descarga (OneDrive)** | [fashion_mnist_10000.npz](https://upm365-my.sharepoint.com/:u:/g/personal/ada_moral_alumnos_upm_es/IQDgUX-iWh8wTpCgfnKP1GKeAUAqqxj5H9yZqUaZdWrxkLY?download=1) · 4,4 MB |

El cuaderno descarga el subconjunto automáticamente, sin ningún paso manual.

> Xiao, H., Rasul, K. y Vollgraf, R. (2017). *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*. arXiv:1708.07747.

## Resultados principales

**Bloque A** · SVM lineal sobre cada descriptor (test, 1.000 imágenes):

| Descriptor | Dimensión | Accuracy | F1 macro | Camiseta → camisa | Camisa → camiseta |
|---|---:|---:|---:|---:|---:|
| ResNet50 | 2.048 | 0,865 | 0,864 | 9 | 13 |
| CLIP ViT-B/32 | 512 | 0,860 | 0,858 | 7 | 15 |
| HOG | 1.296 | 0,838 | 0,837 | 16 | 13 |
| Píxeles | 784 | 0,801 | 0,800 | 14 | 14 |
| Forma | 9 | 0,639 | 0,631 | 5 | 29 |
| LBP | 10 | 0,383 | 0,379 | 25 | 17 |

La camisa es la clase peor clasificada con todos los descriptores salvo LBP (F1 entre 0,53 y 0,65 con píxeles, HOG, ResNet50 y CLIP). En el problema binario camisa frente a camiseta, el SVM no supera una accuracy de 0,82 (ResNet50 0,815, HOG 0,800, CLIP 0,790).

**Bloque B** · CLIP zero-shot (10.000 imágenes). La mejor estrategia es la plantilla de dominio (accuracy 0,684, frente a 0,860 del SVM sobre CLIP y 0,10 del azar). En el reto, describir atributos que no se ven (cuello, botones) empeora la separación camisa-camiseta (0,690 frente a 0,769 con los nombres), pero describir solo la manga la mejora (0,796). Invertir el fondo mejora entre 5 y 9 puntos.

**Bloque C** · kNN con FAISS (k = 5). Con las 10 clases, el F1 macro es de 0,849 con ResNet50, 0,843 con CLIP y 0,841 con HOG. Solo con camiseta y camisa, kNN supera al SVM con cinco de los seis descriptores (ResNet50 0,865, CLIP 0,850, HOG 0,845). Los índices aproximados son entre 89 y 213 veces más rápidos que la búsqueda exhaustiva en NumPy, con recall@5 de 0,989 y 0,997. Con k-means sin etiquetas, el ARI es de 0,528 con CLIP y 0,522 con ResNet50, la camisa no forma un clúster propio y 176 camisas caen en el clúster de las camisetas.

## Respuesta al reto

A 28 × 28 píxeles, lo único que distingue de forma visible a una camisa de una camiseta es la **manga**. El cuello y los botones no aparecen en la imagen, como muestran el mapa de pesos del clasificador y el zero-shot con atributos. Pero la manga no es una regla fiable, porque el dataset tiene camisas de manga corta, camisetas de manga larga y tops sin mangas. Esas prendas quedan mezcladas con la otra clase en todos los descriptores, y ahí se concentran los errores. El mejor método se queda en 0,865 en el problema binario. El límite no está en el descriptor, sino en que la información que separaría a las dos prendas no está en la imagen.

## Cómo reproducir los resultados

**En Google Colab (recomendado)**
1. Pulsa el botón **Abrir en Colab** de arriba.
2. *Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU T4*.
3. *Entorno de ejecución → Ejecutar todas*. La primera celda instala CLIP y la segunda descarga los datos de OneDrive.

**En local**
```bash
git clone https://github.com/lucim04/sherlock-moda.git
cd sherlock-moda
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab sherlock_moda.ipynb
```

Las características que más cuesta calcular (ResNet50 y CLIP) se guardan en `features/*.npy` la primera vez y se reutilizan en las ejecuciones siguientes.

## Presentación y demo

- **Diapositivas:** (https://upm365-my.sharepoint.com/:b:/g/personal/ada_moral_alumnos_upm_es/IQDCWxCrxdY1SJHwDclmv5pWAcQf1v_DlEBUNlFrz1kBpq4?e=lSNQ1d)
- **Vídeo de la demo:** *(https://upm365-my.sharepoint.com/:v:/g/personal/ada_moral_alumnos_upm_es/IQCrU1pdj9PyRYEJAyeQ8lhHAexKB_Dqo338L21v8M-arFs?nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbFZpZXciOiJNeUZpbGVzTGlua0NvcHkifX0&e=KABdxB))*

## Estructura del repositorio

```
.
├── README.md
├── requirements.txt
├── sherlock_moda.ipynb     ← cuaderno principal (todo el proyecto)
├── presentacion/           ← diapositivas en PDF
├── demo/                   ← vídeo de la demo o enlace
└── notebooks/              ← borradores previos, se eliminarán antes de la entrega
```
