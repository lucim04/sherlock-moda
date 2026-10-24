# Sherlock de la moda · Fashion-MNIST

Proyecto 9 del Tema 3 («Imágenes como datos visuales») de **Algoritmos y Arquitecturas para Procesado de Imágenes** — Grado en Ciencia de Datos e IA, UPM.

**Pregunta:** ¿qué prendas confunde una máquina y por qué?
**Reto:** explicar con descriptores por qué la camisa y la camiseta se confunden tanto.

## Dataset
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (Zalando): 70 000 imágenes 28×28 en gris, 10 clases. Los notebooks lo descargan automáticamente en `data/` (no se versiona).

## Estructura
```
notebooks/
  01_EDA_FashionMNIST.ipynb   # análisis exploratorio
data/                         # se crea al ejecutar (ignorado por git)
```

## Cómo ejecutarlo
```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_EDA_FashionMNIST.ipynb
```

## Resultados del EDA
| Pregunta | Respuesta |
|---|---|
| ¿Cuántas imágenes? | 70 000 (60 000 train / 10 000 test), 10 clases balanceadas: 6 000 + 1 000 por clase |
| ¿Tamaño? | 28 × 28 px, 1 canal (gris), `uint8` 0–255, todas iguales |
| Imágenes vacías / corruptas | 0 |
| Duplicados exactos (train, test, train↔test) | 0 |
| Outliers IQR por clase (brillo, contraste, área) | 2 146 (3,6 %); en las 3 variables a la vez: 10 |
| Outliers PCA por clase (error de reconstrucción > p99) | 600 — sobre todo prendas con rayas/estampados y algún posible error de etiqueta |
| Outliers Isolation Forest (1 %) | 600 — extremos de brillo/forma (sandalias, botines, bolsos) |

**Decisión:** no se elimina ninguna imagen; los outliers se usarán en el análisis de errores.

## Próximos pasos
- Descriptores: píxeles vs HOG vs forma (área, compacidad, ejes) → clasificador y matriz de confusión
- PCA y t-SNE del espacio; k-means sin etiquetas y ARI
- CLIP zero-shot con las imágenes ampliadas
