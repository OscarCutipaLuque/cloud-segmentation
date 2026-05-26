# ☁️ Multispectral Cloud Segmentation (38-Cloud Dataset)

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![ResNet34](https://img.shields.io/badge/Architecture-ResNet34%20UNet-blue?style=for-the-badge)
![MLOps](https://img.shields.io/badge/MLOps-Ready-success?style=for-the-badge)

Este repositorio contiene una arquitectura modular de Deep Learning orientada a MLOps para la segmentación semántica de nubes en imágenes satelitales (Sentinel-2), utilizando el dataset 38-Cloud.

## 🔍 El Desafío (Problem Statement)

El objetivo de este proyecto es enseñar a una red neuronal a identificar con precisión matemática qué píxeles de una fotografía satelital corresponden a nubes. 

A continuación se muestra una muestra típica del problema al que nos enfrentamos. A la izquierda, la captura cruda del satélite; a la derecha, el *Ground Truth* (la máscara objetivo perfecta que el modelo debe aprender a replicar):

<div align="center">
  <table>
    <tr>
      <td align="center"><b>Imagen Satelital Cruda (RGB)</b></td>
      <td align="center"><b>Máscara Objetivo (Ground Truth)</b></td>
    </tr>
    <tr>
      <td><img src="assets/original.png" alt="Imagen Original RGB" width="400"/></td>
      <td><img src="assets/mascara.png" alt="Máscara de Nubes" width="400"/></td>
    </tr>
  </table>
</div>

## 🧠 Arquitectura y Decisiones Técnicas

Para abordar los desafíos específicos de la teledetección espacial, este proyecto implementa las siguientes soluciones:

1. **Adaptación Multiespectral (4 Canales):** Se modificó la primera capa convolucional de la arquitectura U-Net para abandonar el estándar RGB e ingerir un tensor de 4 bandas (`Rojo`, `Verde`, `Azul`, `Infrarrojo Cercano / NIR`). Esto permite que el modelo aprenda directamente de la firma espectral física de las nubes y no solo de su color visual.
2. **Arquitectura U-Net:** Se implementó el modelo de segmentación semántica U-Net, aprovechando su estructura de *Encoder-Decoder* clásico. Sus *Skip Connections* son fundamentales para no perder la resolución espacial de los bordes difusos de las nubes durante la reconstrucción de la máscara.
3. **Métricas para Clases Desbalanceadas:**
   Se implementó **Intersection over Union (IoU)** en lugar de *Global Accuracy*, penalizando fuertemente los falsos positivos (hallucinations) típicos en fondos satelitales dominantes (cielo/tierra).
   
## 📂 Estructura del Repositorio

El código está estructurado siguiendo buenas prácticas de ingeniería para facilitar la orquestación en servidores:

```text
cloud-segmentation/
├── assets/                 # Imágenes para documentación
├── data/
│   └── raw/                # Dataset multiespectral (Ignorado en git)
├── notebooks/
│   └── 01_evaluation.ipynb # Visualización y análisis final
├── reports/
│   └── training_metrics.csv # Artefactos de validación del pipeline
├── src/
│   ├── dataset.py          # Lógica de carga de datos y Dataloaders
│   ├── model.py            # Arquitectura MultispectralResNetUNet
│   ├── train.py            # Orquestador de entrenamiento
│   └── utils.py            # Funciones de cálculo de IoU y visualización
├── requirements.txt        # Dependencias del entorno
└── README.md