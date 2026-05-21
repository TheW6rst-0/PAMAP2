# Human Activity Recognition (HAR) Classification using the PAMAP2 Dataset
Note: While this documentation is written in English for global visibility, the core Jupyter Notebook (PAMAP2.ipynb) and project reports are developed in Spanish.

This repository contains the complete Python development pipeline (`PAMAP2.ipynb`) for the analysis, preprocessing, feature extraction, and predictive modeling of physical activities using the benchmark **PAMAP2 (Physical Activity Monitoring Dataset)**.

The project's objective is to process multimodal signals from three Inertial Measurement Units (IMUs) and a heart rate monitor to accurately classify various daily and sports activities using Machine Learning algorithms.

---

## Notebook Pipeline Structure

The `PAMAP2.ipynb` file is structured in a sequential and modular manner following the pipeline described below, ranging from initial data loading to the deployment of ensemble methods.

### 1. Mass Data Loading and Synchronization
* **Automated Parsing:** Consolidation of time-series data files (`subject*.dat`) using `glob`.
* **Subject Identification:** Dynamic extraction and injection of the subject identifier directly from the filename of each file to prevent data contamination (*Data Leakage*).

### 2. Advanced Signal Preprocessing
* **Missing Value Handling:** Implementation of advanced interpolation techniques (such as Piecewise Cubic Hermite Interpolating Polynomials - PCHIP) to align the asynchronous frequency of the heart rate monitor (~9 Hz) with the IMU sensors (100 Hz).
* **Cleaning and Filtering:** Removal of external friction noise, invalid sensor orientations, and filtering of unlabeled transition phases.
* **Standardization:** Normalization of heterogeneous variables (heart rate, acceleration, temperature) via Z-Score scaling per channel and per subject.

### 3. Feature Engineering
* **Contiguous Block Regeneration:** Automatic detection of time gaps greater than `0.05 seconds` in the 33.3Hz resampled signal to recalculate the `block_id` variable, effectively isolating true movement sequences.
* **Time Windowing:** Segmentation via sliding windows with a fixed size of **170 rows** (~5.12 seconds) and a step size of **38 rows** (representing a ~78% overlap).
* **Feature Calculation (`extraer_caracteristicas`):**
  * *For ALL sensors (including heart rate and temperatures `[0, 1, 11, 21]`):* Mean (`mean_`), standard deviation (`std_`), and dynamic range (`dyn_range_`) are extracted.
  * *Exclusive to biomechanical sensors:* Standard deviation of the acceleration rate of change (`jerk_std_`) and spectral entropy (`spectral_entropy_`) are computed via the Real Fast Fourier Transform (RFFT).
  * *Composite Features:* Chest signal magnitude area (`sma_chest`), hand-to-ankle cross-Pearson correlation coefficient (`corr_hand_ankle`), and ankle dominant frequency (`freq_dominante_ankle`).

### 4. Advanced Predictive Modeling and Fusion Methods (LOSO)
The notebook implements and evaluates three classifier fusion approaches robust to class imbalance, validated via **Leave-One-Subject-Out (LOSO)** cross-validation to guarantee zero *Data Leakage* and measure true generalization capabilities on unseen users:
1. **Method 1 — Random Forest Aggregation (*Bagging*):** A `RandomForestClassifier` trained on the full feature space with balanced subsample class weights to mitigate overfitting.
2. **Method 2 — Voting with Heterogeneous Classifiers and Feature Subsets (`SubsetVotingClassifier`):** A custom ensemble class inspired by *mlxtend* is developed to perform **majority voting (*Hard Voting*)** by combining specialized models per signal topology:
   * **Logistic Regression** on *Subset A* (temporal descriptors).
   * **Random Forest** on *Subset B* (spectral and fluidity descriptors).
   * **Gaussian Naive Bayes** on *Subset C* (composite and relational descriptors).
3. **Method 3 — Advanced Boosting (`AdaBoost`):** Implementation of the multi-class adaptive sequential boosting algorithm (**SAMME**) using shallow decision trees to iteratively correct errors in biomechanically similar activities.

---

## Directory and File Structure Requirements

To run the notebook correctly, maintain the following structure in your working directory:

├── PAMAP2.ipynb               # This Jupyter Notebook containing the pipeline
├── Subjects/                  # Folder containing the official raw PAMAP2 data files
│   ├── subject101.dat
│   ├── subject102.dat
│   ├── ...
│   └── subject109.dat
└── README.md                  # This documentation file

# Spanish
Clasificación de Actividad Humana (HAR) con el Dataset PAMAP2

Este repositorio contiene el pipeline completo de desarrollo en Python (`PAMAP2.ipynb`) para el análisis, preprocesamiento, extracción de características y modelado predictivo de actividades físicas utilizando el dataset benchmark **PAMAP2 (Physical Activity Monitoring Dataset)**.

El objetivo del proyecto es procesar señales multimodales provenientes de tres unidades de medición inercial (IMUs) y un monitor de frecuencia cardíaca para clasificar con precisión diversas actividades cotidianas y deportivas mediante algoritmos de Aprendizaje Automático.

---

## Estructura del Pipeline del Notebook

El archivo `PAMAP2.ipynb` está estructurado de manera secuencial y modular siguiendo un pipeline descrito a continuación, llegando desde la carga de datos hasta el uso de métodos de ensamble.

### 1. Carga Masiva y Sincronización de Datos
* **Lectura Automatizada:** Consolidación de archivos de series temporales (`subject*.dat`) mediante `glob`.
* **Identificación por Sujeto:** Extracción e inyección dinámica del identificador del sujeto extraído directamente del nombre de cada archivo para evitar contaminación de datos (*Data Leakage*).

### 2. Preprocesamiento Avanzado de Señales
* **Tratamiento de Valores Faltantes:** Implementación de técnicas de interpolación avanzadas (como interpolación cúbica a trozos PCHIP) para alinear la frecuencia asincrónica del monitor cardíaco (~9 Hz) con los sensores IMU (100 Hz).
* **Limpieza y Filtrado:** Eliminación de ruido por fricción externa, remoción de orientaciones de sensores inválidas y filtrado de fases de transición no etiquetadas.
* **Estandarización:** Normalización de variables heterogéneas (frecuencia cardíaca, aceleración, temperatura) mediante escalamiento Z-Score por canal y por sujeto.

### 3. Ingeniería de Características (Feature Engineering)
* **Regeneración de Bloques Contiguos:** Detección automática de saltos temporales mayores a `0.05 segundos` en la señal remuestreada a 33.3Hz para recalcular la variable `block_id`, aislando secuencias de movimiento reales.
* **Ventanas de Tiempo:** Segmentación mediante ventanas deslizantes con un tamaño fijo de **170 filas** (~5.12 segundos) y un avance de **38 filas** (representando un solapamiento del ~78%).
* **Cálculo de Atributos (`extraer_caracteristicas`):**
  * *Para TODOS los sensores (incluyendo frecuencia cardíaca y temperaturas `[0, 1, 11, 21]`):* Se extraen la media (`mean_`), desviación estándar (`std_`) y el rango dinámico (`dyn_range_`).
  * *Exclusivo para sensores biomecánicos:* Se calcula la desviación estándar del cambio brusco de aceleración (`jerk_std_`) y la entropía espectral (`spectral_entropy_`) mediante la Transformada Rápida de Fourier (RFFT), entropía.
  * *Características Compuestas:* Área de magnitud de la señal del pecho (`sma_chest`), coeficiente de correlación de Pearson cruzado mano-tobillo (`corr_hand_ankle`) y frecuencia dominante del tobillo (`freq_dominante_ankle`).

### 4. Modelado Predictivo Avanzado y Métodos de Fusión (LOSO)
El notebook implementa y evalúa tres enfoques de fusión de clasificadores robustos frente al desbalance de clases, validados mediante **Leave-One-Subject-Out (LOSO)** para garantizar que no exista fuga de datos (*Data Leakage*) y medir la capacidad de generalización real ante usuarios invisibles:
1. **Método 1 — Agregación con Bosques Aleatorios (*Bagging*):** Un `RandomForestClassifier` entrenado sobre el espacio completo de características con ajuste de pesos por submuestreo balanceado para mitigar el sobreajuste.
2. **Método 2 — Votación con Clasificadores Heterogéneos y Subconjuntos de Características (`SubsetVotingClassifier`):** Se desarrolla una clase personalizada de ensamble inspirada en *mlxtend* ) que realiza una **votación por mayoría (*Hard Voting*)** combinando modelos especializados por tipología de señal:
   * **Regresión Logística** sobre el *Subconjunto A* (descriptores temporales).
   * **Bosque Aleatorio** sobre el *Subconjunto B* (descriptores espectrales y de fluidez).
   * **Naive Bayes Gaussiano** sobre el *Subconjunto C* (descriptores compuestos y relacionales).
3. **Método 3 — Boosting Avanzado (`AdaBoost`):** Implementación del algoritmo adaptativo secuencial multiclase (**SAMME**) utilizando árboles de decisión poco profundos para corregir iterativamente los errores en actividades biomecánicamente parecidas.
---

##  Requisitos de la Estructura de Archivos

Para ejecutar el notebook correctamente, mantén la siguiente estructura en tu directorio de trabajo:
├── PAMAP2.ipynb               # Este cuaderno de Jupyter con el pipeline
├── Subjects/                  # Carpeta con los datos crudos oficiales de PAMAP2
│   ├── subject101.dat
│   ├── subject102.dat
│   ├── ...
│   └── subject109.dat
└── README.md                  # Este archivo de documentación
