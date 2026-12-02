# BirdCLEF – Generative AI-Based Audio Augmentation

## Project Overview

This project investigates the effectiveness of Generative AI-based synthetic audio augmentation for bird species classification using the BirdCLEF 2026 dataset.

The project combines traditional Machine Learning, Deep Learning, pre-trained acoustic models and diffusion-based audio generation to investigate classification performance under imbalanced data distributions.

Developed as part of COMPX525 at the University of Waikato, New Zealand.

## Objectives

- Develop machine learning and deep learning pipelines for bird species classification.
- Investigate the effectiveness of synthetic audio augmentation.
- Address class imbalance and underrepresented bird species.
- Explore transfer learning using pre-trained models.
- Compare classification performance between original and augmented training datasets.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Machine Learning | Scikit-learn, Random Forest |
| Deep Learning | PyTorch, CNN, EfficientNet-B0 |
| Generative AI | AudioLDM2, Hugging Face Diffusers |
| Acoustic Models | BirdNET v2.4 |
| Audio Processing | Librosa, SoundFile |
| Data Processing | Pandas, NumPy |
| Visualisation | Matplotlib |
| Model Management | Joblib |

## Project Methodology

### 1. Data Preprocessing

- Audio metadata extraction and validation.
- Class-wise training and validation splitting with a target ratio of 80:20.
- Special handling of species containing only one recording.
- Audio resampling, normalisation and feature
