# Camel Health Monitoring using AI

This repository contains the implementation for the paper:

> **Camel Health Monitoring Using AI: An Experimental Study**  
> S. Ghali et al.  
> *2026 IEEE International Conference on Interdisciplinary Approaches in Technology and Management for Social Innovation (IATMSI)*, Gwalior, India, 2026, pp. 1–5  
> DOI: [10.1109/IATMSI68868.2026.11465496](https://doi.org/10.1109/IATMSI68868.2026.11465496)

## Overview

This project presents an AI-based system for camel health monitoring combining two components:

- **Behavior Classification** — YOLOv11 model trained to classify 6 classes of normal and distressed camel behaviors from CCTV footage
- **Re-Identification (Re-ID)** — Multi-architecture ensemble that identifies individual camels across camera frames using metric learning

The two components are integrated into a complete pipeline that detects camels, classifies their behavior, and assigns individual identities in a single pass.

## Results

| Method | Top-1 Accuracy | Top-3 Accuracy |
|---|---|---|
| DenseNet121 (single model) | 76.2% | 85.7% |
| ViT-Small-16 | 71.4% | 90.5% |
| **Ensemble (DenseNet121 + ViT-Small-16 + DenseNet169)** | **85.7%** | **95.2%** |

The ensemble achieves a **+9.5% improvement** over the best single model.

The YOLOv11 behavior classification model is hosted on Roboflow.

## Notebook

`Camel_ReID_Complete.ipynb` contains the full pipeline:

1. Data loading and preprocessing
2. Architecture benchmark — 13 pretrained models evaluated as zero-shot feature extractors
3. Multi-architecture ensemble construction and evaluation
4. Complete YOLO + Re-ID inference on real camera frames, producing annotated output images

The notebook is designed to run on Google Colab with the dataset stored in Google Drive.

## Methods

**Re-ID approach:** Features are extracted using three pretrained architectures (DenseNet121, ViT-Small-16, DenseNet169), L2-normalised, dimension-standardised to 384, and combined with weighted fusion (0.4 / 0.4 / 0.2). Cosine similarity is used for gallery matching with k=1 nearest neighbour classification.

**Dataset:** 21 individual camels, 161 gallery images, 21 query images, collected at a livestock facility in the UAE.

## Citation

```bibtex
@inproceedings{ghali2026camel,
  author    = {S. Ghali et al.},
  title     = {Camel Health Monitoring Using AI: An Experimental Study},
  booktitle = {2026 IEEE International Conference on Interdisciplinary Approaches in Technology and Management for Social Innovation (IATMSI)},
  year      = {2026},
  pages     = {1--5},
  address   = {Gwalior, India},
  doi       = {10.1109/IATMSI68868.2026.11465496}
}
```
