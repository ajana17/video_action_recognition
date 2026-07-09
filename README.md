# Video Action Recognition (CNN + LSTM)

A single-script PyTorch implementation for video action recognition on the HMDB51 dataset. This project extracts spatial features using a pretrained CNN and models temporal relationships using an LSTM.

## Features
* **Model:** Pretrained ResNet50 (frozen) + Multi-layer LSTM.
* **Baselines:** Includes a CNN-only baseline (average pooling across frames) for comparison.
* **Ablation Studies:** Built-in experiments evaluating the effect of sequence length (5, 10, 20 frames) and dropping early frames.
* **Visualizations:** Automatically generates training curves, ablation bar charts, and a confusion matrix.
