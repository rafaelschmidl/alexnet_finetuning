# AlexNet Fine-tuning and Interpretability Lab

A comprehensive Jupyter notebook exploring **transfer learning** and **neural network interpretability** with AlexNet on the Food-101 dataset.

## Overview

This notebook demonstrates:

### Transfer Learning
- **Baseline Analysis**: How pre-trained ImageNet AlexNet "sees" food images before fine-tuning
- **Fine-tuning Strategies**: Comparing head-only vs. deeper fine-tuning approaches
- **Hyperparameter Tuning**: Systematic search over learning rates, optimizers, and schedulers
- **Extended Training**: Best configuration with early stopping and checkpointing

### Deep Interpretability
- **Feature Maps**: Visualizing activations at different convolutional layers
- **Filter Visualization**: First-layer 11x11 kernels (edge detectors, color blobs)
- **Grad-CAM**: Heatmaps showing where the network "looks" to make decisions
- **Deep Dream**: Amplifying patterns the network detects (trippy visualizations!)
- **Activation Maximization**: What each class "wants to see"
- **Feature Inversion**: Reconstructing images from intermediate features
- **Occlusion Sensitivity**: Which image regions matter most for classification

## Dataset

Uses a 10-class subset of **Food-101**:
- Pizza, Sushi, Hamburger, Ice Cream, Spaghetti Carbonara
- French Fries, Chocolate Cake, Caesar Salad, Fried Rice, Hot Dog

## Requirements

- Python 3.10+
- PyTorch 2.0+
- torchvision
- scikit-learn
- scipy
- matplotlib
- seaborn
- tqdm

## Hardware

Optimized for **Apple Silicon (M1/M2/M3)** with MPS acceleration, but also works on CUDA GPUs and CPU.

## Key Visualizations

The notebook includes:
- t-SNE comparison: Feature space **before vs. after** fine-tuning
- Training curves comparing different approaches
- Confusion matrices and per-class accuracy
- Side-by-side Deep Dream at different layers
- Grad-CAM attention heatmaps

## Usage

1. Clone this repository
2. Install dependencies: `pip install torch torchvision scikit-learn scipy matplotlib seaborn tqdm`
3. Open `AlexNet_FineTuning_Lab.ipynb` in Jupyter
4. Run cells sequentially (Food-101 will download automatically)

## Results

The notebook demonstrates that:
- Fine-tuning significantly improves food classification accuracy
- Deeper fine-tuning (unfreezing last conv layers) outperforms head-only
- The t-SNE visualization dramatically shows how fine-tuning transforms the feature space
- Interpretability techniques reveal how the CNN "sees" and classifies images

## License

MIT
