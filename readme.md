# Aircraft Damage Classification with Deep Learning

This project presents an end-to-end deep learning pipeline for classifying aircraft surface damage using transfer learning. The model distinguishes between two types of damage:

- Dent
- Crack

In addition, the project demonstrates how vision-language models can be integrated for image captioning, showcasing multimodal AI capabilities.

---

## Project Overview

Aircraft inspection is a critical component of aviation safety. Manual inspection processes are often time-consuming and susceptible to human error. This project explores how computer vision can assist in automating damage detection.

The pipeline includes:

- Data preprocessing using image generators
- Transfer learning with a pretrained CNN (VGG16)
- Model training and evaluation
- Visualization of predictions
- Integration of image captioning using BLIP

---

## Key Features

- Transfer learning using pretrained convolutional neural networks
- Efficient image loading and preprocessing with `ImageDataGenerator`
- Regularization using dropout to reduce overfitting
- Model evaluation using accuracy and loss metrics
- Visualization of model predictions
- Multimodal extension with image captioning

---

## Model Architecture

The model is based on **VGG16**, pretrained on ImageNet, used as a feature extractor.

Custom classification head:
- Flatten layer
- Dense (512, ReLU)
- Dropout (0.3)
- Dense (512, ReLU)
- Dropout (0.3)
- Output layer (Sigmoid)

Only the top layers are trained, while the convolutional base remains frozen.

---

## Dataset Structure

main_notebook.ipynb
requirements.txt
aircraft_damage_dataset_v1/
│
├── train/
├── valid/
└── test/

Each directory contains subfolders for:
- `dent`
- `crack`

---

## Training Details

- Image size: 224 × 224
- Batch size: 32
- Epochs: 5
- Optimizer: Adam (learning rate = 1e-4)
- Loss function: Binary crossentropy

---

## Results

The model is evaluated on a held-out test set using:

- Test accuracy
- Test loss

Training and validation curves are plotted to assess learning behavior and detect overfitting.

---

## Example Predictions

The notebook includes utilities to:

- Visualize predictions on test images
- Compare true vs predicted labels
- Inspect model performance qualitatively

---

## Multimodal Extension

This project also demonstrates the use of a pretrained vision-language model:

- BLIP (Bootstrapping Language-Image Pretraining)

It enables automatic image captioning, showing how visual understanding can be extended beyond classification.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/daniloarruda13/Keras-Deep-Learning.git
cd Keras-Deep-Learning
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Then, run the notebook:

```bash
jupyter notebook main_notebook.ipynb
```

## Author

This project was created by [Danilo Arruda, PhD](https://github.com/daniloarruda13).