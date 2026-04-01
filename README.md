# OCR of Ancient Greek Papyri

This project focuses on recognizing Ancient Greek text in papyrus images.

The pipeline first detects individual characters in an image, then classifies each detected character, and finally reconstructs the text in reading order. To achieve this, the project uses a two-stage pipeline:

- **YOLO** - for finding characters in the image;
- **CNN** - for classifying the extracted characters.

During the project, several problem formulations were tested: a baseline model with a large number of classes, a simplified alphabet after normalization, and the final version with one-class detection and a separate CNN.

---

## 2. **Project Capabilities**


- **Dataset Processing**
  Reading and processing a dataset of images of ancient Greek texts.
  
- **Model Training.**
  Training YOLO and CNN models of varying complexity that determine letter placement and classify them.

- **Visualization.**
  Ability to visualize detections, transcribe Ancient Greek text from images, annotate text regions, and arrange letters in the correct order.

---

## 3. **Project Structure**

The following files are contained in the repository:

- **`README.md`** - project description, dependencies, and launch;
- **`CV_greek.ipynb`** - project notebook;
- **`yolo_weights.pt`** - saved YOLO model weights;
- **`cnn_weights.pth`** - saved CNN classifier weights.

---

## **Requirements**

To work with this project, you need **Python 3.9+**.

The main libraries used in the notebook are:

```python
import json
import zipfile
import random
import os
import shutil
import unicodedata
from pathlib import Path
from collections import Counter, defaultdict

import cv2
import matplotlib.pyplot as plt
from PIL import Image, ImageFile

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split, Subset

from ultralytics import YOLO
```

To install the basic dependencies, simply:

```bash
pip install ultralytics torch torchvision opencv-python matplotlib pillow
```

The project is best run in Google Colab or locally with GPU access.

## Installation and Run

1. **Clone the repository or download the project.**

2. **Make sure you have the archive:**
   `ICDAR2023_Competition_on_Detection_and_Recognition_of_Greek_Letters_on_Papyri_Dataset-20260327T143928Z-3-001.zip` (necessary for training models and visualizing model performance). 
   The dataset used in this project can be downloaded from [Zenodo](https://zenodo.org/records/13825619)

   These files are required to train the models and visualize their performance. They can be unzipped manually or programmatically.

3. **To run the models:**
    Open `CV_greek.ipynb` in Jupyter Notebook or Colab.

    You can train the model at the beginning of the project, or import the model weights and use them immediately.

    Follow the cells in the notebook, starting with importing libraries and loading data.

---

This project will be useful for those interested in OCR, computer vision, ancient languages, and text recognition in historical images.