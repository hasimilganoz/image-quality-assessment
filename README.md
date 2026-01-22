# Retinopathy Image Quality Assesment

This repository presents an end to end  retinopathy image quality assesment, including dataset prepparation, preprocessing, model training, evaluation, and Dockerized deployment as FastAPI inference service.

The goal of this project is to demonstrate a complete and reproducible medical image quality assessment pipeline, from raw data to deployable machine learning service

# Project Highlights

- End-to-end pipeline: dataset preparation → preprocessing → training → evaluation → inference
- Fundus images-based Good-Usable-Bad Quality
- PyTorch deep learning model
- FastAPI-based inference service
- Dockerized deployment for reproducibility
- REST API with image upload support

# Dataset

This project is based on the EyePACS diabetic retinopathy dataset, a large-scale fundus image dataset commonly used for DR classification research.

- Source: https://www.kaggle.com/competitions/diabetic-retinopathy-detection/overview
- Modality: Retinal fundus images

  
# Data Preparation & Preprocessing
## Dataset Selection & Conversion

The **EyePACS dataset** was used as the primary data source.  
Images were reorganized into an **EyeQ-style directory structure** to ensure compatibility with quality-based filtering and preprocessing steps.

Image quality labels used for filtering and preprocessing were obtained from the **EyeQ project**:

- **EyeQ GitHub Repository:** https://github.com/HzFu/EyeQ  

The **EyeQ image quality annotations** were used to identify bad, usable, and good quality fundus images and perform quality-based dataset selection.

### Label Mapping

Labels were mapped for binary classification:

- **Good Quality** –   0
- **Usable Quality** – 1  
- **Bad Quality** – 2 



## Image Preprocessing

The following preprocessing steps were applied:

- Center cropping and padding to preserve the retinal region  
- Pixel normalization for deep learning training  

---

  
# Model Overview
- Task: Image Quality Assessment (classification or scoring)
- Input: Fundus retinal images
- Architecture: EfficientNetV2
- Framework: PyTorch
- Output: Prediction label and probability score

# Training & Evaluation
- Training logic implemented in `engine/train.py`
- Evaluation performed using validation accuracy and loss
- Configuration managed via YAML files under `configs/`
- Best-performing model weights are saved for deployment

# Deployment & Inference
-The trained model is deployed as a **FastAPI service**, packaged using Docker to
ensure full reproducibility across systems

# Build Docker Image

```bash
docker build -t dr-detection-api .
docker run -p 8000:8000 dr-detection-api
```

After running the container, open your browser:

```
http://localhost:8000
```


