# Deepfake Image Detection with Explainable AI

**Project:** Deepfake Image Detection with Advanced Explanations

## Overview

This project focuses on detecting deepfake images using a pre-trained deep learning model enhanced with **explainable AI capabilities**. The implementation leverages the Kaggle 140k Deepfake dataset and the model `prithivMLmods/Deep-Fake-Detector-v2-Model`, now featuring comprehensive visual explanations that highlight which parts of a face have been manipulated.

## Key Features

### 🔍 **Advanced Detection**
* Uses a pre-trained state-of-the-art model for deepfake detection
* High accuracy classification between real and fake images
* Confidence scoring for predictions

### 🧠 **Explainable AI (NEW!)**
* **Grad-CAM Heatmaps**: Visual highlighting of suspicious regions
* **Facial Region Analysis**: Detailed breakdown of suspicion levels for:
  - Eyes (left/right separately)
  - Nose area
  - Mouth and lips
  - Forehead
  - Cheeks
  - Jawline
* **MediaPipe Integration**: Precise facial landmark detection
* **Interactive Visualizations**: Multi-tab interface showing different analysis views
* **Human-readable Explanations**: Clear descriptions of why certain regions are flagged

### 🌐 **Web Interface**
* Modern, responsive Flask web application
* Drag-and-drop image upload
* Real-time analysis with visual feedback
* Comprehensive explanation dashboard
* Mobile-friendly design

### ⚙️ **Technical Features**
* Fine-tuning support using the Kaggle 140k dataset
* PyTorch-based Grad-CAM implementation
* Advanced facial region mapping
* RESTful API endpoints

## Repository Structure

```
project/
├── static/              # CSS, JS, and image assets for the web app
├── templates/           # HTML templates for Flask
├── explainable_ai.py    # NEW: Explainable AI module with Grad-CAM & region analysis
├── test_explainable_ai.py # NEW: Test script for explainable AI functionality
├── app.py               # Enhanced Flask web app with explainable AI
├── fine tune.py         # Script for fine-tuning the model
├── pre-trained.py       # Script for using the pre-trained model
├── requirements.txt     # Updated dependencies including explainable AI packages
├── README.md            # This documentation
```

## New Explainable AI Components

### 🎯 **DeepfakeExplainer Class**
The core explainable AI system that provides:
- Grad-CAM heatmap generation
- Facial landmark detection using MediaPipe
- Region-specific suspicion analysis
- Detailed visual explanations

### 📊 **Analysis Features**
1. **Heatmap Overlay**: Red areas show high suspicion regions
2. **Facial Region Breakdown**: Quantified suspicion levels per facial area
3. **Detailed Visual Analysis**: Side-by-side comparisons with regional charts
4. **Smart Explanations**: AI-generated descriptions of findings
5. **Recommendations**: Actionable advice for verification

## Getting Started

### Installation

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate          # On Windows
# source venv/bin/activate     # On Linux/Mac

# Install dependencies (including new explainable AI packages)
pip install -r requirements.txt
```

### Testing the Explainable AI System

Before running the main application, test that everything is working:

```bash
python test_explainable_ai.py
```

This will verify:
- All dependencies are installed correctly
- Explainable AI module loads properly
- Basic functionality works
- Flask app dependencies are available

### Running the Enhanced Web App

```bash
python app.py
```

Then open your browser to `http://localhost:5000`

### New Web Interface Features

1. **Upload an Image**: Drag & drop or click to select
2. **View Basic Results**: Get classification and confidence
3. **Click "View Detailed Analysis"**: Access explainable AI features
4. **Explore Four Analysis Tabs**:
   - **🔥 Heatmap**: See suspicious regions highlighted in red
   - **🗺️ Facial Regions**: Detailed breakdown by facial areas
   - **📈 Detailed Analysis**: Comprehensive visual comparison
   - **💡 Explanation**: Human-readable analysis and recommendations

## API Endpoints

### Standard Detection
```
POST /upload
Content-Type: multipart/form-data
Body: image file
```

### Explainable AI Only
```
POST /explain
Content-Type: multipart/form-data  
Body: image file
```

Returns comprehensive analysis including heatmaps, region scores, and explanations.

## How Explainable AI Works

### 1. **Grad-CAM Heatmap Generation**
- Uses gradient-weighted class activation mapping
- Highlights regions most important for the AI's decision
- Red areas = high suspicion, blue areas = low suspicion

### 2. **Facial Region Detection**
- MediaPipe detects 468 facial landmarks
- Groups landmarks into semantic regions (eyes, nose, mouth, etc.)
- Calculates average suspicion score per region

### 3. **Intelligent Analysis**
- Maps suspicion levels to human-understandable descriptions
- Provides specific recommendations based on findings
- Creates visual charts and comparisons

### 4. **Multi-Modal Explanations**
- Visual: Heatmaps, charts, region highlighting
- Textual: Detailed descriptions and recommendations
- Interactive: Tabbed interface for different analysis views

## Technical Implementation

### Key Dependencies (New)
- `torch` & `torchvision`: PyTorch for Grad-CAM
- `pytorch-grad-cam`: Gradient-based explanations
- `mediapipe`: Facial landmark detection
- `opencv-python`: Image processing
- `matplotlib` & `seaborn`: Visualization
- `lime`: Alternative explanation method (future use)

### Architecture
```
User Upload → Flask App → DeepfakeExplainer → {
    ├── Basic Classification (original model)
    ├── Grad-CAM Heatmap Generation
    ├── Facial Landmark Detection  
    ├── Region-wise Analysis
    ├── Explanation Generation
    └── Visual Output Creation
} → Enhanced Web Interface
```

```bash
python app.py
```

The Flask server will start, and you can access the application in your browser at `http://127.0.0.1:5000/`.

### Using Pre-trained Model

Run detection directly with the pre-trained model:

```bash
python pre-trained.py --image path/to/image.jpg
```

### Fine-tuning

If you want to fine-tune the model on the Kaggle 140k dataset:

```bash
python fine tune.py --data path/to/kaggle_dataset
```

## Requirements

Install all dependencies from `requirements.txt`. Typical packages include:

* torch
* torchvision
* transformers
* flask
* opencv-python
* numpy
* pandas

## Example Output

After running inference, the system will return whether an image is classified as **Real** or **Fake**, along with confidence scores.

## Ethics

This project is intended only for research and educational purposes in detecting and mitigating malicious use of deepfakes. Do not use the model or dataset for generating harmful or non-consensual content.

