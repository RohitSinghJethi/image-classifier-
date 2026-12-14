# Deep Learning Based Image Classifier

My **first project in the field of Deep Learning and Computer Vision**, developed using Python, TensorFlow, Keras, and CNN.

This project uses a Convolutional Neural Network (CNN) to classify images into predefined categories. It includes a simple and interactive **Streamlit web interface** where users can upload images and get predictions from the trained model.

## Features
- CNN-based image classification
- Image preprocessing and data augmentation
- Model training using TensorFlow and Keras
- Interactive Streamlit web interface
- Image upload and prediction

## Technologies Used
- Python
- TensorFlow & Keras
- CNN (Convolutional Neural Network)
- Streamlit
- Pillow (PIL)

## Model Architecture
- 4 Convolutional Layers
- Max Pooling Layers
- Dense Layer with 128 neurons
- Dropout (0.4)
- Softmax Output Layer

## Installation

```bash
pip install tensorflow streamlit pillow numpy
```

## Run the Application

```bash
py -m streamlit run recog.py
```

**Note:** The trained model (`model.keras`) is not included in this repository due to its large file size. Users need to train the model locally or obtain the pre-trained model separately.


This is my first hands-on project in Deep Learning and Computer Vision, marking the beginning of my journey into AI and Machine Learning.

