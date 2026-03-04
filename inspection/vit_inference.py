import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import io
import base64
import numpy as np
import cv2
import os
from django.conf import settings

# Initialize device
device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

# Initialize Model Architecture
weights = models.ViT_B_16_Weights.DEFAULT
model = models.vit_b_16(weights=weights)
in_features = model.heads.head.in_features
model.heads.head = nn.Linear(in_features, 2)  # 2 Classes: Good vs Bad

# Load Weights
MODEL_SAVE_PATH = os.path.join(settings.BASE_DIR, '..', 'vit_pen_model.pth')
try:
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
    print(f"Model weights loaded successfully from {MODEL_SAVE_PATH}")
except FileNotFoundError:
    print(f"Error: {MODEL_SAVE_PATH} not found. Please ensure you have trained the model first.")

model = model.to(device)
model.eval() # Set model to evaluation mode

TARGET_SIZE = (224, 224)

# ViT Evaluation Transforms
transform = transforms.Compose([
    transforms.Resize(TARGET_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def predict_frame(base64_image_string):
    """
    Predicts if a pen is good or defective from a base64 encoded image string.
    """
    try:
        # Decode base64 string
        if base64_image_string.startswith('data:image'):
            base64_image_string = base64_image_string.split(',')[1]
            
        image_data = base64.b64decode(base64_image_string)
        pil_image = Image.open(io.BytesIO(image_data)).convert('RGB')
        
        # Apply transforms and add batch dimension
        input_tensor = transform(pil_image).unsqueeze(0).to(device)
        
        # Forward pass
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            confidence, predicted_class = torch.max(probabilities, 0)
            
        class_names = ['Good', 'Bad']
        label = class_names[predicted_class.item()]
        conf_score = confidence.item()
        
        print(f"DEBUG INFERENCE | Prediction: {label} | Score: {conf_score} | Raw Probs: {probabilities.tolist()}")
        
        return label, conf_score, None
    except Exception as e:
        print(f"Error predicting frame: {e}")
        return None, None, str(e)
