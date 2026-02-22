import os
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights  # Import for modern weights parameter
from PIL import Image
import torchvision.transforms as transforms
import torch.nn.functional as F

class ResNet18_4class(nn.Module):
    def __init__(self):
        super(ResNet18_4class, self).__init__()
        # Use modern 'weights' parameter instead of deprecated 'pretrained=True' to load ImageNet pretrained weights
        self.model = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        # Replace layer to output  the final fully connected4 classes
        self.model.fc = nn.Linear(self.model.fc.in_features, 4)

    def forward(self, x):
        # x: batched images (batch, 3, 224, 224)
        return self.model(x)  # returns logits


# Class names for the 4-class output
CLASS_NAMES = ['NonDemented', 'VeryMildDemented', 'MildDemented', 'Demented']


def predict(image_path_or_pil, model_path='model.pth'):
    """
    Load model.pth, set eval mode, run inference on a single image (PIL or numpy),
    return predicted class name and confidence.
    """
    # Load model
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}. Run `python train.py` to create it.`")
    model = ResNet18_4class()
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()

    # Preprocess image
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    if isinstance(image_path_or_pil, str):
        image = Image.open(image_path_or_pil).convert('RGB')
    else:
        image = image_path_or_pil  # Assume it's PIL Image

    image = transform(image).unsqueeze(0)  # Add batch dimension

    with torch.no_grad():
        outputs = model(image)
        probs = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)

    return CLASS_NAMES[predicted.item()], confidence.item()


def predict_with_probs(image_path_or_pil, model_path='model.pth'):
    """
    Load model.pth, set eval mode, run inference on a single image (PIL or numpy),
    return predicted class name, confidence, and all class probabilities.
    """
    # Load model
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}. Run `python train.py` to create it.`")
    model = ResNet18_4class()
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()

    # Preprocess image
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    if isinstance(image_path_or_pil, str):
        image = Image.open(image_path_or_pil).convert('RGB')
    else:
        image = image_path_or_pil  # Assume it's PIL Image

    image = transform(image).unsqueeze(0)  # Add batch dimension

    with torch.no_grad():
        outputs = model(image)
        probs = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)

    all_probs = probs[0].cpu().numpy()
    
    return CLASS_NAMES[predicted.item()], confidence.item(), all_probs
