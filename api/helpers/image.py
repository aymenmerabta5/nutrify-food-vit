import numpy as np
import torch

def preprocess_image(image):
    image = image.resize((256, 256)).crop((16, 16, 240, 240))
    img_array = np.array(image, dtype=np.float32) / 255.0
    img_array = np.transpose(img_array, (2, 0, 1))
    mean = np.array([0.485, 0.456, 0.406])[:, None, None]
    std = np.array([0.229, 0.224, 0.225])[:, None, None]
    return torch.from_numpy(((img_array - mean) / std).astype(np.float32)).unsqueeze(0)