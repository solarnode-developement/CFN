import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

class NeuralVision:
    """
    Extremely light neural backbone for visual feature extraction.
    Uses MobileNetV3-Small (approx. 10MB) to provide high-level visual concepts.
    """

    def __init__(self):
        self.enabled = False
        try:
            # Load a pre-trained, lightweight MobileNetV3-Small
            self.model = models.mobilenet_v3_small(weights=models.MobileNetV3_Small_Weights.DEFAULT)
            self.model.eval()
            
            # Standard ImageNet transforms
            self.transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            
            # Load ImageNet labels
            # In a real environment, we'd bundle this. For now, we use a subset or placeholder.
            self.enabled = True
        except Exception as e:
            print(f"Warning: Neural vision backbone failed to load: {e}")

    def perceive(self, image_path: str) -> list:
        """Extract high-level visual concepts from an image."""
        if not self.enabled:
            return []
            
        try:
            # Handle PGM/PPM by converting to RGB if needed via PIL
            img = Image.open(image_path).convert('RGB')
            img_t = self.transform(img)
            batch_t = torch.unsqueeze(img_t, 0)
            
            with torch.no_grad():
                out = self.model(batch_t)
            
            # Get top-5 predictions
            _, indices = torch.sort(out, descending=True)
            percentage = torch.nn.functional.softmax(out, dim=1)[0] * 100
            
            # For this reference implementation, we return generic feature indices
            # In a production version, these map to ImageNet class names.
            results = []
            for idx in indices[0][:5]:
                results.append({
                    "feature_id": int(idx),
                    "confidence": float(percentage[idx])
                })
            return results
        except Exception as e:
            print(f"Error in neural perception: {e}")
            return []
