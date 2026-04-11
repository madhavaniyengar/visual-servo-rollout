"""
Visual encoders that map lists of images to concatenated feature vectors.

Each encoder is a callable:
  __call__(images: list[np.ndarray]) -> np.ndarray  (1-D concatenated features)
"""

import numpy as np
import torch
from torchvision import transforms


class DINOv2Encoder:
    """DINOv2 encoder loaded via torch.hub.

    Takes a list of images (HWC uint8 numpy arrays), returns a single
    concatenated feature vector. For stereo (2 images) with dinov2_vits14,
    output is 768-dim (384 per image).
    """

    def __init__(self, model_name: str = "dinov2_vits14", device: str = "auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model = torch.hub.load("facebookresearch/dinov2", model_name)
        self.model.eval().to(self.device)
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def __call__(self, images: list[np.ndarray]) -> np.ndarray:
        tensors = [self.transform(img) for img in images]
        batch = torch.stack(tensors).to(self.device)
        features = self.model(batch)
        return features.cpu().numpy().reshape(-1)
