# utils.py
import torch
import torchvision.transforms.functional as F
import random

class ConvertToRGB:
    """Converts any image mode to RGB — picklable for Mac multiprocessing"""
    def __call__(self, img):
        return img.convert('RGB')

class RandomGamma:
    """
    Simulates different MRI scanner intensity settings.
    Gamma < 1 brightens, Gamma > 1 darkens.
    Forces model to learn structure not brightness patterns.
    """
    def __call__(self, img):
        gamma = random.uniform(0.7, 1.5)
        return F.adjust_gamma(img, gamma)

class AddGaussianNoise:
    """
    Adds subtle MRI scanner noise to tensor.
    Forces model to learn robust features not noise patterns.
    """
    def __init__(self, std=0.01):
        self.std = std

    def __call__(self, tensor):
        return tensor + torch.randn_like(tensor) * self.std
