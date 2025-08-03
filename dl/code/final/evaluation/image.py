import torch
import os
from torchvision.utils import save_image

# Denormalization function
def denormalize(img, mean, std):
    mean = torch.tensor(mean).view(1, 3, 1, 1)
    std = torch.tensor(std).view(1, 3, 1, 1)
    return img * std + mean

# Load the .pt files
cifar100_data = torch.load('./sample_submission/cifar100.pt')
tinyimagenet_data = torch.load('./sample_submission/tinyimagenet.pt')

# CIFAR100 normalization parameters
cifar100_mean = [0.5071, 0.4866, 0.4409]
cifar100_std = [0.2673, 0.2564, 0.2762]

# TinyImageNet normalization parameters
tinyimagenet_mean = [0.485, 0.456, 0.406]
tinyimagenet_std = [0.229, 0.224, 0.225]

# Create output directories
os.makedirs('./output_images/cifar100', exist_ok=True)
os.makedirs('./output_images/tinyimagenet', exist_ok=True)

# Save CIFAR100 images
print("Saving CIFAR100 images...")
for i, img in enumerate(cifar100_data):
    denormalized_img = denormalize(img.unsqueeze(0), cifar100_mean, cifar100_std).squeeze(0)
    save_image(denormalized_img, f'./output_images/cifar100/image_{i}.png')

# Save TinyImageNet images
print("Saving TinyImageNet images...")
for i, img in enumerate(tinyimagenet_data):
    denormalized_img = denormalize(img.unsqueeze(0), tinyimagenet_mean, tinyimagenet_std).squeeze(0)
    save_image(denormalized_img, f'./output_images/tinyimagenet/image_{i}.png')

print("Images saved successfully!")