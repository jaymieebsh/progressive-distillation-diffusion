import argparse
import os
import random
import time
from PIL import Image
from tqdm import tqdm
import numpy as np

import torch
import torchvision.transforms as transforms
import albumentations as A

from diffusers import AutoPipelineForText2Image


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='cifar100', type=str, help='dataset to distill: cifar100/tiny-imagenet')
    parser.add_argument('--ipc', default=100, type=int, help='images per class')
    parser.add_argument('--aug_n', default=4, type=int, help='augmentations per image')
    parser.add_argument('--size', default=32, type=int, help='final image size')
    parser.add_argument('--save_image_path', default='./generated', type=str, help='where to save the .pt file')
    return parser.parse_args()


def augment_image(pil_image, size):
    transform = A.Compose([
        A.RandomCrop(width=size, height=size),
        A.HorizontalFlip(p=0.8),
        A.VerticalFlip(p=0.8),
        A.RandomBrightnessContrast(p=0.5),
        A.Rotate(limit=60, p=0.8),
        A.RandomGamma(p=0.5)
    ])
    image_np = np.array(pil_image)
    augmented_image_np = transform(image=image_np)['image']
    return Image.fromarray(augmented_image_np)


def gen_syn_images(pipe, label_list, args):
    image_tensors = []

    mean = [0.5071, 0.4866, 0.4409]
    std = [0.2673, 0.2564, 0.2762]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    for prompt in tqdm(label_list, total=len(label_list), desc="Generating images"):
        for i in range(int(args.ipc / 5)):
            images = pipe(prompt=prompt, negative_prompt='cartoon, anime, painting', num_inference_steps=1, guidance_scale=0.0).images
            resized_image = images[0].resize((args.size, args.size))
            image_tensor = transform(resized_image)
            image_tensors.append(image_tensor)

            for j in range(args.aug_n):
                aug = augment_image(resized_image, size=args.size)
                aug_tensor = transform(aug)
                image_tensors.append(aug_tensor)

    images_tensor = torch.stack(image_tensors)
    os.makedirs(args.save_image_path, exist_ok=True)
    save_file = os.path.join(args.save_image_path, f'{args.dataset}_ipc{args.ipc}.pt')
    torch.save(images_tensor, save_file)
    print(f"\n✅ All {images_tensor.shape[0]} images saved to {save_file}")


def gen_label_list(args):
    if args.dataset == 'cifar100':
        return ['beaver', 'dolphin', 'otter', 'seal', 'whale', 'aquarium fish', 'flatfish', 'ray', 'shark', 'trout',
                'orchids', 'poppies', 'roses', 'sunflowers', 'tulips', 'bottles', 'bowls', 'cans', 'cups', 'plates',
                'apples', 'mushrooms', 'oranges', 'pears', 'sweet peppers', 'clock', 'computer keyboard', 'lamp',
                'telephone', 'television', 'bed', 'chair', 'couch', 'table', 'wardrobe', 'bee', 'beetle', 'butterfly',
                'caterpillar', 'cockroach', 'bear', 'leopard', 'lion', 'tiger', 'wolf', 'bridge', 'castle', 'house',
                'road', 'skyscraper', 'cloud', 'forest', 'mountain', 'plain', 'sea', 'camel', 'cattle', 'chimpanzee',
                'elephant', 'kangaroo', 'fox', 'porcupine', 'possum', 'raccoon', 'skunk', 'crab', 'lobster', 'snail',
                'spider', 'worm', 'baby', 'boy', 'girl', 'man', 'woman', 'crocodile', 'dinosaur', 'lizard', 'snake',
                'turtle', 'hamster', 'mouse', 'rabbit', 'shrew', 'squirrel', 'maple', 'oak', 'palm', 'pine', 'willow',
                'bicycle', 'bus', 'motorcycle', 'pickup truck', 'train', 'lawn-mower', 'rocket', 'streetcar', 'tank', 'tractor']
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")


def main():
    args = parse_args()
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print("🚀 Loading model from local directory...")
    pipe = AutoPipelineForText2Image.from_pretrained(
        "./",  # current dir must contain model_index.json etc.
        torch_dtype=torch.float16,
        variant="fp16",
        safety_checker=None,
        requires_safety_checker=False
    )
    pipe.to(args.device)

    label_list = gen_label_list(args)
    gen_syn_images(pipe, label_list, args)


if __name__ == "__main__":
    main()
