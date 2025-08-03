import torch
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
import argparse

def denormalize(img_tensor, mean, std):
    mean = torch.tensor(mean).reshape(3, 1, 1)
    std = torch.tensor(std).reshape(3, 1, 1)
    return img_tensor * std + mean

def show_images(images, mean, std, num=10):
    images = images[:num]
    fig, axes = plt.subplots(1, num, figsize=(15, 2))
    for i, ax in enumerate(axes):
        img = denormalize(images[i].cpu(), mean, std)
        img = img.permute(1, 2, 0).clamp(0, 1).numpy()
        ax.imshow(img)
        ax.axis("off")
    plt.tight_layout()
    plt.show()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', type=str, required=True, help='Path to .pt file')
    parser.add_argument('--dataset', type=str, required=True, choices=['cifar100', 'tiny-imagenet'])
    parser.add_argument('--num', type=int, default=10, help='Number of images to show')
    args = parser.parse_args()

    dataset_mean_std = {
        'cifar100': ([0.5071, 0.4866, 0.4409], [0.2673, 0.2564, 0.2762]),
        'tiny-imagenet': ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    }

    mean, std = dataset_mean_std[args.dataset]
    images = torch.load(args.file)

    print(f"Loaded {images.shape[0]} images from {args.file}")
    show_images(images, mean, std, num=args.num)

if __name__ == "__main__":
    main()
