import torch
import matplotlib.pyplot as plt
import argparse

# CIFAR-100 class names
cifar100_classes = [
    'apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle', 'bicycle', 'bottle',
    'bowl', 'boy', 'bridge', 'bus', 'butterfly', 'cactus', 'camel', 'can', 'castle', 'caterpillar',
    'cattle', 'chair', 'chimpanzee', 'clock', 'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup',
    'dinosaur', 'dolphin', 'elephant', 'flatfish', 'forest', 'fox', 'girl', 'hamster', 'house', 'kangaroo',
    'keyboard', 'lamp', 'lawn_mower', 'leopard', 'lion', 'lizard', 'lobster', 'man', 'maple_tree', 'motorcycle',
    'mountain', 'mouse', 'mushroom', 'oak_tree', 'orange', 'orchid', 'otter', 'palm_tree', 'pear', 'pickup_truck',
    'pine_tree', 'plain', 'plate', 'poppy', 'porcupine', 'possum', 'rabbit', 'raccoon', 'ray', 'road',
    'rocket', 'rose', 'sea', 'seal', 'shark', 'shrew', 'skunk', 'skyscraper', 'snail', 'snake',
    'spider', 'squirrel', 'streetcar', 'sunflower', 'sweet_pepper', 'table', 'tank', 'telephone', 'television', 'tiger',
    'tractor', 'train', 'trout', 'tulip', 'turtle', 'wardrobe', 'whale', 'willow_tree', 'wolf', 'woman',
    'worm'
]

# Example Tiny-ImageNet class-to-index map (you should replace this with actual labels if available)
tiny_imagenet_classes = {
    "goldfish": 1,
    "cartoon": 2,
    # ... add your own mapping here
}

def denormalize(img_tensor, mean, std):
    mean = torch.tensor(mean).reshape(3, 1, 1)
    std = torch.tensor(std).reshape(3, 1, 1)
    return img_tensor * std + mean

def show_images(images, labels, mean, std, label_index=None, class_name=None, class_names=None, num=10):
    if label_index is not None:
        indices = (labels == label_index).nonzero(as_tuple=True)[0]
        images = images[indices]

    images = images[:num]
    fig, axes = plt.subplots(1, len(images), figsize=(15, 2))
    for i, ax in enumerate(axes):
        img = denormalize(images[i].cpu(), mean, std)
        img = img.permute(1, 2, 0).clamp(0, 1).numpy()
        ax.imshow(img)
        ax.set_title(f"{class_name}" if class_name else "")
        ax.axis("off")
    plt.tight_layout()
    plt.show()

def main():








    parser = argparse.ArgumentParser()
    parser.add_argument('--file', type=str, required=True, help='Path to .pt file')
    parser.add_argument('--dataset', type=str, required=True, choices=['cifar100', 'tiny-imagenet'])
    parser.add_argument('--class_name', type=str, default=None, help='Class name to filter by')
    parser.add_argument('--num', type=int, default=10, help='Number of images to show')
    args = parser.parse_args()

    dataset_mean_std = {
        'cifar100': ([0.5071, 0.4866, 0.4409], [0.2673, 0.2564, 0.2762]),
        'tiny-imagenet': ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    }

    mean, std = dataset_mean_std[args.dataset]
    data = torch.load(args.file)

    print(f"Type of loaded object: {type(data)}")

    if isinstance(data, dict):
        print("Keys in dict:", data.keys())
    elif isinstance(data, tuple):
        print("Tuple length:", len(data))
    else:
        print("Content preview:", data) 

    if isinstance(data, dict):
        images, labels = data['data'], data['labels']
    elif isinstance(data, tuple) and len(data) == 2:
        images, labels = data
    else:
        raise ValueError("Unknown file format. Expected a dict or a (images, labels) tuple.")

    if args.class_name:
        if args.dataset == 'cifar100':
            if args.class_name not in cifar100_classes:
                raise ValueError(f"{args.class_name} not found in CIFAR-100 classes.")
            label_index = cifar100_classes.index(args.class_name)
        else:
            if args.class_name not in tiny_imagenet_classes:
                raise ValueError(f"{args.class_name} not found in Tiny-ImageNet classes.")
            label_index = tiny_imagenet_classes[args.class_name]
    else:
        label_index = None

    print(f"Loaded {images.shape[0]} images from {args.file}")
    show_images(images, labels, mean, std, label_index=label_index, class_name=args.class_name, class_names=cifar100_classes, num=args.num)

if __name__ == "__main__":
    main()
