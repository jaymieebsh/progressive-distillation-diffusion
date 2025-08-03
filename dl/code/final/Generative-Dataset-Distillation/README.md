# Generative Dataset Distillation Based on Diffusion Model

## Installation

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended)

### Required Packages
Install the following packages:
```bash
pip install torch torchvision matplotlib numpy tqdm albumentations diffusers transformers pillow
```

## Running Submission Scripts

### For CIFAR-100 Dataset

```bash
python submit_cifar100.py --dataset cifar100 --ipc 10 --aug_n 0 --size 32
```

Parameters:
- `--dataset`: Dataset to use (cifar100)
- `--ipc`: Images per class (default: 10)
- `--aug_n`: Number of augmentations per image (default: 0)
- `--size`: Resolution of generated images (default: 32)
- `--save_image_path`: Path to save generated images (default: './generated_images')
- `--batch_size`: Batch size for training (default: 8)

### For Tiny-ImageNet Dataset

```bash
python submit_tiny200.py --dataset tiny-imagenet --ipc 50 --aug_n 4 --size 64
```

Parameters:
- `--dataset`: Dataset to use (tiny-imagenet)
- `--ipc`: Images per class (default: 50)
- `--aug_n`: Number of augmentations per image (default: 4)
- `--size`: Resolution of generated images (default: 64)
- `--save_image_path`: Path to save generated images (default: './generated_images')
- `--batch_size`: Batch size for training (default: 8)

## Expected Outputs

The submission scripts will:
1. Load a pre-trained diffusion model
2. Generate synthetic images based on class labels
3. Apply specified augmentations
4. Save the generated images as a PyTorch tensor (.pt file)

Output files:
- CIFAR-100: `cifar100.pt`
- Tiny-ImageNet: `tinyimagenet.pt`

## Verifying Generated Files

You can verify the generated .pt files using the test script:

```bash
python test.py
```

This will print the shape of the loaded tensor files for both datasets if they exist in the expected locations.

## Viewing Generated Images

You can visualize the generated images using the provided viewing scripts:

### Basic Image Viewing

To view basic images from a generated .pt file:

```bash
python generation.py --file cifar100.pt --dataset cifar100 --num 10
```

Parameters:
- `--file`: Path to the generated .pt file (required)
- `--dataset`: Dataset type for normalization values (required, either 'cifar100' or 'tiny-imagenet')
- `--num`: Number of images to display (default: 10)

### Advanced Image Viewing with Class Filtering

For more detailed visualization including class filtering:

```bash
python generation1.py --file cifar100.pt --dataset cifar100 --class_name apple --num 5
```

Additional parameter:
- `--class_name`: Filter images by specific class name