# Deep Learning Project

This repository contains code for training and evaluating generative models on TinyImage and CIFAR datasets.

## Getting Started

Before proceeding with any part of this project, please read the README files in the respective folders for detailed instructions.

## Workflow

### Step 1: Generate Model Files

To generate the model files (.pt files) for both TinyImage and CIFAR datasets:

1. Navigate to the generative folder:
   ```
   cd Generative-Dataset-Distillation-Based-on-Diffusion-Model(Novelity)
   ```

2. Run the submission code:
   ```
   python .....py
   ```
   
   This will generate `.pt` model files for both TinyImage and CIFAR datasets.

### Step 2: Evaluate the Models

After obtaining the `.pt` files from the previous step:

1. Navigate to the evaluation folder:
   ```
   cd ../evaluation
   ```

2. Run the evaluation code:
   ```
   python evaluate.py --model_path /path/to/your/model.pt
   ```

   Replace `/path/to/your/model.pt` with the path to the `.pt` file generated in Step 1.

## Folder Structure

- `Generative-Dataset-Distillation-Based-on-Diffusion-Model(Novelity)/`: Contains code for training and generating model files
- `evaluation/`: Contains code for evaluating the generated models

## Important Notes

- Make sure to read the README files in each folder before executing any code
- The generated `.pt` files are required for the evaluation process
- Different configurations may be required for TinyImage vs. CIFAR datasets