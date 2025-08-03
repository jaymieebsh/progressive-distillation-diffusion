import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torchvision.models import resnet18
from PIL import Image
from tqdm import tqdm

# Downsample function
def downsample_image(image, size):
    return image.resize((size, size), Image.BICUBIC)

# Distillation loss
def distillation_loss(student_output, teacher_images, feature_extractor):
    # Extract features from teacher images
    teacher_features = feature_extractor(teacher_images)
    # Compute MSE loss between student output and teacher features
    return nn.MSELoss()(student_output, teacher_features)

# Classifier guidance loss
def classifier_guidance_loss(batch_images_tensor, labels, classifier):
    classifier.eval()
    with torch.no_grad():
        teacher_logits = classifier(batch_images_tensor)  # Use image tensors as input
    return nn.CrossEntropyLoss()(teacher_logits, labels)

# Data augmentation
def augment_image(image, size):
    transform = transforms.Compose([
        transforms.RandomCrop(size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor()
    ])
    return transform(image)

# Progressive distillation for TinyImageNet
def progressive_distillation_tinyimagenet(pipe, student_model, classifier, feature_extractor, label_list, args):
    optimizer = optim.Adam(student_model.parameters(), lr=1e-4)
    student_model.train()

    batch_images = []
    batch_teacher_outputs = []
    batch_labels = []
    all_generated_images = []  # List to store all generated images

    for prompt in tqdm(label_list, total=len(label_list), position=0):
        for i in range(10):  # Ensure 10 images are generated per class
            # Step 1: Generate high-resolution image (256x256)
            high_res_image = pipe(prompt=prompt, num_inference_steps=50, guidance_scale=7.5).images[0]

            # Step 2: Downsample to mid-resolution (64x64)
            mid_res_image = downsample_image(high_res_image, size=64)

            # Step 3: Downsample to the target resolution specified in args
            low_res_image = downsample_image(mid_res_image, size=args.size)

            # Step 4: Apply data augmentation with the correct size
            augmented_image = augment_image(low_res_image, size=args.size)

            # Add to batch
            batch_images.append(augmented_image.unsqueeze(0))
            batch_teacher_outputs.append(transforms.ToTensor()(low_res_image).unsqueeze(0))
            batch_labels.append(torch.tensor([label_list.index(prompt)]))

            # Save the generated image tensor
            all_generated_images.append(transforms.ToTensor()(low_res_image))

        # Process batch when it reaches a certain size
        if len(batch_images) >= args.batch_size:
            batch_images_tensor = torch.cat(batch_images).to(args.device)
            batch_teacher_outputs_tensor = torch.cat(batch_teacher_outputs).to(args.device)
            batch_labels_tensor = torch.cat(batch_labels).to(args.device)

            # Forward pass
            student_output = student_model(batch_images_tensor, project=True)  # Use projection layer
            teacher_features = feature_extractor(batch_teacher_outputs_tensor)

            # Compute losses
            loss_distillation = nn.MSELoss()(student_output, teacher_features)
            loss_classifier = classifier_guidance_loss(batch_images_tensor, batch_labels_tensor, classifier)

            # Backpropagation and optimization
            loss = loss_distillation + loss_classifier
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Clear batch
            batch_images = []
            batch_teacher_outputs = []
            batch_labels = []

    # Save all generated images to a .pt file
    all_generated_images_tensor = torch.stack(all_generated_images)
    torch.save(all_generated_images_tensor, f'{args.dataset}_ipc{args.ipc}.pt')
    print(f"✅ All {all_generated_images_tensor.shape[0]} images have been saved to {args.dataset}_ipc{args.ipc}.pt")