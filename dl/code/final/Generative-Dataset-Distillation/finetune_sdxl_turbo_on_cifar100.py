import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from PIL import Image
from tqdm import tqdm

from diffusers import AutoPipelineForText2Image
from transformers import CLIPProcessor, CLIPModel

# ========== CONFIG ==========
LOCAL_MODEL_PATH = "./"  # local SDXL-Turbo directory
SAVE_PATH = "./sdxl-turbo-finetuned-cifar100-fast"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8
EPOCHS = 1  # ✅ Fast training
IMAGE_SIZE = 256
SELECTED_CLASSES = [
    'bear', 'bicycle', 'cloud', 'porcupine', 'television',
    'lamp', 'castle', 'apple', 'beaver', 'lion'
]
# ============================

# 1. Dataset and Resize
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])
dataset_full = datasets.CIFAR100(root="./data", train=True, download=True, transform=transform)

# Filter dataset to selected classes only
class_to_idx = {cls_name: i for i, cls_name in enumerate(dataset_full.classes)}
selected_class_ids = [class_to_idx[c] for c in SELECTED_CLASSES]
filtered_indices = [i for i, (_, label) in enumerate(dataset_full) if label in selected_class_ids]
dataset = Subset(dataset_full, filtered_indices)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# 2. Load Model
pipe = AutoPipelineForText2Image.from_pretrained(
    LOCAL_MODEL_PATH,
    torch_dtype=torch.float16,
    variant="fp16",
    safety_checker=None,
    requires_safety_checker=False
).to(DEVICE)
pipe.enable_model_cpu_offload()

# 3. Load CLIP
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

def extract_clip_features(images_pil):
    inputs = clip_processor(images=images_pil, return_tensors="pt").to(DEVICE)
    features = clip_model.get_image_features(**inputs)
    return features / features.norm(p=2, dim=-1, keepdim=True)

# 4. Optimizer
optimizer = torch.optim.Adam(pipe.unet.parameters(), lr=1e-5)

# 5. Training Loop
for epoch in range(EPOCHS):
    for i, (real_imgs, labels) in enumerate(tqdm(loader, desc=f"Epoch {epoch+1}")):
        real_imgs = real_imgs.to(DEVICE)
        class_prompts = [dataset_full.classes[label] for label in labels]

        gen_imgs = []
        with torch.no_grad():
            for prompt in class_prompts:
                img = pipe(prompt=prompt, num_inference_steps=1, guidance_scale=0.0).images[0]
                gen_imgs.append(img)

        real_pils = [transforms.ToPILImage()(img.cpu()) for img in real_imgs]
        real_feats = extract_clip_features(real_pils)
        gen_feats = extract_clip_features(gen_imgs)

        loss = F.mse_loss(real_feats, gen_feats)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if i % 10 == 0:
            print(f"[Epoch {epoch+1}, Step {i}] Loss: {loss.item():.4f}")

# 6. Save Model
os.makedirs(SAVE_PATH, exist_ok=True)
pipe.save_pretrained(SAVE_PATH)
print(f"\n✅ Fast fine-tuned model saved to: {SAVE_PATH}")
