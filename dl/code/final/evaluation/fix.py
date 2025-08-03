import torch

# Load the original data
cifar100_data = torch.load('./cifar100.pt')
# tinyimagenet_data = torch.load('./sample_submission/tinyimagenet.pt')

# Subset the data to match the expected size
# CIFAR100: 10 samples per class * 100 classes = 1,000 samples
cifar100_subset = cifar100_data[:1000]

# TinyImageNet: 10 samples per class * 200 classes = 2,000 samples
# tinyimagenet_subset = tinyimagenet_data[:2000]

# Save the subsets back to the sample_submission directory
torch.save(cifar100_subset, './sample_submission/cifar100.pt')
# torch.save(tinyimagenet_subset, './sample_submission/tinyimagenet.pt')

print("Fixed CIFAR100 shape:", cifar100_subset.shape)
# print("Fixed TinyImageNet shape:", tinyimagenet_subset.shape)