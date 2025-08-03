import torch

# cifar100_data = torch.load('./sample_submission/cifar100.pt')
# tinyimagenet_data = torch.load('./sample_submission/tinyimagenet.pt')

cifar100_data = torch.load('./sample_submission/cifar100.pt')
tinyimagenet_data = torch.load('./sample_submission/tinyimagenet.pt')

print("CIFAR100 shape:", cifar100_data.shape)
print("TinyImageNet shape:", tinyimagenet_data.shape)