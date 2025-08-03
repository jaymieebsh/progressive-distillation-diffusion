import torch.nn as nn
import torch.nn.functional as F

class StudentModel(nn.Module):
    def __init__(self, num_classes, feature_dim=512):
        super(StudentModel, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(128 * 8 * 8, 256)
        self.fc2 = nn.Linear(256, num_classes)
        self.projection = nn.Linear(num_classes, feature_dim)  # Add projection layer

    def forward(self, x, project=False):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        if project:
            x = self.projection(x)  # Apply projection if needed
        return x