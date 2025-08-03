import torch.nn as nn
import torch.nn.functional as F

class StudentModelTinyImageNet(nn.Module):
    def __init__(self, num_classes=10, feature_dim=512, input_size=32):
        super(StudentModelTinyImageNet, self).__init__()
        self.input_size = input_size
        # Dynamically adjust input size for fc1
        input_features = 3 * input_size * input_size
        self.fc1 = nn.Linear(input_features, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, num_classes)
        self.projection = nn.Linear(num_classes, feature_dim)  # Add projection layer

    def forward(self, x, project=False):
        # Ensure the input is flattened
        x = x.view(x.size(0), -1)  # Flatten the input tensor
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        if project:
            x = self.projection(x)
        return x