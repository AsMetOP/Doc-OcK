# ml/train.py  (excerpt — the model architecture used before export)
import torch
import torch.nn as nn
import torchvision.models as models

class ChestXRayClassifier(nn.Module):
    """
    WHY DenseNet-121?
    - Dense connections mean every layer receives gradients from ALL subsequent layers.
    - This solves the vanishing gradient problem that plagued deep networks before 2017.
    - It was used in CheXNet (Rajpurkar et al., 2017) — the first model to match
      radiologist-level accuracy on chest X-rays. We're standing on that foundation.
    """
    def __init__(self, num_classes: int = 14):
        super().__init__()
        # Load DenseNet-121 pretrained on ImageNet (transfer learning)
        # WHY transfer learning? Medical datasets are small (10k-100k images).
        # ImageNet features (edges, textures, shapes) transfer well to X-rays.
        backbone = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        
        # Replace the classifier head for our task
        # Original DenseNet head: 1024 → 1000 (ImageNet classes)
        # Our head: 1024 → num_classes (chest pathologies)
        in_features = backbone.classifier.in_features  # 1024
        backbone.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(p=0.3),       # Dropout prevents overfitting on small datasets
            nn.Linear(512, num_classes),
            nn.Sigmoid()             # Sigmoid (not Softmax) — multi-label classification
                                     # A patient can have BOTH pneumonia AND effusion
        )
        self.model = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)