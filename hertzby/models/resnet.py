"""ResNet-18 in tinygrad, with torchvision's attribute names so torchvision-style checkpoints load by name."""
from tinygrad import Tensor, nn

class BasicBlock:
  def __init__(self, cin:int, cout:int, stride:int):
    self.conv1, self.bn1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm(cout)
    self.conv2, self.bn2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm(cout)
    self.downsample = [nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm(cout)] if stride != 1 or cin != cout else []
  def __call__(self, x:Tensor) -> Tensor:
    out = self.bn2(self.conv2(self.bn1(self.conv1(x)).relu()))
    return (out + (x.sequential(self.downsample) if self.downsample else x)).relu()

class ResNet18:
  def __init__(self, num_classes:int=1000):
    self.conv1, self.bn1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm(64)
    self.layer1 = [BasicBlock(64, 64, 1), BasicBlock(64, 64, 1)]
    self.layer2 = [BasicBlock(64, 128, 2), BasicBlock(128, 128, 1)]
    self.layer3 = [BasicBlock(128, 256, 2), BasicBlock(256, 256, 1)]
    self.layer4 = [BasicBlock(256, 512, 2), BasicBlock(512, 512, 1)]
    self.fc = nn.Linear(512, num_classes)
  def __call__(self, x:Tensor) -> Tensor:
    x = self.bn1(self.conv1(x)).relu().max_pool2d(kernel_size=3, stride=2, padding=1)
    x = x.sequential(self.layer1 + self.layer2 + self.layer3 + self.layer4)
    return self.fc(x.mean((2, 3)))
