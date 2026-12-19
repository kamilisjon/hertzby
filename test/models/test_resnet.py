"""ResNet-18 loads torchvision's ImageNet weights and recognizes a hen. Run: python3 -m unittest discover test"""
import pathlib, unittest
from PIL import Image
from tinygrad import Tensor
from tinygrad.helpers import fetch
from tinygrad.nn.state import torch_load, load_state_dict, get_state_dict
from hertzby.models.resnet import ResNet18
from hertzby.data.imagenet import preprocess

WEIGHTS = "https://download.pytorch.org/models/resnet18-5c106cde.pth"
WEIGHTS_SHA256 = "5c106cde386e87d4033832f2996f5493238eda96ccf559d1d62760c4de0613f8"
HEN, COCK = 8, 7  # ImageNet class indices

class TestResNet18(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.model, weights = ResNet18(), torch_load(Tensor(fetch(WEIGHTS, sha256=WEIGHTS_SHA256)))
    # this older checkpoint has no num_batches_tracked (only used in training); every other name must match
    missing = {k for k in get_state_dict(cls.model) if k not in weights and not k.endswith("num_batches_tracked")}
    assert not missing and set(weights) <= set(get_state_dict(cls.model)), (missing, set(weights) - set(get_state_dict(cls.model)))
    load_state_dict(cls.model, weights, strict=False, verbose=False)

  def test_hen(self):
    probs = self.model(preprocess(Image.open(pathlib.Path(__file__).parent / "hen.jpg"), 256, crop=224)).softmax(-1)[0]
    self.assertIn(probs.argmax().item(), (HEN, COCK))
    self.assertAlmostEqual(probs.sum().item(), 1.0, places=4)

if __name__ == "__main__": unittest.main()
