"""ImageNet-style preprocessing: PIL image -> normalized 1x3xHxW float tensor."""
from PIL import Image
from tinygrad import Tensor, dtypes

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

def preprocess(img:Image.Image, size:int, crop:int|None=None) -> Tensor:
  """crop=None: resize to size x size. crop=N: resize the short side to size, then center-crop N x N (torchvision's way)."""
  img = img.convert("RGB")
  if crop is None: img = img.resize((size, size), Image.BILINEAR)
  else:
    w, h = img.size
    img = img.resize((size * w // min(w, h), size * h // min(w, h)), Image.BILINEAR)
    l, t = (img.width - crop) // 2, (img.height - crop) // 2
    img = img.crop((l, t, l + crop, t + crop))
  x = Tensor(img.tobytes(), dtype=dtypes.uint8).reshape(img.height, img.width, 3).permute(2, 0, 1).float() / 255
  return ((x - Tensor(MEAN).reshape(3, 1, 1)) / Tensor(STD).reshape(3, 1, 1)).unsqueeze(0)
