"""ImageNet preprocessing: output shape for both sizing modes, and the normalization values."""
import unittest
from PIL import Image
from hertzby.data.imagenet import preprocess, MEAN, STD

class TestPreprocess(unittest.TestCase):
  def test_resize(self):
    self.assertEqual(preprocess(Image.new("RGB", (600, 450)), 128).shape, (1, 3, 128, 128))

  def test_resize_and_crop(self):
    self.assertEqual(preprocess(Image.new("RGB", (600, 450)), 256, crop=224).shape, (1, 3, 224, 224))
    self.assertEqual(preprocess(Image.new("RGB", (300, 800)), 256, crop=224).shape, (1, 3, 224, 224))  # portrait too

  def test_normalization(self):  # a solid color comes out as (value/255 - mean) / std in every pixel
    rgb = (255, 128, 0)
    x = preprocess(Image.new("RGB", (32, 32), rgb), 16)
    for c in range(3):
      expected = (rgb[c] / 255 - MEAN[c]) / STD[c]
      self.assertAlmostEqual(x[0, c].min().item(), expected, places=4)
      self.assertAlmostEqual(x[0, c].max().item(), expected, places=4)

  def test_grayscale_input(self):  # non-RGB images are converted, so the channel count is always 3
    self.assertEqual(preprocess(Image.new("L", (64, 64)), 32).shape, (1, 3, 32, 32))

if __name__ == "__main__": unittest.main()
