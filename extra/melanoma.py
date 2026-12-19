#!/usr/bin/env python3
"""Classify a skin-lesion image from HAM10000 with a ResNet-18 in tinygrad, and show it.

  DEV=CPU:X86 python3 extra/melanoma.py                 # a random image
  DEV=CPU:X86 python3 extra/melanoma.py ISIC_0024306    # a specific one

The first run downloads the dataset and model (about 2.8 GB) into ~/.cache/hertzby/ham10000/. Both are CC BY-NC 4.0:
  dataset  HAM10000, https://github.com/ptschandl/HAM10000_dataset (via https://zenodo.org/records/17702692)
  model    https://huggingface.co/sfczaa/ddpm-derm-c1-seed2
"""
import csv, pathlib, random, sys, zipfile
from PIL import Image
from tinygrad import Tensor
from tinygrad.helpers import fetch, Timing, colored
from tinygrad.nn.state import torch_load, load_state_dict
from hertzby import CACHE
from hertzby.models.resnet import ResNet18
from hertzby.data.imagenet import preprocess

DATA = CACHE / "ham10000"
ZENODO = "https://zenodo.org/api/records/17702692/files/{}/content"  # mirror of HAM10000
MODEL_URL = "https://huggingface.co/sfczaa/ddpm-derm-c1-seed2/resolve/main/deploy_weights.pt"
MODEL_SHA256 = "85910296186433c6cdad2d82368646c983b586ec861d605c1338317fb8306a53"
NAMES = {"akiec": "actinic keratosis", "bcc": "basal cell carcinoma", "bkl": "benign keratosis", "df": "dermatofibroma",
         "mel": "melanoma", "nv": "melanocytic nevus (mole)", "vasc": "vascular lesion"}  # in the model's output order

def download_dataset():
  fetch(ZENODO.format("HAM10000_metadata.csv"), DATA / "HAM10000_metadata.csv")
  if not (images := DATA / "images").exists():
    with zipfile.ZipFile(fetch(ZENODO.format("HAM10000_all_images.zip"), DATA / "HAM10000_all_images.zip")) as z:
      images.mkdir()
      for m in z.infolist():
        if (name := pathlib.Path(m.filename).name).startswith("ISIC_"): (images / name).write_bytes(z.read(m))

def load_model() -> ResNet18:
  model = ResNet18(len(NAMES))
  load_state_dict(model, torch_load(Tensor(fetch(MODEL_URL, DATA / "resnet18.pt", sha256=MODEL_SHA256)))["model_state_dict"], verbose=False)
  return model

def main():
  download_dataset()
  model = load_model()

  truth = {r["image_id"]: r["dx"] for r in csv.DictReader(open(DATA / "HAM10000_metadata.csv"))}
  image_id = sys.argv[1] if len(sys.argv) > 1 else random.choice(sorted(truth))
  img = Image.open(DATA / "images" / f"{image_id}.jpg")
  with Timing("inference, including compile: "): probs = model(preprocess(img, 128)).softmax(-1)[0].tolist()

  dx, ranked = truth[image_id], sorted(zip(NAMES, probs), key=lambda cp: -cp[1])
  print(f"{image_id}: true diagnosis {dx} ({NAMES[dx]})")
  for c, p in ranked[:3]: print(f"  {p:6.1%}  {c:5s} {NAMES[c]}")
  print("  " + (colored("correct", "green") if ranked[0][0] == dx else colored("wrong", "red")) + " top-1")
  img.show()

if __name__ == "__main__": main()
