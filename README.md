# hertzby

## Notes

- [How Complex Is an AMD GPU?](https://github.com/kamilisjon/hertzby/releases/download/notes-latest/amd-gpu.pdf)
- [How to Maximize Computer Vision Inference Performance on an iGPU?](https://github.com/kamilisjon/hertzby/releases/download/notes-latest/igpu-vision.pdf)

Built by CI from `notes/`. To rebuild locally, ask your LLM for the commands to set up LaTeX on your system, then run `make -C notes`.

## Setup

```
git clone https://github.com/kamilisjon/hertzby.git
cd hertzby
python3 -m pip install -e .
```

## Examples

```
DEV=CPU:X86 python3 extra/melanoma.py
```
