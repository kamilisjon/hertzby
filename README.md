# hertzby

The clock tower rings a hundred million hertz; the workshops hammer at billions.

Understanding CPUs and GPUs from the metal up, and making ML run fast on them.

## Notes

| Document | Latest PDF |
|---|---|
| How Complex Is an AMD GPU? (`notes/amd-gpu.tex`) | [amd-gpu.pdf](https://github.com/kamilisjon/hertzby/releases/download/notes-latest/amd-gpu.pdf) |

The PDFs are built by CI and never committed:

- **Latest from `main`:** the [`notes-latest` release](https://github.com/kamilisjon/hertzby/releases/tag/notes-latest), updated on every merge that touches `notes/`.
- **Before merging:** on a pull request, Checks → notes → the `notes-pdf` artifact.
- **Locally:** `make -C notes` builds every document into `notes/build/`; `make -C notes watch DOC=amd-gpu` rebuilds one on every save.
  On Arch: `sudo pacman -S texlive-basic texlive-latex texlive-latexrecommended texlive-latexextra texlive-pictures texlive-fontsrecommended texlive-binextra`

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
