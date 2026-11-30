# AstroDINO — reproducing DINO / DINOv2 on DESI Legacy Survey galaxies

A runnable reproduction of **"AstroDINO: Self-Supervised Learning on Astronomical
Images"** (Viraj Manwadkar & Sagar Kapare, Stanford), built as a seeded,
configurable Python package rather than a notebook.

The paper asks a narrow and useful question: *do DINOv2 features, trained on
ImageNet-style natural images, carry information that is meaningful for
astronomical images they have never seen?* It answers it two ways — a
morphology classification probe on Galaxy Zoo 10 labels (section 5.2) and
attention maps from DINO ViT-S/8 used as unsupervised segmentation masks
(section 5.1). This repository reproduces both, then asks a follow-up the paper
does not: **how much of the gap to a larger backbone can you close by *adapting*
the small one instead of scaling it?**

<p align="center">
  <img src="docs/figures/method_comparison.png" alt="Top-1 accuracy and macro-F1 for each method, against the paper's reported accuracies" width="100%">
</p>

| Method | Trainable params | Top-1 accuracy | Macro-F1 |
|---|---:|---:|---:|
| Frozen ViT-S/14 + MLP (final epoch, paper's protocol) | 101,130 | 0.6657 | 0.6395 |
| Frozen ViT-S/14 + MLP (validation-selected) | 101,130 | 0.6694 | 0.6403 |
| Last block unfrozen + MLP | 1,876,362 | 0.7632 | 0.7444 |
| **LoRA rank 8 on (q, v) + MLP** | **113,418** | **0.7807** | **0.7589** |
| *paper, DINOv2 ViT-S/14* | — | *0.67* | *not reported* |
| *paper, DINOv2 ViT-L/14* | — | *0.73* | *not reported* |

Three things worth drawing out:

- **The paper's headline number reproduces.** Frozen ViT-S/14 embeddings plus a
  one-hidden-layer MLP give **66.6%** against the paper's reported **67%** — a
  0.4 point difference, well inside run-to-run noise.
- **Adapting beats scaling, and costs almost nothing.** LoRA on the last block's
  query and value projections reaches **78.1%**, above the paper's ViT-L/14
  (**73%**), while training **0.5% of the model's parameters** — about 12k
  adapter weights on top of the same frozen ViT-S/14.
- **LoRA also beats a full last-block unfreeze** (78.1% vs 76.3%) while training
  **144× fewer** backbone parameters (12,288 against 1,775,232), and overfits visibly less.

All numbers come from the author's original GPU runs, archived in
[`notebooks/`](notebooks/) and parsed into
[`results/recorded_metrics.json`](results/recorded_metrics.json). See
[Provenance](#provenance-of-the-numbers) for exactly what was run where.

---

## Contents

- [What changed from the notebooks](#what-changed-from-the-notebooks)
- [Install](#install)
- [Quickstart](#quickstart)
- [The dataset](#the-dataset)
- [Experiment 1 — morphology classification (paper §5.2)](#experiment-1--morphology-classification-paper-52)
- [Experiment 2 — adapting the backbone (beyond the paper)](#experiment-2--adapting-the-backbone-beyond-the-paper)
- [Experiment 3 — attention as segmentation (paper §5.1)](#experiment-3--attention-as-segmentation-paper-51)
- [Experiment 4 — embedding structure (paper figure 7)](#experiment-4--embedding-structure-paper-figure-7)
- [Configuration](#configuration)
- [Repository layout](#repository-layout)
- [Testing](#testing)
- [Provenance of the numbers](#provenance-of-the-numbers)
- [Citation](#citation)

---

## What changed from the notebooks

The repository started as two Colab notebooks. Everything they did still runs,
but as importable, tested modules. The changes that matter for reproducibility:

| Issue in the notebooks | What this repo does |
|---|---|
| Test accuracy reported from the **final epoch with no validation split** | A validation split is carved out of the training portion; the reported checkpoint is selected on validation macro-F1 and **test is evaluated exactly once** |
| Dataset SHA resolved at runtime (`HfApi().dataset_info(...).sha`), so the data silently re-pins whenever the Hub copy changes | The revision is **pinned in config** (`eed0f087…`), with a loud warning if you deliberately unset it |
| Hard-coded `/content/...` paths and a Colab `GITHUB_TOKEN` cell | Paths come from config; no notebook-host coupling |
| `raise RuntimeError` unless CUDA was present | Device resolves CUDA → MPS → CPU, with `--device` to force one |
| Globals redefined across cells (`EPOCHS`, `HEAD_LR` set twice with different values) | One validated config tree per run, snapshotted next to the results |
| Seeds set globally, but DataLoader workers left unseeded | `worker_init_fn` plus a seeded generator, so `num_workers > 0` stays deterministic |
| Feature cache keyed on a hand-built metadata dict | Cache keyed on a SHA-256 **fingerprint** of every input that can change an embedding; a stale cache can't be silently reused |
| `NameError` in V2 cell 6 (`OUTPUT_DIR_IMAGES` used before assignment) | Fixed; the figure stage owns its own directories |
| Results scattered across three ad-hoc output directories | One `runs/<name>/` per experiment: config, environment, metrics, history, predictions, figures |
| No tests | 118 tests, all offline and CPU-only |

Additions beyond a straight port: a **t-SNE / PCA embedding figure** (the paper's
figure 7, which the notebooks never produced), **ViT-B/L/g backbone support**
(the paper evaluates ViT-L/14, the notebooks only ViT-S/14), a **k-NN probe** on
raw embeddings, an optional **class-balanced loss**, a **multi-head consensus
mask** for segmentation, and `--limit` smoke runs that exercise the whole
pipeline on a few hundred images.

---

## Install

```bash
git clone https://github.com/senghok510/astro_dino_v2.git
cd astro_dino_v2
```

```bash
pip install -e .
```

For a GPU machine, install a CUDA-matched PyTorch **first**
(see [pytorch.org](https://pytorch.org/get-started/locally/)), then `pip install -e .`.

Development extras (pytest, ruff):

```bash
pip install -e ".[dev]"
```

The first run downloads ~2.5 GB of GZ10 images from the Hugging Face Hub and the
pretrained backbones from `torch.hub`. Both are cached afterwards.

---

## Quickstart

Reproduce everything, in order:

```bash
make all
```

Or stage by stage, via the CLI:

```bash
astrodino explore   --config configs/frozen_vits14.yaml
```

```bash
astrodino extract   --config configs/frozen_vits14.yaml
```

```bash
astrodino train     --config configs/frozen_vits14.yaml
```

```bash
astrodino train     --config configs/lora_vits14.yaml
```

```bash
astrodino attention --config configs/attention_vits8.yaml
```

```bash
astrodino embed     --config configs/frozen_vits14.yaml --method tsne
```

```bash
astrodino report
```

The same stages are also plain scripts, if you prefer running files:

```bash
python scripts/01_explore_dataset.py
python scripts/02_extract_features.py
python scripts/03_train_probe.py
python scripts/04_attention_segmentation.py
python scripts/05_adapt_backbone.py
python scripts/06_embedding_projection.py
python scripts/07_report.py
```

**Short on time or GPU?** Every stage takes `--limit`, which draws a stratified
subsample:

```bash
astrodino train --config configs/frozen_vits14.yaml --limit 2000 --epochs 5 --device cpu
```

Each run writes a self-describing directory:

```
runs/lora_vits14/
├── config.yaml                 # the exact resolved config
├── environment.json            # torch/sklearn versions, GPU, git commit
├── metrics.json                # accuracy, macro-F1, per-class scores, timings
├── lora_vits14_history.json    # per-epoch train/val curves
├── lora_vits14_best.pt         # trainable tensors only (kilobytes, not a backbone copy)
├── classification_report.txt
├── splits.npz                  # the exact train/val/test indices
├── test_predictions.npz        # predictions, probabilities, confusion counts
└── figures/
```

---

## The dataset

**Galaxy Zoo 10** morphology labels for **17,736** DESI Legacy Imaging Survey
DR10 galaxies, served through the
[Multimodal Universe](https://github.com/MultimodalUniverse/MultimodalUniverse)
collection as [`MultimodalUniverse/gz10`](https://huggingface.co/datasets/MultimodalUniverse/gz10),
pinned at revision `eed0f087b8e3eb3316d303a8244199c2667d46fb`.

![One example galaxy from each of the ten Galaxy Zoo morphology classes](docs/figures/class_examples.jpg)

The classes are strongly imbalanced — 2,645 Round smooth against 334
Cigar-shaped smooth, an 8:1 ratio — which is why **macro-F1 is reported
alongside accuracy everywhere** in this repo. Accuracy alone hides a model that
has quietly given up on the rare classes.

![GZ10 class distribution, from 2,645 Round smooth down to 334 Cigar-shaped smooth](docs/figures/class_distribution.png)

Splits are stratified and drawn from a fixed seed: 80% train / 20% test
following the paper, with 20% of the training portion held out for validation.
The **test split is identical across every method**, so the comparison table is
apples to apples.

---

## Experiment 1 — morphology classification (paper §5.2)

Resize to 224×224 (bicubic), normalise with ImageNet statistics, push through a
frozen DINOv2 ViT-S/14, and train a one-hidden-layer MLP (256 units, ReLU) on
the 384-d embeddings with Adam and cross-entropy for 30 epochs at batch size 64.

```bash
astrodino train --config configs/frozen_vits14.yaml
```

![Training loss and accuracy over 30 epochs for the frozen probe](docs/figures/probe_training_curves.png)

**Result: 66.6% Top-1 accuracy, 0.640 macro-F1**, against the paper's reported
**67%** for the same backbone.

![Confusion matrices for the frozen probe, as counts and normalised by true class](docs/figures/probe_confusion_matrices.png)

The confusion structure matches the paper's qualitative account closely. Edge-on
galaxies with and without a bulge separate cleanly (F1 0.81 and 0.85) — they are
visually distinctive. The spiral sub-classes bleed into each other, exactly as
the paper notes for labels 6 and 7: *Barred* and *Unbarred tight spiral* differ
by a subtle central bar that survives poorly at this cutout resolution. The
weakest class by far is **Disturbed** (F1 0.25), which is less a morphology than
a catch-all for irregularity.

To reproduce the paper's larger model (reported at 73%):

```bash
astrodino train --config configs/frozen_vitl14.yaml
```

---

## Experiment 2 — adapting the backbone (beyond the paper)

The paper's conclusion is that DINOv2 works well *out of the box*. The obvious
follow-up: if frozen ViT-S/14 gives 67% and frozen ViT-L/14 gives 73%, is that
gap really about model size, or just about nothing in the backbone having ever
seen a galaxy?

Three strategies, same frozen ViT-S/14, same initial head weights, same test split:

| Strategy | What trains | Backbone params trained |
|---|---|---:|
| `frozen` | the MLP head only | 0 |
| `lastblock` | the final transformer block + head | 1,775,232 |
| `lora` | rank-8 adapters on the last block's q and v projections + head | 12,288 |

```bash
python scripts/05_adapt_backbone.py
```

![Validation macro-F1 per epoch for the three adaptation strategies](docs/figures/adaptation_validation_f1.png)

The curves tell the story the final table can't. Both adapted runs jump past the
frozen probe within **two epochs**, then flatten. The full last-block unfreeze
peaks at epoch 6 and drifts downward with its training loss collapsing toward
zero — it is memorising. LoRA peaks later (epoch 11), higher, and decays more
gently: 12k adapter weights simply cannot overfit 11k training images the way 1.8M can.

![Training loss on a log scale for the three strategies](docs/figures/adaptation_training_loss.png)

Per class, LoRA improves **every** category, with the largest gains exactly where
the frozen probe was weakest:

![Per-class test F1 for the frozen probe versus LoRA, ordered by class support](docs/figures/per_class_f1.png)

| Class | Frozen F1 | LoRA F1 | Δ |
|---|---:|---:|---:|
| Cigar-shaped smooth (n=67) | 0.563 | 0.730 | **+0.167** |
| Disturbed (n=216) | 0.254 | 0.411 | **+0.157** |
| Merging (n=371) | 0.623 | 0.775 | +0.152 |
| Barred spiral (n=409) | 0.632 | 0.787 | +0.155 |
| Round smooth (n=529) | 0.763 | 0.884 | +0.120 |

The two rarest and hardest classes gain the most — but **Disturbed remains the
failure case at 0.41**, which is the honest limit of this result. If you want to
push on it, `--class-weights balanced` re-weights the loss by inverse frequency:

```bash
astrodino train --config configs/lora_vits14.yaml --class-weights balanced --name lora_balanced
```

---

## Experiment 3 — attention as segmentation (paper §5.1)

The original DINO ViT-S/8 is used here rather than DINOv2, because its 8×8
patches give a 28×28 grid — fine enough to resolve structure in a cutout.

```bash
astrodino attention --config configs/attention_vits8.yaml --indices 0 1 2
```

![Six DINO ViT-S/8 attention heads for one galaxy, each with its binary mask and overlay](docs/figures/attention_galaxy_0.jpg)

One detail is worth spelling out, because the paper's wording invites a
misreading. The paper keeps "pixels that cumulatively account for the top 40% of
attention mass (corresponding to a 0.6 threshold)". That is **not** a threshold
on individual attention values — thresholding raw values at 0.6 would select
nothing at all, since each of 784 patches carries roughly 0.001 of the mass. It
is a cutoff on the **cumulative** distribution of sorted attention. The
implementation in [`src/astrodino/attention.py`](src/astrodino/attention.py)
does the sort-and-cumsum, and
[`tests/test_attention.py`](tests/test_attention.py) pins the behaviour: the
retained mass lands within 2% of `1 - cutoff` for any cutoff, and a dedicated
test asserts that the mask is *not* a raw-value threshold.

The masks confirm the paper's observation: the heads lock onto genuine sources,
but do not separate them. The central galaxy and several unrelated background
objects land in the same mask — which is precisely the fragmentation /
over-segmentation problem the paper's section 6 sets out to solve. This repo
adds a **multi-head consensus mask** (pixels selected by ≥ N of 6 heads),
written to `attention_consensus.png`, as a less head-dependent starting point.

---

## Experiment 4 — embedding structure (paper figure 7)

The paper shows a t-SNE projection of the embeddings coloured by label and
discusses which classes separate. The notebooks never produced it; this stage does,
and adds a k-NN probe that measures the class structure present in the raw
embeddings **before any classifier is trained**:

```bash
astrodino embed --config configs/frozen_vits14.yaml --method tsne
```

Writes `runs/<name>/figures/embeddings_tsne.png` and reports k-NN (k=20)
accuracy and macro-F1 to `embeddings_tsne.json`. Use `--method pca` for a fast
linear projection.

---

## Configuration

Every run is fully described by one YAML file. The shipped configs:

| Config | Experiment |
|---|---|
| `configs/frozen_vits14.yaml` | paper §5.2, ViT-S/14 (reference 67%) |
| `configs/frozen_vitl14.yaml` | paper §5.2, ViT-L/14 (reference 73%) |
| `configs/lastblock_vits14.yaml` | final transformer block unfrozen |
| `configs/lora_vits14.yaml` | LoRA rank 8 on (q, v) |
| `configs/attention_vits8.yaml` | paper §5.1, DINO ViT-S/8 attention |
| `configs/smoke.yaml` | offline smoke run on generated images |

Any field can be overridden without editing a file:

```bash
astrodino train --config configs/lora_vits14.yaml --set lora.rank=16 --set lora.targets="q,k,v"
```

Configs are validated on load — an unknown backbone, a bad split fraction, an
image size that isn't a multiple of the patch size, or a typo'd key all fail
immediately with a message naming the problem, rather than halfway through
training.

---

## Repository layout

```
├── src/astrodino/
│   ├── config.py       # typed, validated, YAML-backed configuration
│   ├── data.py         # GZ10 loading, stratified splits, transforms
│   ├── backbones.py    # torch.hub DINO / DINOv2 loading
│   ├── models.py       # MLP head, LoRA adapters, the three adaptation modes
│   ├── features.py     # embedding extraction + fingerprinted cache
│   ├── engine.py       # train/eval loops, validation-based selection
│   ├── attention.py    # §5.1 cumulative-attention-mass masking
│   ├── metrics.py      # accuracy, macro-F1, per-class, confusion matrices
│   ├── plots.py        # every figure in this README
│   ├── pipeline.py     # one function per experiment stage
│   └── cli.py          # the `astrodino` command
├── scripts/            # the same stages as runnable files
├── configs/            # one YAML per experiment
├── tests/              # 118 offline, CPU-only tests
├── notebooks/          # the original Colab notebooks, with their outputs
├── results/            # recorded metrics parsed from those notebooks
└── docs/figures/       # the figures used above
```

---

## Testing

```bash
make test
```

118 tests, no GPU, no network, no dataset download — the real backbones are
replaced by a small stub and GZ10 by a deterministic generated stand-in, so the
whole pipeline (extract → train → attention → embed → report) is exercised end
to end in about 25 seconds.

What they actually pin down, beyond smoke coverage:

- **LoRA is a no-op at initialisation** — `B` starts at zero, so the wrapped
  projection is numerically identical to the frozen original, and only the `q`
  and `v` slices ever change.
- **The attention cutoff retains `1 - cutoff` of the mass**, across five
  cutoffs, and is not a raw-value threshold.
- **The selected epoch is the argmax of the validation curve**, and the restored
  model scores exactly what was reported for it.
- **Freeze bookkeeping matches the mode** — `lastblock` touches only the final
  block, `lora` only the four adapter matrices, verified by gradient presence.
- **Runs are reproducible** — identical seeds give identical loss curves and
  identical final metrics.
- **The cache fingerprint changes when preprocessing changes**.

---

## Provenance of the numbers

The metrics and figures above come from the author's original Colab runs on an
**NVIDIA A100-SXM4-40GB** with **PyTorch 2.11.0+cu130**, archived with their
outputs in [`notebooks/AstroDino_reproduce_V2.ipynb`](notebooks/AstroDino_reproduce_V2.ipynb).
They were not re-run in CI — training the full set needs a GPU and the 2.5 GB
dataset.

To keep that honest and checkable, the numbers are **parsed out of the notebook
outputs** rather than typed into this README by hand, and the figures are
rebuilt from the parsed file:

```bash
python scripts/extract_notebook_results.py   # notebooks -> results/recorded_metrics.json
python scripts/make_result_figures.py        # that JSON  -> docs/figures/*.png
python scripts/extract_notebook_figures.py   # notebook-rendered figures -> docs/figures/
```

Running the pipeline yourself writes the equivalent artefacts to
`runs/<name>/metrics.json` and `runs/<name>/figures/`, and `astrodino report`
aggregates them into `results/summary.json`. Expect small differences from
GPU non-determinism and library versions; the paper's own framing applies here
too — this is a **method reproduction, not a bit-exact replication**.

Caveat on the comparison table: the paper's ViT-L/14 number (73%) is quoted from
the paper, not reproduced here. `configs/frozen_vitl14.yaml` runs it if you have
the GPU budget.

---

## Citation

The paper this reproduces:

```bibtex
@misc{manwadkar_kapare_astrodino,
  title  = {AstroDINO: Self-Supervised Learning on Astronomical Images},
  author = {Manwadkar, Viraj and Kapare, Sagar},
  school = {Stanford University}
}
```

Methods and data it builds on: DINO ([Caron et al. 2021](https://arxiv.org/abs/2104.14294)),
DINOv2 ([Oquab et al. 2023](https://arxiv.org/abs/2304.07193)),
LoRA ([Hu et al. 2021](https://arxiv.org/abs/2106.09685)),
DESI Legacy Imaging Surveys ([Dey et al. 2019](https://arxiv.org/abs/1804.08657)),
and the Multimodal Universe ([Audenaert et al. 2024](https://arxiv.org/abs/2412.02527)).

## License

MIT — see [`pyproject.toml`](pyproject.toml).
