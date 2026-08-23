# Text-to-Image Generation with GANs

A conditional Generative Adversarial Network that synthesises **64×64 images
from natural-language text prompts**, trained on the Oxford-102 Flowers
dataset. The architecture is based on Reed et al., *"Generative Adversarial
Text to Image Synthesis"* (ICML 2016) — the original text-to-image GAN
(**GAN-CLS**) — and uses a **frozen, pretrained CLIP text encoder** so the model
never has to learn language from scratch (transfer learning).

> **Example:** prompt `"a bright yellow flower with a dark center"` → the
> generator produces flower images matching that description.

---

## Why this project is interesting

- **Conditional generation, not just a plain GAN.** Both the generator *and*
  the discriminator are conditioned on the caption. The discriminator is
  **matching-aware**: it learns to reject an image that is realistic but does
  *not* match its caption — this is what forces the generator to actually use
  the text.
- **Transfer learning.** Captions are embedded with a frozen CLIP text tower
  (pretrained on 400M image–text pairs). Reusing that semantic understanding,
  and **caching the embeddings once**, removes the cost of learning/running a
  text encoder during GAN training. See [benchmarking](#benchmarking-the-transfer-learning-speedup).
- **Runs 100% free.** Everything trains on a free Google Colab / Kaggle GPU.
  No paid APIs, no paid compute, public dataset.

---

## Architecture

```
   text prompt ──► CLIP text encoder (frozen) ──► 512-d embedding
                                                        │
   noise z (100-d) ───────────────────────────────────►│
                                                        ▼
                                               ┌──────────────────┐
                                               │    Generator     │  transposed
                                               │  (conditional)   │  convolutions
                                               └──────────────────┘
                                                        │  64×64×3 image
                                                        ▼
   real / fake image + text ──►  ┌──────────────────────────────────┐
                                 │  Matching-aware Discriminator     │ ──► real / fake
                                 │  (GAN-CLS: 3 pair types)          │
                                 └──────────────────────────────────┘
```

**GAN-CLS discriminator training** uses three kinds of pairs:

| Pair                          | Target |
|-------------------------------|--------|
| real image + matching caption | real   |
| real image + wrong caption    | fake   |
| generated image + caption     | fake   |

The generator is trained to make (generated image + caption) be classified as real.

Model size: generator ≈ **4.7M** params, discriminator ≈ **3.2M** params.

---

## Repository layout

```
text-to-image-gan/
├── src/
│   ├── models.py         # Generator + matching-aware Discriminator (GAN-CLS)
│   ├── text_encoder.py   # frozen pretrained CLIP text encoder (transfer learning)
│   ├── dataset.py        # serves cached images + caption embeddings
│   ├── precompute.py     # download data, build captions, cache CLIP embeddings
│   ├── train.py          # GAN-CLS training loop
│   ├── generate.py       # generate images from a text prompt
│   └── utils.py          # seeding, checkpoints, image grids
├── configs/flowers64.yaml
├── scripts/
│   ├── smoke_test.py         # full pipeline test on random data (CPU, seconds)
│   └── benchmark_transfer.py # measures the transfer-learning speedup
├── notebooks/colab_train.ipynb   # end-to-end on a free Colab GPU
├── requirements.txt
└── README.md
```

---

## Quickstart (free GPU on Google Colab)

The easiest path is the notebook: open `notebooks/colab_train.ipynb` in Colab,
set the runtime to **GPU** (`Runtime → Change runtime type → T4 GPU`), and run
all cells. Or do it manually:

```bash
# 0. install
pip install -r requirements.txt

# 1. prepare data: downloads Oxford-102 Flowers, builds captions,
#    and caches frozen-CLIP embeddings (~5-10 min on Colab)
python -m src.precompute --data_dir data/flowers --caption_mode template

# 2. train (~1-2 hrs on a free T4 GPU for 200 epochs at 64x64)
python -m src.train --config configs/flowers64.yaml

# 3. generate from a prompt
python -m src.generate \
    --checkpoint outputs/flowers64/checkpoints/gan_epoch_199.pt \
    --prompt "a bright yellow flower with a dark center" \
    --n 8 --out samples/yellow.png
```

Training writes sample grids every epoch to `outputs/flowers64/samples/`, so you
can watch the flowers emerge from noise over time.

### Verify the code without any dataset or GPU

```bash
python scripts/smoke_test.py
```

This fabricates tiny random data and runs the real train → checkpoint →
generate loop end-to-end on CPU in a few seconds. Use it to confirm the code
works on your machine before committing to a full training run.

---

## Captions: two modes

`precompute.py` supports two caption sources:

- **`template`** (default, fully self-contained): builds captions from each
  image's flower class, e.g. *"a photo of a pink primrose, a type of flower"*.
  Nothing extra to download.
- **`reed`** (recommended for best quality): uses the real per-image captions
  from Reed et al. (ICML 2016). Point `--captions_dir` at their extracted
  `.txt` files. Ten human-written captions per image gives noticeably richer
  text conditioning.

---

## Benchmarking the transfer-learning speedup

Because the CLIP text encoder is frozen and its embeddings are **precomputed
once**, each training step skips text encoding entirely. To measure how much
time that saves versus re-encoding captions every step, run:

```bash
# on Colab (GPU): compares cached vs. live-CLIP encoding
python scripts/benchmark_transfer.py --steps 100 --compare_live_clip
```

It prints a **measured** per-step time reduction on *your* hardware. Cite that
number — don't guess one (see the note below).

---

## Results

*(Fill this in after your own training run — replace with your real grids.)*

| Epoch | Samples |
|-------|---------|
| 10    | `assets/epoch_010.png` |
| 100   | `assets/epoch_100.png` |
| 200   | `assets/epoch_199.png` |

Copy the grids from `outputs/flowers64/samples/` into `assets/` and update the
paths above so they render on GitHub.

---

## A note on resume claims (please read)

This repo lets you make **honest, defensible** claims in interviews. Two things
to keep accurate:

1. **The "60% less training time" figure.** Only put a number on your resume
   that you actually measured with `scripts/benchmark_transfer.py` on your own
   run. Interviewers at good companies *will* ask "how did you measure that?" —
   having a script that produces the number is a strong answer; a made-up
   number is a liability.
2. **"Progressive training."** This repo trains at a fixed 64×64 resolution.
   If you want to legitimately claim progressive/multi-resolution training,
   that's a great extension (train 32×32 → 64×64 → 128×128) — but only claim it
   once you've built it. Otherwise phrase the bullet around what's here:
   conditional GAN-CLS + frozen-CLIP transfer learning.

Suggested honest resume bullets:
- *Built a conditional GAN (GAN-CLS) that generates 64×64 images from text
  prompts, with a matching-aware discriminator that enforces image–caption
  alignment.*
- *Used a frozen pretrained CLIP text encoder and precomputed embeddings for
  transfer learning, cutting per-step training time by **[your measured %]**.*
- *Trained end-to-end for free on a Colab GPU on Oxford-102 Flowers; shipped
  reproducible training, generation, and benchmarking scripts.*

---

## References

- S. Reed, Z. Akata, X. Yan, L. Logeswaran, B. Schiele, H. Lee.
  *Generative Adversarial Text to Image Synthesis.* ICML 2016.
- A. Radford, L. Metz, S. Chintala. *Unsupervised Representation Learning with
  Deep Convolutional GANs (DCGAN).* ICLR 2016.
- A. Radford et al. *Learning Transferable Visual Models from Natural Language
  Supervision (CLIP).* ICML 2021.
- M.-E. Nilsback, A. Zisserman. *Automated Flower Classification over a Large
  Number of Classes (Oxford-102).* ICVGIP 2008.

## License

MIT — see [LICENSE](LICENSE).
