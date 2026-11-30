# Text-to-Image Generation with GANs (simple CPU version)

A **conditional GAN** that draws small flower images from a text caption. It is
trained on **Oxford-102 Flowers** with the human-written captions of Reed et al.
(2016). It is built to be easy to read (7 short files, 821 lines) and to run on a laptop
CPU.

- **Text encoder:** a *frozen, pretrained* CLIP text encoder turns each caption
  into a 512-d vector. This is transfer learning #1.
- **Two CNN generators, trained stage by stage** (StackGAN-style):
  - **Stage-I:** noise + caption → 16×16 draft;
  - **Stage-II:** draft + caption → 32×32. It is a *residual* refiner, so it
    adds a correction on top of the upsampled draft.
  - Stage-I is trained first, then **frozen** while Stage-II trains.
- **Matching-aware discriminators** (GAN-CLS, Reed et al. 2016): D is shown
  real images with *wrong* captions as fakes. A realistic flower that does not
  match the text is rejected.
- **Stability:**
  - non-saturating loss;
  - one-sided label smoothing (0.9);
  - spectral norm in the Stage-II discriminator;
  - GAN-INT caption interpolation;
  - a mode-collapse alarm.
- **Transfer learning #2 (measured):** the GAN is pretrained on 82 flower
  species, then fine-tuned on 20 species it has never seen. It is compared
  with training from scratch (2 seeds, FID on held-out images).

> **Scale caveat.** Everything below was measured on a **4-core CPU, no GPU**,
> at **16×16 / 32×32** pixels, with minutes of training. The images are
> blurry flowers. The point is a correct, leakage-free and reproducible
> pipeline with honest measurements, not state-of-the-art quality.
> FID values here are only comparable within this repo.

> **Credit.** The original code is by **Erling** (MIT licence, see
> [LICENSE](LICENSE)), first commit `8d687ce`. It was a single-stage 64px
> GAN-CLS with a frozen CLIP text encoder that had never been run end to end.
> This version fixes its bugs and leakage, and replaces it with the simple
> 2-stage pipeline described here. A larger 64px version of this work, which
> takes about 5 h of CPU, is kept on the
> [`full-version`](../../tree/full-version) branch.

---

## Run it

```bash
pip install -r requirements.txt
export HF_HUB_DISABLE_XET=1
python prepare_data.py        # ~4.5 min: download, crop to 32px, CLIP-encode 24,567 captions, splits
python run_all.py             # ~25 min: pretrain, evaluate, transfer experiment, figures
python generate.py "this flower has bright yellow petals and a dark center"
```

- `python run_all.py --smoke` runs the whole pipeline on tiny subsets in
  about 2 minutes, to check that the code works.
- Of the about 25 minutes, roughly 9 are training. The rest is computing FID
  (Inception-v3) and CLIP score on the CPU.
- Measured wall-clock times: `prepare_data.py` 269 s, `run_all.py` 1,537 s.

| file | lines | what it does |
|---|---:|---|
| `prepare_data.py` | 136 | data download, centre-crop, CLIP caption embeddings, leakage-free splits |
| `models.py` | 151 | Stage-I G, Stage-II residual G, matching-aware D |
| `train.py` | 164 | GAN-CLS training loop, staged (progressive) training |
| `evaluate.py` | 114 | FID, diversity / mode-collapse alarm, CLIP score |
| `run_all.py` | 139 | the experiment: steps A, B, C below |
| `generate.py` | 41 | caption → image grid |
| `figures.py` | 76 | README figures |

---

## Architecture

```
caption ─► CLIP ViT-B/32 text encoder (frozen) ─► 512-d ─► Linear ─► 128-d  t

Stage-I  G: [z(100) ⊕ t] ─► ConvT 1→4→8→16 ─────────────────────────────► 16×16 draft
Stage-II G: draft ─► conv 16→8 ⊕ tiled t ─► ResBlock ─► upsample+conv 8→16→32 ─► correction
            output = bilinear-upsampled draft + correction ─────────────────► 32×32 image

D16 / D32: image ─► stride-2 convs ─► 4×4 ⊕ tiled t ─► logit
           (real, right caption) → real   (real, WRONG caption) → fake   (fake, right) → fake
```

| network | parameters |
|---|---:|
| Stage-I G | 1.53 M |
| Stage-II G | 0.88 M |
| D16 (BatchNorm) | 0.24 M |
| D32 (spectral norm) | 0.83 M |

---

## Data

- **Oxford-102 Flowers** (Nilsback & Zisserman, 2008): 8,189 photos of 102
  species. It is a research dataset from Oxford VGG with no explicit licence,
  so it is for research and education.
- **Captions** (Reed et al., 2016): 10 per image; 3 per image are used here.
  They are downloaded from the Hugging Face mirror
  `TienAnh/Oxford102_Flower_Images_Captions_EN_VI` (English captions only).
- **Splits** (seed 0, asserted disjoint):

| split | images | use |
|---|---:|---|
| source_train (82 species, 80 %) | 5,452 | pretraining |
| source_test (82 species, 20 %) | 1,358 | held-out evaluation |
| target_train (20 unseen species, 80 %) | 1,104 | transfer experiment |
| target_test (20 unseen species, 20 %) | 275 | held-out FID during transfer |

Held-out images **and their captions** are never used for training.

---

## Results (measured, `results/results.json`, `logs/run_all.log`)

### A. Pretraining on the 82 source species

- Stage-I: 20 epochs, **140.6 s** of training.
- Stage-II, with Stage-I frozen: 6 epochs, **134.6 s**.

### B. Held-out source evaluation (1,358 images, each generated from its own held-out caption)

| output (scored at 32×32) | FID ↓ | diversity (real = 0.70) | CLIP score, own caption | CLIP score, shuffled captions |
|---|---:|---:|---:|---:|
| Stage-I (16px, upsampled) | **187.1** | 0.58 | **23.06** | 21.45 |
| Stage-I + Stage-II (32px) | 257.3 | 0.62 | 20.60 | 19.56 |
| *real held-out images* | | | *27.46* | *24.80* |

What this says:

- **The text conditioning works, but weakly.**
  - Generated images match their own caption better than a shuffled caption:
    23.06 vs 21.45, a gap of +1.6. For real images the gap is +2.7.
  - Visually, colour words ("yellow", "pink", "blue", "white") are followed.
    Shape words mostly are not.
  - The CLIP score is biased in our favour, because the generator is
    conditioned on CLIP text vectors.
- **No mode collapse:** the diversity alarm (below 30 % of real) never fired.
- **Stage-II did not improve FID at this budget** (257 vs 187).
  - It keeps Stage-I's colours and adds detail, but also noise; it had 6 CPU
    epochs.
  - A first, non-residual version of Stage-II collapsed to one colour.
    Turning it into a residual refiner fixed the colours, but not the FID.
  - So the two-stage pipeline is implemented and trained, but **this repo has
    no evidence that the second stage improves quality**.

![Stage samples](assets/stage_samples.png)

### C. Transfer learning to 20 unseen species (Stage-I, 60 epochs, 2 seeds)

- **scratch:** random initial weights.
- **finetune:** starts from the pretrained Stage-I G and D, and every layer
  is trained.
- Both use the same epochs and the same learning rate. FID is computed on the
  275 held-out target images every 15 epochs.
- Times are **training seconds only**; evaluation time is excluded.

| | seed 0 | seed 1 |
|---|---:|---:|
| scratch: FID at start | 512 | 513 |
| scratch: best FID (reached after) | 218.8 (79.9 s) | 218.1 (56.2 s) |
| finetune: FID **before any target training** | **207.1** | **207.1** |
| finetune: best FID in 60 epochs | 205.8 | 207.1 |
| finetune: seconds to reach scratch's best FID | **0 s** | **0 s** |
| saving vs scratch, **excluding** pretraining | 100 % | 100 % |
| saving vs scratch, **including** the 140.6 s Stage-I pretraining | −76 % (slower) | −150 % (slower) |
| new tasks needed before the amortised saving is ≥ 60 % | 5 | 7 |

![FID curves](assets/transfer_fid.png)

What this says, read honestly:

- **The pretrained model is already better than 60 epochs of scratch training,
  before it sees a single target image.**
  - Its FID is 207 vs scratch's best of 218.
  - This is *zero-shot transfer*. The generator is conditioned on CLIP text
    vectors, and captions of unseen species ("pink petals with a yellow
    centre") are close to captions of species it has seen.
  - Scratch never reached the fine-tuned starting point within its budget.
- **The "100 %" is bounded by the evaluation grid.** The first check is at
  0 s, so the numbers say "at least as good from the start", not a precise
  ratio.
- **Fine-tuning itself adds little.** FID first worsens (225 at 15 epochs,
  seed 0), then recovers to about 206–219. With only 1,104 images, it
  slightly over-fits.
- **Counting the pretraining cost, one new task is not cheaper.**
  - 140.6 s of pretraining against 56–80 s of scratch training.
  - Pretraining is a one-off cost shared by every new task. Amortised over
    **5–7 or more** new tasks, the saving passes 60 %, because
    `1 − (140.6 / N + 0) / t_scratch ≥ 0.6`.

![Transfer samples](assets/transfer_samples.png)

---

## What changed vs the original code

| # | Problem in the original | Fix in this version |
|---|---|---|
| 1 | **No train/test split** at all, so there was no honest evaluation, and sample captions came from training data | 82/20 class split + 80/20 per-class image split, asserted disjoint. All metrics use held-out images and their own captions |
| 2 | The "wrong" caption for the matching-aware D only had to come from a different *image*, often the **same species**, so D was told correct pairs were fake | The wrong caption is drawn from a **different class** (`train.py: wrong_captions`) |
| 3 | Reed caption loading found 0 files (non-recursive glob) and paired captions with images through two independent sort orders | Captions come from the HF mirror, where each row names its image file, so they are matched by name |
| 4 | Non-square photos squashed to a square | Centre-crop, then resize |
| 5 | No metrics | FID (exact SVD trace), diversity / mode-collapse alarm, CLIP score with real and shuffled-caption references |
| 6 | Seeding incomplete; generation unseeded | Every random draw in training uses a seeded generator; evaluation uses fixed noise and captions; `generate.py --seed` |
| 7 | One generator, nothing behind "combining CNN generators" | Stage-I (16px) + residual Stage-II (16→32), staged training with Stage-I frozen |
| 8 | The "transfer-learning speed-up" benchmark actually timed cached vs live CLIP encoding (caching, not training) | A real experiment: scratch vs fine-tune, training seconds to reach a held-out FID, with and without the pretraining cost |
| 9 | Breaks with newer `transformers` (output type change); slow padded CLIP encoding | Handles both output types; length-sorted batches |
| 10 | BatchNorm generators sampled in train mode during evaluation | `G.eval()` before every evaluation |
| 11 | About 1,700 lines and about 5 h of CPU (the earlier full version of this repo) | 7 short files (821 lines) and one command (about 30 min including data). The full version stays on the `full-version` branch |

---

## References

- Reed et al. *Generative Adversarial Text to Image Synthesis.* ICML 2016.
- Zhang et al. *StackGAN.* ICCV 2017.
- Radford, Metz, Chintala. *DCGAN.* ICLR 2016.
- Miyato et al. *Spectral Normalization for GANs.* ICLR 2018.
- Radford et al. *CLIP.* ICML 2021.
- Heusel et al. *FID / TTUR.* NeurIPS 2017.
- Nilsback & Zisserman. *Oxford-102 Flowers.* ICVGIP 2008.

## License

MIT, see [LICENSE](LICENSE). Original code © 2026 Erling.
