# Text-to-Image Generation with GANs

A conditional GAN that generates flower images from text prompts, trained on
Oxford-102 Flowers with the 10 human-written captions per image from Reed et
al. (2016).

- **GAN-CLS** (Reed et al., ICML 2016): the discriminator is *matching-aware*,
  so it learns to reject images that look real but do not match their caption.
- **Two CNN generators, trained progressively** (StackGAN-style, Zhang et al.,
  ICCV 2017):
  - Stage-I: text + noise → 32×32.
  - Stage-II: Stage-I image + text → 64×64.
  - Stage-I is trained first, then frozen while Stage-II learns to refine it.
- **Transfer learning, in two places:**
  - captions are embedded by a frozen, pretrained CLIP text encoder;
  - a generator pretrained on 82 flower classes is fine-tuned on 20 classes it
    has never seen. This is measured against training from scratch.

> **Credit.** The original code is by **Erling** (MIT licence, see
> [LICENSE](LICENSE)). It was a clean single-stage GAN-CLS with a frozen CLIP
> text encoder, and it came here in the first commit
> ([`8d687ce`](../../commit/8d687ce)).
> The commits after it fix bugs and data leakage, add the Stage-II generator,
> the transfer-learning experiment and the evaluation, and record the measured
> results below. See [What changed](#what-changed).

> **Scale caveat (please read).** Every number below was measured on a
> **4-core CPU, no GPU**:
> - 32×32 for Stage-I and 64×64 for Stage-II;
> - minutes to hours of training, not days.
>
> The images are blurry, low-resolution flowers, not a production system. The
> point of the runs is a **fair, leakage-free comparison** between methods at a
> small scale, not state-of-the-art quality.
>
> FID values computed on ~1–2k held-out images at this resolution are only
> comparable *within this repo*. They are not comparable with numbers in papers.

---

## Results (measured)

### 1. Stage-I on the 82 source classes (32×32)

Training data was 5,452 images (`source_train`), for 60 epochs and **1,071 s**
of training on CPU. FID and KID are computed against **1,358 held-out images**
(`source_test`), and the captions used for evaluation are those held-out
images' own captions.

| epoch | train time (s) | FID ↓ | KID ↓ | diversity (real = 0.69) |
|---:|---:|---:|---:|---:|
| 0 | 0 | 514.2 | 0.619 | 0.005 |
| 10 | 180 | 289.8 | 0.288 | 0.49 |
| 20 | 359 | 169.8 | 0.146 | 0.59 |
| 30 | 526 | 163.2 | 0.140 | 0.65 |
| 45 | 804 | 128.4 | 0.103 | 0.62 |
| 60 | 1,071 | **118.8** | **0.090** | 0.62 |

*Diversity* is the mean pairwise RMS pixel distance between 8 samples drawn
for the same caption (and between random real images for the reference). It acts as a mode-collapse alarm (the
alarm never fired).

![Stage-I samples, epoch 60](assets/stage1_epoch060.png)

*Stage-I samples (32×32) after 60 epochs. They come from fixed noise and
**held-out** captions.*

### 2. Transfer learning: 20 unseen classes, 3 seeds

Setup:
- **Target task:** 20 flower classes that the source model never saw, with
  1,104 training images and 275 held-out images.
- **Conditions,** each run for 120 epochs on the target classes, 3 seeds:
  - `scratch`: random initialisation;
  - `finetune`: starts from the Stage-I source model and fine-tunes every
    layer;
  - `freezed`: the same, but the first two discriminator blocks are frozen
    (FreezeD, Mo et al. 2020).
- **Evaluation:** FID every 10 epochs on the held-out target images. The
  timings count training time only (evaluation time is excluded).

| | scratch | finetune | FreezeD |
|---|---:|---:|---:|
| FID before any target training | 519 ± 6 | **149.2** (zero-shot) | 149.2 |
| best FID in 120 epochs | 199.9 ± 7.0 | **152.4 ± 0.9** | 175.3 ± 1.0 |
| FID at epoch 120 | 205.3 ± 5.2 | **156.3 ± 1.8** | 185.3 ± 2.7 |
| target training time, 120 epochs (s) | 393 ± 23 | 392 ± 22 | 311 ± 3 |
| **time to reach scratch's best FID (s)** | 383 ± 32 | **31.0 ± 1.8** | 25.8 ± 0.8 |
| saving vs scratch, **excluding** pretraining | — | **91.8 % ± 0.3** | 93.2 % ± 0.5 |
| saving vs scratch, **including** the 1,071 s pretraining | — | **−190 % ± 23** (slower) | −188 % ± 23 |

Figures are mean ± std over seeds 0, 1 and 2. The zero-shot FID is identical
across seeds: it comes from the same source model and the evaluation uses a
fixed seed.

![FID curves](assets/transfer_fid_curves.png)

![Transfer samples](assets/transfer_samples.png)

What these numbers say, read honestly:

- **Pretraining helps a lot, per new task.** The pretrained model already beats
  scratch's best FID *before any target training*.
  - The 92 % figure is bounded by the evaluation interval: the first check is
    at 10 epochs, about 31 s.
  - Most of the benefit is **zero-shot transfer**. The generator is conditioned
    on CLIP text embeddings, so captions of unseen flowers map to similar
    regions of the embedding space as captions of flowers it has seen.
- **Fine-tuning itself barely improves on zero-shot.** FID gets slightly worse
  first (≈ 175 at epoch 10), then recovers to about 152. It never beats the
  zero-shot 149.2. Diversity also drops from 0.65 to 0.53, a mild over-fit to
  1,104 images.
- **FreezeD did worse than plain fine-tuning here.** At 32×32 the
  discriminator is only 3 blocks deep, so freezing 2 of them leaves very little
  room to adapt.
- **Counting the pretraining cost, there is no saving for a single task.**
  Pretraining takes 1,071 s and transfer adds 31 s, against 383 s for scratch.
  - The pretraining is a one-off cost that is shared by every new task.
  - It pays for itself after about **3** new tasks, since each task saves
    about 352 s.
  - With **9 or more** new tasks, the amortised saving passes 60 %:
    `1 − (1071/N + 31)/383 ≥ 0.6` when `N ≥ 9`.
- **Scratch never catches up in 3× the budget.** One long scratch run (seed 0,
  360 epochs, 1,206 s of training, 3× the budget)
  reached a best FID of **174.4** (epoch 340) and finished at 175.9. That is
  still worse than the pretrained model *before* any fine-tuning (149.2), and
  only level with 10 epochs of fine-tuning (≈ 175 after 31 s). Scratch's improvement was
  flattening out (FID 180 at epoch 220, 174–176 over epochs 340–360).

### 3. 64×64: Stage-II refiner vs upsampled Stage-I vs single-stage DCGAN

**Setup.** All three models are scored against the **same 1,358 held-out
source images at 64×64**:
- one sample per held-out image, generated from that image's own (held-out)
  caption, with fixed noise;
- Stage-I's 32×32 output is bilinearly upsampled to 64.

The comparison therefore asks two questions:
- does the Stage-II refiner add anything beyond upscaling?
- how does the staged model compare with the original single-stage 64px
  DCGAN?

| model | training (CPU) | FID ↓ | KID ↓ | CLIP score ↑ | diversity (real = 0.72) |
|---|---|---:|---:|---:|---:|
| Stage-I, upsampled 32→64 | 60 ep, 1,071 s | **158.8** | **0.131** | **26.2** | **0.59** |
| Stage-I + Stage-II refiner | + 15 ep, 1,851 s | 222.3 | 0.203 | 25.3 | 0.52 |
| single-stage DCGAN-64 (original model) | 15 ep, 1,149 s | 313.0 | 0.331 | 22.6 | 0.40 |
| *reference: real held-out images, own captions* | | | | *28.1* | |
| *reference: real images, shuffled captions (chance)* | | | | *25.0* | |

Results come from `results/final_eval.json`. The CLIP score is
100 × cosine(CLIP image, CLIP caption).

**The CLIP score is biased in our favour.** The generator is conditioned on the
same CLIP family's text embeddings, so read it as a sanity check on text
alignment, not as an independent judge.

What these numbers say, read honestly:

- **Staged (coarse-to-fine) training beat the single-stage 64px model at about
  equal compute.**
  - Stage-I had 1,071 s of training; DCGAN-64 had 1,149 s.
  - FID was 159 vs 313.
  - The single-stage model triggered the **mode-collapse alarm at epoch 5**:
    diversity 0.055, under 30 % of real. It only partly recovered (0.40 at
    epoch 15).
  - The staged models never triggered the alarm.
  - Caveat: one seed, and only short training.
- **The Stage-II refiner did *not* help at this budget.**
  - After 15 CPU epochs it scored *worse* than simply upsampling Stage-I:
    FID 222 vs 159.
  - Its FID also swung between checks: 197 at epoch 5, 301 at epoch 10, 222 at
    epoch 15.
  - Its samples keep Stage-I's colours and layout but add a green
    grass-texture background and border artefacts. That is typical of a
    refiner GAN that is still early in training.
  - StackGAN trains Stage-II for hundreds of GPU epochs; this got 15 on a CPU.
  - So the two-generator pipeline exists and runs end to end, but this repo
    has **no evidence that the second stage improves quality**.
- **Text alignment is real but weak.**
  - Stage-I's CLIP score (26.2) is above the chance level for real images with
    shuffled captions (25.0).
  - It is below real images with their own captions (28.1).
  - Visually, the colour words ("yellow", "lavender", "white", "pink") are
    followed reliably; shape words ("trumpet shaped", "narrow petals") are
    mostly not.

| Stage-I (upsampled) | Stage-II | single-stage DCGAN-64 |
|---|---|---|
| ![](assets/prompts_stage1.png) | ![](assets/prompts_stage2.png) | ![](assets/prompts_dcgan64.png) |

*Each row: a held-out real image, then 6 samples generated from that image's
own held-out caption. The caption is printed above each row.*

---

## What changed

The original code had never been run end to end: its notebook had no outputs
and the README said "fill this in after your own training run".

Before these fixes:
- an August 2026 Colab attempt ran the smoke test on a T4;
- that attempt stopped at 3,000 images during precompute;
- no model was trained.

Each row of the table below is a separate commit on top of the original.

| # | Where | Problem in the original | Fix | Commit |
|---|---|---|---|---|
| 1 | `precompute.py` | **No train/test split at all**, so there was no honest evaluation, and sample captions came from training data | 82 source / 20 target classes, plus an 80/20 per-class train/held-out split. Disjointness is asserted. FID uses only held-out images | `177b7a6` |
| 2 | `precompute.py` | Reed caption mode globbed only the top folder, which found 0 files, because Reed's files sit in `class_*/` subfolders. It also paired captions with images by two independent sort orders | Recursive glob, matching `image_XXXXX.txt` ↔ `image_XXXXX.jpg` by id. The Hugging Face mirror with the Reed captions is now the default source | `177b7a6` |
| 3 | `precompute.py` | Non-square photos were squashed to 64×64 | Centre-crop, then resize. Images are stored as uint8 (100 MB instead of 400 MB) | `177b7a6` |
| 4 | `dataset.py` | The **"wrong" caption only had to come from a different image**, which is often the same class. With template captions it was often the *identical* sentence, so the matching-aware D was told a correct pair was fake | The wrong caption is drawn from a **different class**. Sampling uses a seeded RNG | `ecd1dcd` |
| 5 | `models.py` | One generator at one resolution; nothing behind "combining CNN-based generators" | Stage-I (32px) + Stage-II refiner (32→64px). The original 64px DCGAN is kept as a baseline. Spectral-norm option for D, and FreezeD | `23f07db` |
| 6 | `evaluate.py` (new) | No metric at all | FID and KID (Inception, held-out), CLIP score, diversity / mode-collapse alarm. The FID trace term is computed exactly with an SVD and checked against `scipy.linalg.sqrtm` | `116d496` |
| 7 | `train.py` | Fixed sample captions were taken from a shuffled *training* batch. Seeding was incomplete. No stability aids and no logging | Fixed held-out captions; seeded DataLoader; label smoothing, spectral norm, TTUR and GAN-INT flags; `metrics.csv` with training-only time; stage-wise training; `init_from` / `freeze_d` | `8f262fd` |
| 8 | `text_encoder.py` | Breaks with newer `transformers` (output type changed). Slow padded encoding | Handles `ModelOutput`; length-sorted batches (identical embeddings, max diff 1.5e-7) take ~10 min instead of more than 1 h on CPU | `00faf48` |
| 9 | `generate.py`, `app_gradio.py` | Unseeded; only one checkpoint type | Works for stage1 / stage2 / dcgan64 checkpoints, seeded by default | `b12ac5d` |
| 10 | `benchmark_transfer.py` | Presented as "the transfer-learning speed-up", but it times *cached vs live CLIP encoding* (caching), not training time to a quality level. The live path also skipped the L2 normalisation used in training | Relabelled as a caching benchmark and normalised. The training-time claim is measured by `transfer_experiment.py` instead | `e5920ee` |
| 11 | `scripts/` | Nothing measured transfer learning | `transfer_experiment.py` (scratch / finetune / FreezeD, several seeds, time-to-quality with and without pretraining) and `final_eval.py` (like-for-like 64px comparison) | `e5920ee`, `64a19ea` |
| 12 | `utils.py` | `torch.load` default changed in torch ≥ 2.6 | Explicit `weights_only` | `8f262fd` |

---

## Architecture

```
caption ─► CLIP ViT-B/32 text encoder (frozen) ─► 512-d ─► Linear ─► 128-d ┐
noise z (100-d) ────────────────────────────────────────────────────────────┤
                                                                            ▼
             Stage-I G : ConvTranspose 1→4→8→16→32 ─────────────► 32×32 image
                                                                            │
             Stage-II G: conv encoder 32→16 ⊕ tiled text ─► 2 ResBlocks ─► │
                         upsample+conv 16→32→64 ────────────────► 64×64 image

Discriminator (one per resolution): conv blocks → 4×4 ⊕ tiled text → logit
  real image + right caption → real   real image + wrong caption → fake
  fake image + right caption → fake   (GAN-CLS, Reed et al. 2016)
```

Parameter counts:

| Model | Parameters |
|---|---:|
| Stage-I G | 1.66 M |
| Stage-I D | 0.83 M |
| original 64px G (kept as the `dcgan64` baseline) | 4.69 M |
| original 64px D | 3.16 M |

Stability tricks used:
- one-sided label smoothing (0.9);
- GAN-INT (interpolated captions for G);
- spectral norm in the Stage-II discriminator;
- the mode-collapse alarm on the diversity metric;
- separate learning rates for G and D (available but kept equal).

---

## Reproduce

```bash
pip install -r requirements.txt
export HF_HUB_DISABLE_XET=1
python scripts/smoke_test.py          # random data, all architectures, ~1 min on CPU
bash scripts/run_all_cpu.sh           # every number in this README, ~5 h on 4 CPU cores
```

Or step by step:

```bash
python -m src.precompute --data_dir data/flowers            # images, Reed captions, CLIP embeddings, splits
python -m src.train --config configs/flowers_stage1.yaml    # Stage-I on source classes
python scripts/transfer_experiment.py --seeds 0 1 2         # scratch vs finetune vs FreezeD
python -m src.train --config configs/flowers_stage2.yaml    # Stage-II on frozen Stage-I
python -m src.generate --checkpoint outputs/stage2_source/checkpoints/last.pt \
    --prompt "this flower has large pink petals and a yellow center" --out samples/pink.png
```

On a GPU, use `notebooks/colab_train_v2.ipynb`. `notebooks/colab_train.ipynb`
is the original notebook, kept with the outputs of the first Colab attempt.

The raw logs of every run in this README are in [`logs/`](logs). The
per-epoch metrics are in `outputs/*/metrics.csv` and `outputs/*/*/metrics.csv`.
`outputs/transfer/summary.json` holds the transfer table. Checkpoints are not
committed.

### Repository layout

```
src/        models.py (Stage-I/II G, D, FreezeD) · train.py · dataset.py · precompute.py
            evaluate.py (FID/KID/CLIP/diversity) · text_encoder.py · generate.py · utils.py
configs/    flowers_stage1.yaml · flowers_stage2.yaml · flowers_dcgan64.yaml
scripts/    transfer_experiment.py · final_eval.py · smoke_test.py · run_all_cpu.sh
            benchmark_transfer.py (embedding-caching benchmark) · app_gradio.py
logs/  outputs/*/metrics.csv  results/  assets/
```

---

## Data and licences

- **Oxford-102 Flowers** (Nilsback & Zisserman, 2008): 8,189 images in 102
  classes. It is a research dataset from the Visual Geometry Group at Oxford
  (VGG) with no explicit licence, so use it for research and education.
- **Captions** (Reed et al., 2016): 10 per image, released for research. The
  images and captions are downloaded from the Hugging Face mirror
  `TienAnh/Oxford102_Flower_Images_Captions_EN_VI`. Only the English captions
  are used.
- The 82/20 class split is drawn at random with seed 0. It is *Reed-style*,
  not Reed's exact class list.

## References

- Reed et al. *Generative Adversarial Text to Image Synthesis.* ICML 2016.
- Zhang et al. *StackGAN: Text to Photo-realistic Image Synthesis with Stacked GANs.* ICCV 2017.
- Radford, Metz, Chintala. *DCGAN.* ICLR 2016.
- Miyato et al. *Spectral Normalization for GANs.* ICLR 2018.
- Mo, Cho, Shin. *Freeze the Discriminator (FreezeD).* CVPR-W 2020.
- Radford et al. *CLIP.* ICML 2021.
- Heusel et al. *FID / TTUR.* NeurIPS 2017. Bińkowski et al. *KID.* ICLR 2018.
- Nilsback & Zisserman. *Oxford-102 Flowers.* ICVGIP 2008.

## License

MIT, see [LICENSE](LICENSE). Original code © 2026 Erling.
