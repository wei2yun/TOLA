<p align="center">
  <picture>
    <source media="(max-width: 600px)" srcset="docs/title-mobile.png">
    <img src="docs/title.png" width="100%" alt="TOLA at AAAI 2027">
  </picture>
</p>

<p align="center">
  <strong>TOLA: Text-Aware One-Step Latent Adaptation for Diffusion-Based Text Image Super-Resolution</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.29240"><img align="absmiddle" src="docs/arxiv.svg" alt="arXiv:2609.29240"></a> &nbsp;
  <a href="#setup">Setup</a> &nbsp; &middot; &nbsp;
  <a href="#inference">Inference</a> &nbsp; &middot; &nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="docs/preview-occupation.svg" width="49%" alt="occupation before and after TOLA restoration">
  <img src="docs/preview-12358.svg" width="49%" alt="12358 before and after TOLA restoration">
</p>

## How it works

TOLA restores text images in **one&nbsp;diffusion&nbsp;step** without a transcription.

1. **Read.** TransOCR predicts each character and its confidence score.
2. **Restore.** MoM combines text and image features for a single diffusion step at `t=999`.
3. **Refine.** Latent residual correction (LRC) refines the clean latent estimate before VAE decoding.

## Setup

Use Linux with an NVIDIA GPU, Git and Python 3.10 to 3.12. Run all commands from the TOLA root.

<details>
<summary>Existing backbone checkout or custom CUDA build</summary>

If your local checkout is clean and matches the revision below, skip the first three commands and export its absolute path as `BACKBONE_ROOT`.

For a specific CUDA build, activate the virtual environment and use the [PyTorch installation guide](https://pytorch.org/get-started/locally/) to install matching versions of PyTorch and torchvision before the remaining dependencies.

</details>

```bash
git clone https://github.com/YuzheZhang-1999/DiffTSR.git ../backbone
git -C ../backbone checkout --detach f9839633f5dbcd7cd80ed0a7609edd6ff5d3b5f5
export BACKBONE_ROOT="$(cd ../backbone && pwd)"

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirement.txt
python -c "import torch; assert torch.cuda.is_available()"
```

Set `BACKBONE_ROOT` again in each new shell. Training and inference both verify the backbone revision and load the backbone, model configuration, TransOCR and vocabularies from that checkout.

**Base weights.** Place the two checkpoints at `pretrained/DiffTSR.ckpt` and `pretrained/transocr.pth`, or update their paths in `configs/tola_train.yaml`.

## Training

Follow the [CTR data guide](datasets/README.md) to prepare the scene LMDB and sample index. The trainer holds out 2% of the selected images for validation by default.

Run this script once before training. It prepares the data loader and degradation modules locally without changing the original checkout. The loader generates low-resolution images during training using Real-ESRGAN and BSRGAN.

```bash
python scripts/prepare_degradation.py
```

Train on four GPUs with 16 images per GPU. The default configuration trains rank-4 LoRA adapters in the image diffusion model and VAE encoder alongside LRC. The loss includes an OCR term.

```bash
torchrun --standalone --nproc_per_node=4 src/train/train_lora_onestep.py \
  --config configs/tola_train.yaml
```

<details>
<summary>Checkpoints and resuming training</summary>

The trainer saves `last_lora.pt` to `outputs/tola_train/` and periodic checkpoints to `outputs/tola_train/checkpoints/`.

By default, `best_lora.pt` tracks the lowest validation LPIPS among checkpoints with PSNR of at least 20 dB. The same threshold applies when reading previous logs or resuming training.

Pass a training checkpoint with `--resume-from`. To restore the optimizer state too, set `train.resume_optimizer` to `true`.

</details>

<details>
<summary>Training variants and ablations</summary>

Each variant in `configs/ablation_matrix.yaml` overrides the base configuration and writes to a separate output directory. To train both LoRA branches without LRC, run

```bash
mkdir -p outputs/configs
python scripts/ablation_config.py lora_only > outputs/configs/lora_only.yaml
torchrun --standalone --nproc_per_node=4 src/train/train_lora_onestep.py \
  --config outputs/configs/lora_only.yaml
```

</details>

## Inference

Run `src/train/infer_lora_onestep_dir.py` with your training checkpoint (`--checkpoint`) and its matching configuration (`--config`). Use separate directories for `--lr-dir` and `--out-dir`.

The loader resizes single-line PNG, JPEG or BMP text images to 512 × 128 by default and preserves the original filenames.

## Citation

```bibtex
@inproceedings{xu2027tola,
  title     = {{TOLA}: Text-Aware One-Step Latent Adaptation for
               Diffusion-Based Text Image Super-Resolution},
  author    = {Xu, Yike and Shi, Yue and Guo, Yong and Cao, Jiezhang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgments

TOLA builds on [DiffTSR](https://github.com/YuzheZhang-1999/DiffTSR). The adapter design draws on [OSEDiff](https://github.com/cswry/OSEDiff). We thank both teams and the providers of [CTR](https://github.com/FudanVI/benchmarking-chinese-text-recognition).

## License

TOLA's original code is licensed under the [MIT License](LICENSE).
