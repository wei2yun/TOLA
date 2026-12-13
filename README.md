<p align="center">
  <picture>
    <source media="(max-width: 600px)" srcset="docs/title-mobile.png">
    <img src="docs/title.png" width="100%" alt="TOLA: Text-Aware One-Step Latent Adaptation for Diffusion-Based Text Image Super-Resolution (AAAI 2027)">
  </picture>
</p>

<p align="center">
  <a href="#setup">Setup</a> ·
  <a href="datasets/README.md">Data</a> ·
  <a href="#training">Training</a> ·
  <a href="#inference">Inference</a>
</p>

**TOLA restores text images in one diffusion step.** It uses character predictions and their confidence scores to recover text from a low-resolution crop without a transcription.

<p align="center">
  <img src="docs/preview-occupation.svg" width="49%" alt="occupation before and after TOLA restoration">
  <img src="docs/preview-12358.svg" width="49%" alt="12358 before and after TOLA restoration">
</p>

## How it works

1. [TransOCR](src/tola/text_prediction.py) predicts characters and their confidence scores. MoM combines this text information with the image latent.
2. The [one-step pipeline](src/tola/pipeline.py) runs the [LoRA-adapted](src/tola/lora.py) image diffusion model at `t = 999`.
3. Latent residual correction (LRC) refines the predicted clean latent before the VAE decodes it.

TOLA loads the backbone from a separate [DiffTSR checkout](https://github.com/YuzheZhang-1999/DiffTSR).
The training code includes an [OCR loss](src/tola/losses.py). For inference, use a checkpoint from your own training run.

## Setup

Use Linux with an NVIDIA GPU, Git and Python 3.10 to 3.12. Run the commands
from the TOLA repository root. Keep the two repositories side by side.
If you already have a clean checkout at the revision below, set
`DIFFTSR_ROOT` to its absolute path.

[requirement.txt](requirement.txt) lists the dependency ranges. If you need
a specific CUDA build, activate the virtual environment and follow the
[PyTorch installation guide](https://pytorch.org/get-started/locally/) to install
a matching pair of PyTorch and torchvision before installing the remaining
dependencies.

```bash
git clone https://github.com/YuzheZhang-1999/DiffTSR.git ../DiffTSR
git -C ../DiffTSR checkout --detach f9839633f5dbcd7cd80ed0a7609edd6ff5d3b5f5
export DIFFTSR_ROOT="$(cd ../DiffTSR && pwd)"

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirement.txt
python -c "import torch; assert torch.cuda.is_available()"
```

Set `DIFFTSR_ROOT` again in each new shell. Both entry points check the
revision and load the backbone, model configuration, TransOCR and vocabularies
directly from that checkout. Supply the two base checkpoints locally as
`pretrained/DiffTSR.ckpt` and `pretrained/transocr.pth`, or update their paths
in [the training configuration](configs/tola_train.yaml).

## Training

Run the [preparation script](scripts/prepare_degradation.py) once before
training. It builds the data loader and image degradation modules locally,
adapting them for torchvision, SciPy and the shared character vocabulary.
The DiffTSR checkout stays unchanged. Inference skips this step.

```bash
python scripts/prepare_degradation.py
```

Follow the [CTR data guide](datasets/README.md) to set up the scene LMDB
and your own sample index. By default, the trainer holds out 2% of the
selected images for validation. The loader generates low-resolution inputs
online using Real-ESRGAN and BSRGAN.

The [trainer](src/train/train_lora_onestep.py) fits rank-4 LoRA adapters in the IDM and VAE
encoder together with the latent residual correction module. The training
code calls this module `lrrb`. The four-GPU command uses 16 images per GPU.

```bash
torchrun --standalone --nproc_per_node=4 src/train/train_lora_onestep.py \
  --config configs/tola_train.yaml
```

The trainer saves `last_lora.pt` in `outputs/tola_train/` along with periodic
checkpoints in `outputs/tola_train/checkpoints/`. To resume, pass a training
checkpoint with `--resume-from`. Set `train.resume_optimizer` to `true` to
restore the optimizer state as well.

With the default settings, `best_lora.pt` tracks the lowest validation LPIPS
among checkpoints with PSNR of at least 20 dB. The same threshold applies
when the trainer reads prior logs or resumes from a checkpoint.

### Training variants

The [training variants](configs/ablation_matrix.yaml) override the base
configuration. Each variant has its own output directory. For example,
to train the two LoRA branches without LRC, run

```bash
mkdir -p outputs/configs
python scripts/ablation_config.py lora_only > outputs/configs/lora_only.yaml
torchrun --standalone --nproc_per_node=4 src/train/train_lora_onestep.py \
  --config outputs/configs/lora_only.yaml
```

## Inference

Run [directory inference](src/train/infer_lora_onestep_dir.py) with the matching
configuration and checkpoint. Use separate input and output directories.

The loader reads single-line PNG, JPEG or BMP crops, resizes them to 512 × 128
and preserves each filename.

## Acknowledgments

TOLA builds on [DiffTSR](https://github.com/YuzheZhang-1999/DiffTSR).
The adapter design draws on [OSEDiff](https://github.com/cswry/OSEDiff).
We thank their authors and the providers of
[CTR](https://github.com/FudanVI/benchmarking-chinese-text-recognition).

## License

TOLA's original code is licensed under the [MIT License](LICENSE).
Code adapted from DiffTSR remains under the
[Apache License 2.0](third_party/DiffTSR/LICENSE).
