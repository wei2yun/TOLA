"""Restore a directory of single-line text images with a locally trained TOLA model."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tola import difftsr_root, load_base, one_step_options  # noqa: E402


class TextImages(Dataset):
    def __init__(self, folder: Path, size: tuple[int, int]):
        self.paths = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
        )
        if not self.paths:
            raise ValueError(f"No supported images in {folder}")
        self.size = size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with Image.open(path) as source:
            image = source.convert("RGB").resize(self.size, Image.Resampling.BICUBIC)
        pixels = np.asarray(image).astype(np.float32) / 255.0
        return path.name, torch.from_numpy(pixels).permute(2, 0, 1).contiguous()


def load_model(config: dict, checkpoint_path: Path):
    model = load_base(config["paths"])
    checkpoint = model.load_IDM_lora_checkpoint(str(checkpoint_path), map_location="cpu")
    options = dict(config["train"])
    options.update(checkpoint.get("cfg", {}).get("train", {}))
    for module in (model.IDM_Unet, model.TDM_Decoder, model.MoM_module,
                   model.VAE_model, model.Text_Prediction, getattr(model, "Latent_Residual_Refiner", None)):
        if module is not None:
            module.eval().requires_grad_(False)
    return model, options


@torch.no_grad()
def restore(model, options, loader, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    for names, images in loader:
        # The one-step path predicts the tokens directly from the input.
        restored = model.DiffTSR_one_step_tensor(
            images.to(model.device, non_blocking=True).float(),
            **one_step_options(options),
        )
        for name, image in zip(names, restored):
            pixels = (image.float().cpu().clamp(0, 1) * 255.0).byte().permute(1, 2, 0).numpy()
            Image.fromarray(pixels).save(output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local TOLA training checkpoint")
    parser.add_argument("--lr-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("Use a positive batch size and a nonnegative number of workers.")
    if args.lr_dir.resolve() == args.out_dir.resolve():
        parser.error("Choose an output folder different from the input folder.")
    if not args.lr_dir.is_dir():
        parser.error(f"Missing input directory: {args.lr_dir}")
    if not args.checkpoint.is_file():
        parser.error(f"Missing local checkpoint: {args.checkpoint}. Train TOLA first or specify another file.")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    try:
        difftsr_root()
    except (FileNotFoundError, RuntimeError) as exc:
        parser.error(str(exc))
    for key in ("difftsr_ckpt", "transocr_ckpt"):
        if not Path(config["paths"][key]).is_file():
            parser.error(f"Missing {key}: {config['paths'][key]}")
    if not torch.cuda.is_available():
        parser.error("TOLA inference requires CUDA.")
    data = config["data"]
    dataset = TextImages(args.lr_dir, (int(data["image_width"]), int(data["image_height"])))
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)
    model, options = load_model(config, args.checkpoint)
    restore(model, options, loader, args.out_dir)
    print(f"Restored {len(dataset)} images in {args.out_dir}")


if __name__ == "__main__":
    main()
