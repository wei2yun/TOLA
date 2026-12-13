"""Train the TOLA adapters and latent residual correction module."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import secrets
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader, random_split
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tola import backbone_root, load_base, one_step_options  # noqa: E402


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "lrc" in cfg:
        return cfg

    # Older training configs used the same LRC options under a different name.
    sections = [name for name, options in cfg.items()
                if isinstance(options, dict) and "enabled" in options]
    if sections:
        if len(sections) != 1 or not {"latent_channels", "num_rrdb"}.issubset(cfg[sections[0]]):
            raise ValueError("Cannot identify the correction module. Name its configuration section 'lrc'.")
        cfg["lrc"] = cfg.pop(sections[0])
    return cfg


def resolve_seed(seed: int | None, resume_path: str | None, device: torch.device) -> int:
    """Share one split and shuffle seed across ranks and resumed runs."""
    if seed is not None:
        return int(seed)

    distributed = dist.is_initialized()
    shared = torch.empty(1, dtype=torch.long, device=device)
    if not distributed or dist.get_rank() == 0:
        if resume_path:
            checkpoint = torch.load(resume_path, map_location="meta", weights_only=True)
            seed = checkpoint.get("cfg", {}).get("seed")
        shared.fill_(secrets.randbits(31) if seed is None else int(seed))
    if distributed:
        dist.broadcast(shared, src=0)
    return int(shared.item())


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def init_distributed() -> tuple[bool, int, int, int, torch.device]:
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.cuda.set_device(0)
        return False, 0, 0, 1, device

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return True, local_rank, rank, world_size, torch.device("cuda", local_rank)


def main_print(is_main: bool, *args, **kwargs) -> None:
    if is_main:
        print(*args, **kwargs)


def sync_gradients(params, world_size: int) -> None:
    if world_size <= 1:
        return
    for param in params:
        if param.grad is None:
            continue
        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
        param.grad.div_(world_size)


def broadcast_parameters(params, world_size: int, src: int = 0) -> None:
    if world_size <= 1:
        return
    for param in params:
        dist.broadcast(param.data, src=src)


def gradients_are_finite(params, device: torch.device, world_size: int) -> bool:
    finite = torch.ones((), device=device, dtype=torch.float32)
    for param in params:
        if param.grad is not None and not torch.isfinite(param.grad).all():
            finite.zero_()
            break
    if world_size > 1:
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    return bool(finite.item())


def set_optimizer_lr(optimizer: torch.optim.Optimizer, base_lr: float, step: int, warmup_steps: int) -> float:
    if warmup_steps > 0:
        lr = base_lr * min(1.0, max(1, step) / float(warmup_steps))
    else:
        lr = base_lr
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def reduce_mean(value: float, device: torch.device, world_size: int) -> float:
    if world_size <= 1:
        return float(value)
    tensor = torch.tensor([float(value)], device=device, dtype=torch.float32)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor.div_(world_size)
    return float(tensor.item())


def ensure_bchw(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError(f"expected 4D image batch, got {tuple(x.shape)}")
    if x.shape[1] == 3:
        return x.float().contiguous()
    if x.shape[-1] == 3:
        return x.permute(0, 3, 1, 2).float().contiguous()
    raise ValueError(f"cannot infer channel axis from {tuple(x.shape)}")


def tensor01_to_pil(x: torch.Tensor) -> Image.Image:
    arr = (x.detach().float().cpu().clamp(0, 1) * 255.0).byte().permute(1, 2, 0).numpy()
    return Image.fromarray(arr)


def psnr01(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((pred.float().clamp(0, 1) - target.float().clamp(0, 1)) ** 2).item()
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def save_vis(batch, sr: torch.Tensor, out_dir: Path, tag: str, max_items: int = 4) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    lr = ensure_bchw(batch["lq_image"])
    hr = ensure_bchw(batch["hq_image"])
    n = min(max_items, sr.shape[0])
    for i in range(n):
        w, h = tensor01_to_pil(lr[i]).size
        canvas = Image.new("RGB", (w * 3, h), "white")
        canvas.paste(tensor01_to_pil(lr[i]), (0, 0))
        canvas.paste(tensor01_to_pil(sr[i]), (w, 0))
        canvas.paste(tensor01_to_pil(hr[i]), (w * 2, 0))
        canvas.save(out_dir / f"{tag}_{i:02d}.png")


def load_tola_model(cfg: dict):
    model = load_base(cfg["paths"])
    lora_cfg = cfg["lora"]
    if bool(lora_cfg.get("idm_enabled", True)):
        model.enable_IDM_lora(
            rank=int(lora_cfg.get("rank", 4)),
            alpha=float(lora_cfg.get("alpha", lora_cfg.get("rank", 4))),
            dropout=float(lora_cfg.get("dropout", 0.0)),
            include_conv=bool(lora_cfg.get("include_conv", True)),
            train_input_conv=bool(lora_cfg.get("train_input_conv", True)),
        )
    else:
        model.disable_IDM_lora()
    if bool(lora_cfg.get("vae_encoder", True)):
        model.enable_VAE_encoder_lora(
            rank=int(lora_cfg.get("vae_rank", lora_cfg.get("rank", 4))),
            alpha=float(lora_cfg.get("vae_alpha", lora_cfg.get("vae_rank", lora_cfg.get("rank", 4)))),
            dropout=float(lora_cfg.get("vae_dropout", lora_cfg.get("dropout", 0.0))),
            include_conv=bool(lora_cfg.get("vae_include_conv", True)),
        )
    lrc_cfg = cfg.get("lrc", {}) or {}
    if bool(lrc_cfg.get("enabled", False)):
        model.enable_lrc(
            latent_channels=int(lrc_cfg.get("latent_channels", 3)),
            hidden_channels=int(lrc_cfg.get("hidden_channels", 32)),
            growth_channels=int(lrc_cfg.get("growth_channels", 16)),
            num_rrdb=int(lrc_cfg.get("num_rrdb", 1)),
            block_type=str(lrc_cfg.get("block_type", "rrdb")),
            num_plain_blocks=int(lrc_cfg.get("num_plain_blocks", 11)),
            residual_scale=float(lrc_cfg.get("residual_scale", 0.2)),
            zero_init=bool(lrc_cfg.get("zero_init", True)),
        )
    return model


def build_dataset(cfg: dict):
    backbone_root()
    from tola.dataset import DiffTSR_Training_Dataset as TrainingDataset

    data = cfg["data"]
    dataset = TrainingDataset(
        FudanVI_lmdb_folder=data["hq_lmdb"],
        hq_image_list_txt=data["index_txt"],
        max_text_length=int(data.get("max_text_length", 24)),
        imgW=int(data.get("image_width", 512)),
        imgH=int(data.get("image_height", 128)),
        resize_flag=bool(data.get("resize_flag", True)),
        degrade_flag=bool(data.get("degrade_flag", True)),
        max_len=int(data.get("max_samples", -1)),
        lq_image_probability=data.get("lq_image_probability", [0.5, 0.5, 0.0]),
    )
    val_ratio = float(data.get("val_ratio", 0.02))
    val_len = max(1, int(round(len(dataset) * val_ratio))) if len(dataset) > 1 else 0
    train_len = len(dataset) - val_len
    generator = torch.default_generator
    if cfg.get("seed") is not None:
        generator = torch.Generator().manual_seed(int(cfg["seed"]))
    train_set, val_set = random_split(dataset, [train_len, val_len], generator=generator)
    max_train = data.get("max_train_samples")
    max_val = data.get("max_val_samples")
    if max_train:
        train_set = torch.utils.data.Subset(train_set, list(range(min(int(max_train), len(train_set)))))
    if max_val:
        val_set = torch.utils.data.Subset(val_set, list(range(min(int(max_val), len(val_set)))))
    return dataset, train_set, val_set


def restore_batch(model, batch, lr, train_cfg, text_source=None):
    source = text_source or train_cfg.get("text_source", "pred")
    if source not in {"pred", "hr"}:
        raise ValueError("text_source must be pred or hr")
    options = one_step_options(train_cfg)
    tokens = None
    if source == "hr" and options["text_condition_mode"] != "zero":
        tokens = batch["text_label"].to(model.device).long()
    return model.restore_one_step(lr, c_t=tokens, **options, return_intermediate=True)


@torch.no_grad()
def validate(
    model,
    loader,
    cfg: dict,
    text_source: str | None = None,
    max_batches: int | None = None,
    lpips_model=None,
):
    model.IDM_Unet.eval()
    model.VAE_model.eval()
    model.TDM_Decoder.eval()
    model.MoM_module.eval()
    model.Text_Prediction.eval()
    l1s, psnrs, lpipss = [], [], []
    seed = cfg["train"].get("eval_seed")
    if seed is not None and torch.cuda.is_available():
        rng_context = torch.random.fork_rng(devices=[torch.cuda.current_device()])
    elif seed is not None:
        rng_context = torch.random.fork_rng(devices=[])
    else:
        rng_context = nullcontext()
    with rng_context:
        if seed is not None:
            torch.manual_seed(int(seed))
            torch.cuda.manual_seed_all(int(seed))
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            lr = ensure_bchw(batch["lq_image"]).to(model.device)
            hr = ensure_bchw(batch["hq_image"]).to(model.device)
            sr = restore_batch(model, batch, lr, cfg["train"], text_source)["image"]
            l1s.append(F.l1_loss(sr, hr).item())
            psnrs.append(psnr01(sr, hr))
            if lpips_model is not None:
                lpipss.append(float(lpips_model(sr * 2.0 - 1.0, hr * 2.0 - 1.0).mean().item()))
    return {
        "val_l1": float(np.mean(l1s)) if l1s else float("nan"),
        "val_psnr": float(np.mean(psnrs)) if psnrs else float("nan"),
        "val_lpips": float(np.mean(lpipss)) if lpipss else float("nan"),
    }


def save_training_checkpoint(model, optimizer, cfg, metrics, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "rank": getattr(model, "IDM_lora_rank", None),
        "alpha": getattr(model, "IDM_lora_alpha", None),
        "encoder_modules": getattr(model, "IDM_lora_encoder_modules", []),
        "decoder_modules": getattr(model, "IDM_lora_decoder_modules", []),
        "other_modules": getattr(model, "IDM_lora_other_modules", []),
        "injected_modules": getattr(model, "IDM_lora_injected_modules", []),
        "extra_trainable": getattr(model, "IDM_lora_extra_trainable", []),
        "state_dict_IDM_Unet": model.IDM_lora_state_dict(),
        "idm_lora_enabled": bool(getattr(model, "IDM_lora_enabled", True)),
        "vae_encoder_modules": getattr(model, "VAE_lora_encoder_modules", []),
        "vae_injected_modules": getattr(model, "VAE_lora_injected_modules", []),
        "rank_vae": getattr(model, "VAE_lora_rank", None),
        "alpha_vae": getattr(model, "VAE_lora_alpha", None),
        "state_dict_VAE": model.VAE_lora_state_dict() if hasattr(model, "VAE_lora_injected_modules") else {},
        "lrc_enabled": hasattr(model, "lrc"),
        "lrc_block_type": getattr(model, "lrc_block_type", "rrdb"),
        "lrc_latent_channels": getattr(model, "lrc_latent_channels", None),
        "lrc_hidden_channels": getattr(model, "lrc_hidden_channels", None),
        "lrc_growth_channels": getattr(model, "lrc_growth_channels", None),
        "lrc_num_rrdb": getattr(model, "lrc_num_rrdb", None),
        "lrc_num_plain_blocks": getattr(model, "lrc_num_plain_blocks", None),
        "lrc_residual_scale": getattr(model, "lrc_residual_scale", None),
        "state_dict_LRC": model.LRC_state_dict() if hasattr(model, "lrc") else {},
        "optimizer": optimizer.state_dict(),
        "cfg": cfg,
        "metrics": metrics,
    }
    torch.save(checkpoint, path)


def mean_alpha(values) -> float:
    valid = [a for a in values if np.isfinite(a)]
    return float(np.mean(valid)) if valid else float("nan")


def metric_is_better(value: float, best: float, mode: str) -> bool:
    if mode == "min":
        return value < best
    if mode == "max":
        return value > best
    raise ValueError("best_mode must be min or max")


def initial_best_value(mode: str) -> float:
    if mode == "min":
        return float("inf")
    if mode == "max":
        return -float("inf")
    raise ValueError("best_mode must be min or max")


def passes_psnr_floor(metrics: dict, floor: float | None) -> bool:
    if floor is None:
        return True
    value = metrics.get("val_psnr")
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= float(floor)


def read_best_from_log(
    log_path: Path, metric_name: str, fallback: float, mode: str, psnr_floor: float | None = None
) -> float:
    best = fallback
    if not log_path.exists():
        return best
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(item, dict) or not passes_psnr_floor(item, psnr_floor):
            continue
        value = item.get(metric_name)
        if isinstance(value, (int, float)) and np.isfinite(value):
            value = float(value)
            if metric_is_better(value, best, mode):
                best = value
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume-from", default=None)
    args = parser.parse_args()

    try:
        backbone_root()
    except (FileNotFoundError, RuntimeError) as exc:
        parser.error(str(exc))
    source = Path(__file__).resolve().parents[1] / "tola"
    if not all((source / name).is_file() for name in ("dataset.py", "_degradation.py")):
        parser.error("Run python scripts/prepare_degradation.py before training.")
    cfg = load_config(Path(args.config))
    for path in (*cfg["paths"].values(), cfg["data"]["hq_lmdb"], cfg["data"]["index_txt"]):
        if not Path(path).exists():
            parser.error(f"Missing training input: {path}")
    if not torch.cuda.is_available():
        parser.error("TOLA training requires CUDA.")

    distributed, local_rank, rank, world_size, device = init_distributed()
    is_main = rank == 0
    resume_path = args.resume_from or cfg["train"].get("resume_from")
    cfg["seed"] = resolve_seed(cfg.get("seed"), resume_path, device)
    set_seed(cfg["seed"] + rank)

    out_root = Path(cfg["output"]["root"])
    if is_main:
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        main_print(
            is_main,
            f"[dist] distributed={distributed} rank={rank} local_rank={local_rank} "
            f"world_size={world_size} device={device}",
            flush=True,
        )
    if distributed:
        dist.barrier()

    model = load_tola_model(cfg)
    model.set_IDM_lora_train()
    main_print(
        is_main,
        f"[trainable] injected={len(model.IDM_lora_injected_modules)} "
        f"backbone_trainable={model.IDM_lora_trainable_params / 1e6:.3f}M "
        f"vae_trainable={getattr(model, 'VAE_lora_trainable_params', 0) / 1e6:.3f}M "
        f"first={model.IDM_lora_injected_modules[:8]}",
        flush=True,
    )
    if hasattr(model, "lrc"):
        main_print(
            is_main,
            f"[lrc] enabled type={model.lrc_block_type} rrdb={model.lrc_num_rrdb} "
            f"plain_blocks={model.lrc_num_plain_blocks} hidden={model.lrc_hidden_channels} "
            f"latent={model.lrc_latent_channels} growth={model.lrc_growth_channels} "
            f"trainable={model.lrc_trainable_params / 1e6:.3f}M",
            flush=True,
        )

    _, train_set, val_set = build_dataset(cfg)
    train_cfg = cfg["train"]
    data_cfg = cfg["data"]
    latent_scale_mode = train_cfg.get("latent_scale_mode", "official_infer")
    use_confidence = bool(train_cfg.get("use_confidence", True))
    confidence_floor = float(train_cfg.get("confidence_floor", 0.0))
    confidence_gamma = float(train_cfg.get("confidence_gamma", 1.0))
    confidence_threshold = float(train_cfg.get("confidence_threshold", 0.0))
    text_condition_mode = str(train_cfg.get("text_condition_mode", "mom"))
    if text_condition_mode not in {"mom", "zero", "direct_token"}:
        raise ValueError("train.text_condition_mode must be mom, zero, or direct_token")
    main_print(
        is_main,
        f"[mode] start_mode={train_cfg.get('start_mode', 'official_qsample')} "
        f"latent_scale_mode={latent_scale_mode} single_step_t={train_cfg.get('single_step_t', 999)} "
        f"residual_scale={train_cfg.get('residual_scale', 0.1)} "
        f"text_source={train_cfg.get('text_source', 'pred')} "
        f"text_condition_mode={text_condition_mode} "
        f"use_confidence={use_confidence} confidence_floor={confidence_floor} "
        f"confidence_gamma={confidence_gamma} confidence_threshold={confidence_threshold}",
        flush=True,
    )
    train_sampler = DistributedSampler(
        train_set,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=cfg["seed"],
        drop_last=False,
    ) if distributed else None
    train_loader = DataLoader(
        train_set,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=int(data_cfg.get("num_workers", 4)),
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=int(train_cfg.get("val_batch_size", train_cfg["batch_size"])),
        shuffle=False,
        num_workers=int(data_cfg.get("val_num_workers", 0)),
        pin_memory=True,
    )
    main_print(
        is_main,
        f"[data] train={len(train_set)} val={len(val_set)} "
        f"rank_batches={len(train_loader)} effective_batch="
        f"{int(train_cfg['batch_size']) * world_size * int(train_cfg.get('grad_accum', 1))}",
        flush=True,
    )

    lpips_loss = None
    if float(train_cfg.get("lambda_lpips", 0.0)) > 0:
        import lpips

        lpips_loss = lpips.LPIPS(net=train_cfg.get("lpips_net", "vgg")).to(model.device).eval()
        lpips_loss.requires_grad_(False)
        main_print(is_main, f"[loss] LPIPS enabled w={train_cfg['lambda_lpips']}", flush=True)

    ocr_loss = None
    if float(train_cfg.get("lambda_ocr", 0.0)) > 0:
        from tola.losses import Trans_OCR_loss

        ocr_loss = Trans_OCR_loss(
            loss_weight=1.0,
            imgH=int(train_cfg.get("transocr_img_h", 32)),
            imgW=int(train_cfg.get("transocr_img_w", 256)),
            alphabet_path=str(backbone_root() / "model/TDM/utils/benchmark.txt"),
            ckpt_path=cfg["paths"]["transocr_ckpt"],
        ).to(model.device).eval()
        ocr_loss.requires_grad_(False)
        main_print(is_main, f"[loss] OCR CE enabled w={float(train_cfg.get('lambda_ocr', 0.0))}", flush=True)

    resume_checkpoint = None
    resume_epoch = 0
    resume_global_step = 0
    if resume_path:
        resume_path = str(resume_path)
        resume_checkpoint = model.load_IDM_lora_checkpoint(resume_path, map_location=model.device)
        resume_metrics = resume_checkpoint.get("metrics", {}) or {}
        resume_epoch = int(resume_metrics.get("epoch", 0) or 0)
        resume_global_step = int(resume_metrics.get("global_step", 0) or 0)
        main_print(
            is_main,
            f"[resume] path={resume_path} epoch={resume_epoch} global_step={resume_global_step}",
            flush=True,
        )

    params = model.lora_parameters()
    if not params:
        raise RuntimeError("No trainable adapters or residual correction module")
    broadcast_parameters(params, world_size)
    if distributed:
        dist.barrier()
    main_print(is_main, "[dist] synchronized trainable parameters from rank 0", flush=True)

    optimizer = torch.optim.AdamW(
        params,
        lr=float(train_cfg["lr"]),
        betas=tuple(train_cfg.get("betas", [0.9, 0.999])),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
        eps=float(train_cfg.get("eps", 1e-8)),
    )
    if resume_checkpoint is not None and "optimizer" in resume_checkpoint and bool(train_cfg.get("resume_optimizer", True)):
        try:
            optimizer.load_state_dict(resume_checkpoint["optimizer"])
            main_print(is_main, "[resume] optimizer state loaded", flush=True)
        except ValueError as exc:
            main_print(is_main, f"[resume] optimizer state skipped: {exc}", flush=True)
    base_lr = float(train_cfg["lr"])
    lr_warmup_steps = int(train_cfg.get("lr_warmup_steps", 0) or 0)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(train_cfg.get("amp", False)) and torch.cuda.is_available())
    grad_accum = int(train_cfg.get("grad_accum", 1))
    checkpointing_steps = int(train_cfg.get("checkpointing_steps", 0) or 0)
    max_train_steps = int(train_cfg.get("max_train_steps", 0) or 0)
    main_print(is_main, f"[limit] max_train_steps={max_train_steps}", flush=True)
    log_path = out_root / "train_log.jsonl"
    global_step = resume_global_step
    best_mode = train_cfg.get("best_mode", "max")
    best = initial_best_value(best_mode)
    if is_main:
        metric_name = train_cfg.get("best_metric", "val_psnr")
        psnr_floor = train_cfg.get("best_psnr_floor")
        best = read_best_from_log(log_path, metric_name, best, best_mode, psnr_floor)
        resume_metrics = (resume_checkpoint or {}).get("metrics") or {}
        if passes_psnr_floor(resume_metrics, psnr_floor):
            resume_value = resume_metrics.get(metric_name)
            if isinstance(resume_value, (int, float)) and np.isfinite(resume_value):
                resume_value = float(resume_value)
                if metric_is_better(resume_value, best, best_mode):
                    best = resume_value
        main_print(is_main, f"[best] metric={metric_name} mode={best_mode} initial={best:.4f}", flush=True)
    stop_training = False

    start_epoch = max(1, resume_epoch + 1)
    for epoch in range(start_epoch, int(train_cfg["epochs"]) + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.set_IDM_lora_train()
        running = {k: [] for k in ["total", "l1", "lpips", "ocr", "alpha"]}
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        for it, batch in enumerate(train_loader):
            lr = ensure_bchw(batch["lq_image"]).to(model.device, non_blocking=True)
            hr = ensure_bchw(batch["hq_image"]).to(model.device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=bool(train_cfg.get("amp", False)) and torch.cuda.is_available()):
                out = restore_batch(model, batch, lr, train_cfg)
                sr = out["image"]
                # The training objective combines L1, LPIPS-VGG and OCR cross-entropy.
                l1 = F.l1_loss(sr, hr)
                loss = float(train_cfg.get("lambda_l1", 1.0)) * l1
                lp = sr.new_tensor(0.0)
                if lpips_loss is not None:
                    lp = lpips_loss(sr * 2.0 - 1.0, hr * 2.0 - 1.0).mean()
                    loss = loss + float(train_cfg.get("lambda_lpips", 0.0)) * lp
            ocr = sr.new_tensor(0.0)
            if ocr_loss is not None and (global_step + 1) % int(train_cfg.get("ocr_every", 1)) == 0:
                ocr = ocr_loss(sr.float(), list(batch["label_ocr"]))
                loss = loss + float(train_cfg.get("lambda_ocr", 0.0)) * ocr

            should_step = ((it + 1) % grad_accum == 0) or ((it + 1) == len(train_loader))
            scaler.scale(loss / grad_accum).backward()
            if should_step:
                current_lr = set_optimizer_lr(optimizer, base_lr, global_step + 1, lr_warmup_steps)
                scaler.unscale_(optimizer)
                sync_gradients(params, world_size)
                gen_finite = gradients_are_finite(params, device, world_size)
                if gen_finite and float(train_cfg.get("grad_clip", 0.0)) > 0:
                    torch.nn.utils.clip_grad_norm_(params, float(train_cfg["grad_clip"]))
                if gen_finite:
                    scaler.step(optimizer)
                else:
                    main_print(
                        is_main,
                        f"[warn] skip generator step at global_step={global_step + 1}: non-finite gradients",
                        flush=True,
                    )
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running["total"].append(loss.detach().item())
            running["l1"].append(l1.detach().item())
            running["lpips"].append(lp.detach().item())
            running["ocr"].append(ocr.detach().item())
            alpha = out.get("alpha")
            if alpha is not None:
                valid_alpha = alpha.detach()[alpha.detach() > 0]
                running["alpha"].append(float(valid_alpha.mean().item()) if valid_alpha.numel() else 0.0)
            else:
                running["alpha"].append(float("nan"))

            if should_step:
                global_step += 1
                if is_main and checkpointing_steps > 0 and global_step % checkpointing_steps == 0:
                    step_metrics = {
                        "checkpoint_type": "step",
                        "epoch": epoch,
                        "global_step": global_step,
                        "train_loss_recent": float(np.mean(running["total"][-50:])) if running["total"] else float("nan"),
                        "train_l1_recent": float(np.mean(running["l1"][-50:])) if running["l1"] else float("nan"),
                        "train_lpips_recent": float(np.mean(running["lpips"][-50:])) if running["lpips"] else float("nan"),
                        "train_ocr_recent": float(np.mean(running["ocr"][-50:])) if running["ocr"] else float("nan"),
                        "train_alpha_recent": mean_alpha(running["alpha"][-50:]),
                        "lr": current_lr,
                    }
                    save_training_checkpoint(
                        model,
                        optimizer,
                        cfg,
                        step_metrics,
                        out_root / "checkpoints" / f"step_{global_step:06d}_lora.pt",
                    )
                    main_print(
                        is_main,
                        f"[checkpoint] step={global_step} "
                        f"path={out_root / 'checkpoints' / f'step_{global_step:06d}_lora.pt'}",
                        flush=True,
                    )
                if max_train_steps > 0 and global_step >= max_train_steps:
                    stop_training = True

            if is_main and (it + 1) % int(train_cfg.get("log_every", 50)) == 0:
                main_print(
                    is_main,
                    f"[train] ep={epoch} step={global_step} "
                    f"loss={np.mean(running['total'][-50:]):.4f} "
                    f"l1={np.mean(running['l1'][-50:]):.4f} "
                    f"lpips={np.mean(running['lpips'][-50:]):.4f} "
                    f"ocr={np.mean(running['ocr'][-50:]):.4f} "
                    f"alpha={mean_alpha(running['alpha'][-50:]):.4f}",
                    flush=True,
                )
            if stop_training:
                break

        local_train = {
            "train_loss": float(np.mean(running["total"])) if running["total"] else float("nan"),
            "train_l1": float(np.mean(running["l1"])) if running["l1"] else float("nan"),
            "train_lpips": float(np.mean(running["lpips"])) if running["lpips"] else float("nan"),
            "train_ocr": float(np.mean(running["ocr"])) if running["ocr"] else float("nan"),
            "train_alpha": mean_alpha(running["alpha"]),
        }
        for key, value in list(local_train.items()):
            local_train[key] = reduce_mean(value, device, world_size)

        if is_main:
            primary_text_source = train_cfg.get("eval_primary_text_source", train_cfg.get("text_source", "pred"))
            eval_text_sources = train_cfg.get("eval_text_sources") or [primary_text_source]
            if isinstance(eval_text_sources, str):
                eval_text_sources = [eval_text_sources]
            metrics = {}
            for idx, eval_text_source in enumerate(eval_text_sources):
                source_metrics = validate(
                    model,
                    val_loader,
                    cfg,
                    text_source=eval_text_source,
                    max_batches=train_cfg.get("eval_max_batches"),
                    lpips_model=lpips_loss if bool(train_cfg.get("eval_lpips", False)) else None,
                )
                for name, value in source_metrics.items():
                    metrics[f"val_{eval_text_source}_{name.removeprefix('val_')}"] = value
                if eval_text_source == primary_text_source or idx == 0:
                    metrics.update(source_metrics)
            metrics.update({
                "epoch": epoch,
                "global_step": global_step,
                **local_train,
                "time_sec": time.time() - t0,
                "start_mode": train_cfg.get("start_mode", "official_qsample"),
                "latent_scale_mode": train_cfg.get("latent_scale_mode", "official_infer"),
                "single_step_t": int(train_cfg.get("single_step_t", 999)),
                "residual_scale": float(train_cfg.get("residual_scale", 0.1)),
                "text_source": train_cfg.get("text_source", "pred"),
                "text_condition_mode": text_condition_mode,
                "eval_text_sources": eval_text_sources,
                "use_confidence": use_confidence,
                "confidence_floor": confidence_floor,
                "confidence_gamma": confidence_gamma,
                "confidence_threshold": confidence_threshold,
                "world_size": world_size,
                "effective_batch": int(train_cfg["batch_size"]) * world_size * grad_accum,
                "idm_lora_trainable_m": model.IDM_lora_trainable_params / 1e6,
                "vae_lora_trainable_m": getattr(model, "VAE_lora_trainable_params", 0) / 1e6,
                "lrc_trainable_m": getattr(model, "lrc_trainable_params", 0) / 1e6,
                "lrc_enabled": hasattr(model, "lrc"),
                "total_lora_trainable_m": sum(p.numel() for p in params) / 1e6,
            })
            print(f"[epoch] {metrics}", flush=True)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(metrics, ensure_ascii=False) + "\n")

            if epoch % int(train_cfg.get("vis_every", 1)) == 0 and len(val_loader) > 0:
                batch = next(iter(val_loader))
                lr = ensure_bchw(batch["lq_image"]).to(model.device)
                with torch.no_grad():
                    sr = restore_batch(model, batch, lr, train_cfg)["image"]
                save_vis(
                    batch,
                    sr,
                    out_root / "vis",
                    f"epoch{epoch:03d}",
                    max_items=int(train_cfg.get("vis_max_items", 4)),
                )

            metric_name = train_cfg.get("best_metric", "val_psnr")
            metric_value = metrics.get(metric_name)
            passes_floor = passes_psnr_floor(metrics, psnr_floor)
            if isinstance(metric_value, (int, float)) and np.isfinite(metric_value):
                if passes_floor and metric_is_better(float(metric_value), best, best_mode):
                    best = float(metric_value)
                    save_training_checkpoint(model, optimizer, cfg, metrics, out_root / "best_lora.pt")
                    main_print(
                        is_main,
                        f"[best] updated {metric_name}={best:.4f} mode={best_mode} "
                        f"ckpt={out_root / 'best_lora.pt'}",
                        flush=True,
                    )
            elif is_main:
                main_print(is_main, f"[warn] best metric {metric_name} not found or non-finite", flush=True)
            if epoch % int(train_cfg.get("save_every", 1)) == 0:
                save_training_checkpoint(model, optimizer, cfg, metrics, out_root / "last_lora.pt")

        if distributed:
            dist.barrier()
        if stop_training:
            break

    if is_main:
        best_path = out_root / "best_lora.pt"
        if best_path.is_file() and math.isfinite(best):
            print(f"[done] best={best:.4f} ckpt={best_path}", flush=True)
        else:
            print("[done] No eligible best checkpoint in the output directory.", flush=True)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
