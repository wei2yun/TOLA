"""TOLA one-step restoration on the external DiffTSR backbone."""

# Adapted from YuzheZhang-1999/DiffTSR. See third_party/DiffTSR/LICENSE.
import torch
import torch.nn as nn

from model.DiffTSR import DiffTSR_pipline as DiffTSRBase
from model.IDM.modules.diffusionmodules.util import extract_into_tensor

from .lora import (
    collect_osediff_vae_encoder_lora_targets,
    collect_osediff_unet_lora_targets,
    inject_lora_by_name,
    load_lora_state_dict,
    lora_state_dict,
    mark_only_lora_and_extra_trainable,
)


class ResidualDenseBlock(nn.Module):
    def __init__(self, channels=32, growth_channels=16, residual_scale=0.2):
        super().__init__()
        self.residual_scale = residual_scale
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.conv1 = nn.Conv2d(channels, growth_channels, 3, 1, 1)
        self.conv2 = nn.Conv2d(channels + growth_channels, growth_channels, 3, 1, 1)
        self.conv3 = nn.Conv2d(channels + growth_channels * 2, growth_channels, 3, 1, 1)
        self.conv4 = nn.Conv2d(channels + growth_channels * 3, growth_channels, 3, 1, 1)
        self.conv5 = nn.Conv2d(channels + growth_channels * 4, channels, 3, 1, 1)

    def forward(self, x):
        x1 = self.act(self.conv1(x))
        x2 = self.act(self.conv2(torch.cat([x, x1], dim=1)))
        x3 = self.act(self.conv3(torch.cat([x, x1, x2], dim=1)))
        x4 = self.act(self.conv4(torch.cat([x, x1, x2, x3], dim=1)))
        x5 = self.conv5(torch.cat([x, x1, x2, x3, x4], dim=1))
        return x + x5 * self.residual_scale


class RRDB(nn.Module):
    def __init__(self, channels=32, growth_channels=16, residual_scale=0.2):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(channels, growth_channels, residual_scale)
        self.rdb2 = ResidualDenseBlock(channels, growth_channels, residual_scale)
        self.rdb3 = ResidualDenseBlock(channels, growth_channels, residual_scale)
        self.residual_scale = residual_scale

    def forward(self, x):
        out = self.rdb3(self.rdb2(self.rdb1(x)))
        return x + out * self.residual_scale


class LatentResidualCorrection(nn.Module):
    """Latent residual correction block.

    Given the low-resolution latent and the coarse residual, predict
    the correction added to that residual before decoding.
    """

    def __init__(
            self,
            latent_channels=3,
            hidden_channels=32,
            growth_channels=16,
            num_rrdb=1,
            residual_scale=0.2,
            zero_init=True):
        super().__init__()
        self.conv_in = nn.Conv2d(latent_channels * 2, hidden_channels, 1, 1, 0)
        self.blocks = nn.Sequential(*[
            RRDB(hidden_channels, growth_channels, residual_scale)
            for _ in range(int(num_rrdb))
        ])
        self.conv_out = nn.Conv2d(hidden_channels, latent_channels, 1, 1, 0)
        if zero_init:
            nn.init.zeros_(self.conv_out.weight)
            nn.init.zeros_(self.conv_out.bias)

    def forward(self, z_lq, residual):
        # Concatenate the LR latent and coarse residual along channels.
        x = torch.cat([z_lq, residual], dim=1)
        return self.conv_out(self.blocks(self.conv_in(x)))


class PlainResidualBlock(nn.Module):
    """Conventional two-convolution residual block used as an ablation control."""

    def __init__(self, channels=30, residual_scale=0.2):
        super().__init__()
        self.residual_scale = float(residual_scale)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.conv1 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1)

    def forward(self, x):
        return x + self.conv2(self.act(self.conv1(x))) * self.residual_scale


class ParameterMatchedResidualCorrection(nn.Module):
    """Plain residual control with approximately the same parameters as LRC."""

    def __init__(
            self,
            latent_channels=3,
            hidden_channels=30,
            num_blocks=11,
            residual_scale=0.2,
            zero_init=True):
        super().__init__()
        self.conv_in = nn.Conv2d(latent_channels * 2, hidden_channels, 1, 1, 0)
        self.blocks = nn.Sequential(*[
            PlainResidualBlock(hidden_channels, residual_scale)
            for _ in range(int(num_blocks))
        ])
        self.mix = nn.Conv2d(hidden_channels, hidden_channels, 1, 1, 0)
        self.conv_out = nn.Conv2d(hidden_channels, latent_channels, 1, 1, 0)
        if zero_init:
            nn.init.zeros_(self.conv_out.weight)
            nn.init.zeros_(self.conv_out.bias)

    def forward(self, z_lq, residual):
        x = torch.cat([z_lq, residual], dim=1)
        x = self.conv_in(x)
        x = self.mix(self.blocks(x))
        return self.conv_out(x)


def _transform_confidence_alpha(alpha, floor=0.0, gamma=1.0, threshold=0.0):
    if alpha is None:
        return None
    valid = alpha > 0
    conf = alpha.float().clamp(0.0, 1.0)
    if float(threshold) > 0.0:
        conf = torch.where(conf >= float(threshold), conf, torch.zeros_like(conf))
        valid = valid & (conf > 0)
    if float(gamma) != 1.0:
        conf = conf.pow(float(gamma))
    if float(floor) > 0.0:
        conf = torch.where(valid, float(floor) + (1.0 - float(floor)) * conf, torch.zeros_like(conf))
    return conf


def _text_context(mom, tokens, confidence, *, direct=False):
    """Weight token embeddings before injecting position information."""
    wrapper = mom.Transformer.transformer
    x = wrapper.token_emb(tokens)
    if confidence is not None:
        x = x * confidence.to(x.dtype).unsqueeze(-1)
    x = wrapper.project_emb(wrapper.emb_dropout(x + wrapper.pos_emb(x)))
    if direct:
        return wrapper.norm(x)

    num_memory = getattr(wrapper, "num_memory_tokens", 0)
    if num_memory:
        memory = wrapper.memory_tokens.unsqueeze(0).expand(tokens.size(0), -1, -1)
        x = torch.cat((memory, x), dim=1)
    x, _ = wrapper.attn_layers(x, return_hiddens=True)
    return wrapper.norm(x)[:, num_memory:]


def _normalize_lrc_checkpoint(checkpoint):
    """Identify older LRC checkpoints by their module settings and weight layout."""
    if "state_dict_LRC" in checkpoint:
        return
    candidates = []
    for key, state in checkpoint.items():
        if not key.startswith("state_dict_") or key in {"state_dict_IDM_Unet", "state_dict_VAE"}:
            continue
        name = key.removeprefix("state_dict_").lower()
        fields = ("block_type", "latent_channels", "num_rrdb")
        has_settings = all(f"{name}_{field}" in checkpoint for field in fields)
        has_weights = isinstance(state, dict) and {"conv_in.weight", "conv_out.weight"}.issubset(state)
        if has_settings and (has_weights or (not state and not checkpoint.get(f"{name}_enabled"))):
            candidates.append((key, name))
        elif has_settings or has_weights:
            raise ValueError("Incomplete LRC checkpoint. Use the full training checkpoint.")
    if not candidates:
        return
    if len(candidates) > 1:
        raise ValueError("Ambiguous LRC checkpoint layout")
    key, name = candidates[0]
    checkpoint["state_dict_LRC"] = checkpoint.pop(key)
    for mapping in (checkpoint, checkpoint.get("metrics") or {}):
        for key in list(mapping):
            if key.startswith(name + "_"):
                mapping["lrc" + key[len(name):]] = mapping.pop(key)
    cfg = checkpoint.get("cfg") or {}
    if name in cfg:
        cfg["lrc"] = cfg.pop(name)


class DiffTSR_pipline(DiffTSRBase):
    """Reuse DiffTSR initialization, diffusion schedules and forward noising."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.device = self.IDM_betas.device

    def register_buffer(self, name, attr):
        # Keep schedules on the device selected by this training process.
        setattr(self, name, attr.to(self.device) if torch.is_tensor(attr) else attr)

    def load_model(self, path, load_idm=True):
        """Load the backbone on CPU and map legacy axial parameter names."""
        weights = torch.load(path, map_location="cpu")
        if load_idm:
            self.IDM_Unet.load_state_dict(weights["IDM_Unet"])
        self.TDM_Decoder.load_state_dict({
            key.replace(".axial_pos_emb.weights_", ".axial_pos_emb.weights."): value
            for key, value in weights["TDM_Decoder"].items()
        })
        self.MoM_module.load_state_dict(weights["MoM_module"])
        self.VAE_model.load_state_dict(weights["VAE_model"])

    def _freeze_backbone(self):
        for module in (self.VAE_model, self.IDM_Unet, self.TDM_Decoder, self.MoM_module, self.Text_Prediction):
            module.requires_grad_(False)
        for net in (self.IDM_Unet, self.MoM_module):
            for module in net.modules():
                for flag in ("use_checkpoint", "checkpoint"):
                    if isinstance(getattr(module, flag, None), bool):
                        setattr(module, flag, False)

    def enable_IDM_lora(
            self,
            rank=4,
            alpha=None,
            dropout=0.0,
            include_conv=True,
            train_input_conv=True):
        """Add OSEDiff-style LoRA adapters inside the official IDM-Unet."""

        alpha = rank if alpha is None else alpha
        self._freeze_backbone()
        enc, dec, others = collect_osediff_unet_lora_targets(self.IDM_Unet)
        target_names = enc + dec + others
        injected = inject_lora_by_name(
            self.IDM_Unet,
            target_names,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            include_linear=True,
            include_conv=include_conv,
        )
        extra_trainable = ["input_blocks.0.0"] if train_input_conv else []
        mark_only_lora_and_extra_trainable(self.IDM_Unet, extra_trainable)

        self.IDM_lora_encoder_modules = enc
        self.IDM_lora_decoder_modules = dec
        self.IDM_lora_other_modules = others
        self.IDM_lora_injected_modules = injected
        self.IDM_lora_rank = rank
        self.IDM_lora_alpha = alpha
        self.IDM_lora_extra_trainable = extra_trainable
        self.IDM_lora_enabled = True
        trainable = sum(p.numel() for p in self.IDM_Unet.parameters() if p.requires_grad)
        self.IDM_lora_trainable_params = trainable
        return injected

    def disable_IDM_lora(self):
        """Freeze IDM without injecting adapters for location ablations."""

        self._freeze_backbone()
        self.IDM_Unet.eval()
        self.IDM_lora_encoder_modules = []
        self.IDM_lora_decoder_modules = []
        self.IDM_lora_other_modules = []
        self.IDM_lora_injected_modules = []
        self.IDM_lora_rank = None
        self.IDM_lora_alpha = None
        self.IDM_lora_extra_trainable = []
        self.IDM_lora_trainable_params = 0
        self.IDM_lora_enabled = False

    def enable_VAE_encoder_lora(
            self,
            rank=4,
            alpha=None,
            dropout=0.0,
            include_conv=True):
        """Add OSEDiff-style LoRA adapters to VAE encoder and quant_conv."""

        alpha = rank if alpha is None else alpha
        self.VAE_model.requires_grad_(False)
        targets = collect_osediff_vae_encoder_lora_targets(self.VAE_model)
        injected = inject_lora_by_name(
            self.VAE_model,
            targets,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            include_linear=True,
            include_conv=include_conv,
        )
        mark_only_lora_and_extra_trainable(self.VAE_model)

        self.VAE_lora_encoder_modules = targets
        self.VAE_lora_injected_modules = injected
        self.VAE_lora_rank = rank
        self.VAE_lora_alpha = alpha
        self.VAE_lora_trainable_params = sum(p.numel() for p in self.VAE_model.parameters() if p.requires_grad)
        return injected

    def set_IDM_lora_train(self):
        if hasattr(self, "VAE_lora_injected_modules"):
            self.VAE_model.train()
            mark_only_lora_and_extra_trainable(self.VAE_model)
        else:
            self.VAE_model.eval()
        if hasattr(self, "lrc"):
            self.lrc.train()
            self.lrc.requires_grad_(True)
        self.TDM_Decoder.eval()
        self.MoM_module.eval()
        self.Text_Prediction.eval()
        self.IDM_Unet.train(self.IDM_lora_enabled)
        if self.IDM_lora_enabled:
            mark_only_lora_and_extra_trainable(self.IDM_Unet, self.IDM_lora_extra_trainable)

    def lora_parameters(self):
        modules = [self.IDM_Unet]
        if hasattr(self, "VAE_lora_injected_modules"):
            modules.append(self.VAE_model)
        if hasattr(self, "lrc"):
            modules.append(self.lrc)
        return [p for module in modules for p in module.parameters() if p.requires_grad]

    def enable_lrc(
            self,
            latent_channels=3,
            hidden_channels=32,
            growth_channels=16,
            num_rrdb=1,
            block_type="rrdb",
            num_plain_blocks=11,
            residual_scale=0.2,
            zero_init=True):
        """Create the latent residual correction block or its plain residual control."""

        block_type = str(block_type).lower()
        if block_type == "rrdb":
            self.lrc = LatentResidualCorrection(
                latent_channels=int(latent_channels),
                hidden_channels=int(hidden_channels),
                growth_channels=int(growth_channels),
                num_rrdb=int(num_rrdb),
                residual_scale=float(residual_scale),
                zero_init=bool(zero_init),
            ).to(self.device)
        elif block_type == "plain_residual":
            self.lrc = ParameterMatchedResidualCorrection(
                latent_channels=int(latent_channels),
                hidden_channels=int(hidden_channels),
                num_blocks=int(num_plain_blocks),
                residual_scale=float(residual_scale),
                zero_init=bool(zero_init),
            ).to(self.device)
        else:
            raise ValueError("lrc block_type must be rrdb or plain_residual")
        self.lrc.requires_grad_(True)
        self.lrc_block_type = block_type
        self.lrc_latent_channels = int(latent_channels)
        self.lrc_hidden_channels = int(hidden_channels)
        self.lrc_growth_channels = int(growth_channels)
        self.lrc_num_rrdb = int(num_rrdb)
        self.lrc_num_plain_blocks = int(num_plain_blocks)
        self.lrc_residual_scale = float(residual_scale)
        self.lrc_trainable_params = sum(
            p.numel() for p in self.lrc.parameters() if p.requires_grad
        )
        return self.lrc

    def LRC_state_dict(self):
        if not hasattr(self, "lrc"):
            return {}
        return self.lrc.state_dict()

    def load_LRC_state_dict(self, state_dict, strict=True):
        if state_dict:
            if not hasattr(self, "lrc"):
                self.enable_lrc(zero_init=False)
            self.lrc.load_state_dict(state_dict, strict=strict)

    def IDM_lora_state_dict(self):
        if not getattr(self, "IDM_lora_enabled", True):
            return {}
        return lora_state_dict(
            self.IDM_Unet,
            getattr(self, "IDM_lora_extra_trainable", []),
        )

    def VAE_lora_state_dict(self):
        return lora_state_dict(self.VAE_model)

    def load_IDM_lora_state_dict(self, state_dict, strict=True):
        if not state_dict:
            return
        load_lora_state_dict(self.IDM_Unet, state_dict, strict=strict)

    def load_IDM_lora_checkpoint(self, path, map_location=None):
        checkpoint = torch.load(path, map_location=map_location or self.device)
        _normalize_lrc_checkpoint(checkpoint)
        if not hasattr(self, "IDM_lora_injected_modules"):
            self.disable_IDM_lora()
            if checkpoint.get("idm_lora_enabled", True):
                rank = int(checkpoint.get("rank") or 4)
                alpha = float(checkpoint.get("alpha") or rank)
                targets = checkpoint.get("injected_modules") or []
                self.IDM_lora_injected_modules = inject_lora_by_name(
                    self.IDM_Unet, targets, rank=rank, alpha=alpha,
                )
                self.IDM_lora_enabled = True
                self.IDM_lora_rank = rank
                self.IDM_lora_alpha = alpha
                self.IDM_lora_encoder_modules = checkpoint.get("encoder_modules", [])
                self.IDM_lora_decoder_modules = checkpoint.get("decoder_modules", [])
                self.IDM_lora_other_modules = checkpoint.get("other_modules", [])
                self.IDM_lora_extra_trainable = checkpoint.get("extra_trainable", [])
                mark_only_lora_and_extra_trainable(self.IDM_Unet, self.IDM_lora_extra_trainable)
                self.IDM_lora_trainable_params = sum(p.numel() for p in self.IDM_Unet.parameters() if p.requires_grad)
        self.load_IDM_lora_state_dict(checkpoint.get("state_dict_IDM_Unet", {}))
        if checkpoint.get("state_dict_VAE"):
            if not hasattr(self, "VAE_lora_injected_modules"):
                rank_vae = int(checkpoint.get("rank_vae") or checkpoint.get("rank") or 4)
                alpha_vae = float(checkpoint.get("alpha_vae") or rank_vae)
                vae_injected = checkpoint.get("vae_injected_modules") or []
                inject_lora_by_name(self.VAE_model, vae_injected, rank=rank_vae, alpha=alpha_vae)
                self.VAE_model.requires_grad_(False)
                mark_only_lora_and_extra_trainable(self.VAE_model)
                self.VAE_lora_encoder_modules = checkpoint.get("vae_encoder_modules", [])
                self.VAE_lora_injected_modules = vae_injected
                self.VAE_lora_rank = rank_vae
                self.VAE_lora_alpha = alpha_vae
                self.VAE_lora_trainable_params = sum(p.numel() for p in self.VAE_model.parameters() if p.requires_grad)
            load_lora_state_dict(self.VAE_model, checkpoint["state_dict_VAE"])
        if checkpoint.get("state_dict_LRC"):
            if not hasattr(self, "lrc"):
                self.enable_lrc(
                    latent_channels=int(checkpoint.get("lrc_latent_channels") or 3),
                    hidden_channels=int(checkpoint.get("lrc_hidden_channels") or 32),
                    growth_channels=int(checkpoint.get("lrc_growth_channels") or 16),
                    num_rrdb=int(checkpoint.get("lrc_num_rrdb") or 1),
                    block_type=str(checkpoint.get("lrc_block_type") or "rrdb"),
                    num_plain_blocks=int(checkpoint.get("lrc_num_plain_blocks") or 11),
                    residual_scale=float(checkpoint.get("lrc_residual_scale") or 0.2),
                    zero_init=False,
                )
            self.load_LRC_state_dict(checkpoint["state_dict_LRC"])
        return checkpoint

    def IDM_predict_start_from_noise(self, x_t, t, noise):
        a = extract_into_tensor(self.IDM_sqrt_recip_alphas_cumprod, t, x_t.shape)
        b = extract_into_tensor(self.IDM_sqrt_recipm1_alphas_cumprod, t, x_t.shape)
        return a * x_t - b * noise

    def MoM_forward(self, c_t, z_lr, z_t, t, alpha=None, use_confidence=False):
        if not use_confidence or alpha is None:
            return self.MoM_module(c_t, z_lr, z_t, t)
        mom = self.MoM_module
        image_latents = torch.cat((z_lr, z_t), dim=1) * mom.scale_factor
        context = mom.first_embeder(c_t)
        context = context * alpha.to(context.dtype).unsqueeze(-1)
        image_condition = mom.Unet(image_latents, timesteps=t, context=context)
        return image_condition, _text_context(mom, c_t, alpha)

    def DiffTSR_one_step_tensor(
            self,
            lq_image,
            c_t=None,
            start_mode="official_qsample",
            latent_scale_mode="official_infer",
            one_step_t=999,
            residual_scale=0.1,
            noise=None,
            alpha=None,
            use_confidence=False,
            confidence_floor=0.0,
            confidence_gamma=1.0,
            confidence_threshold=0.0,
            text_condition_mode="mom",
            force_null_text_condition=False,
            return_intermediate=False):
        """Run Algorithm 1 with one IDM prediction and optional latent correction."""

        if start_mode not in ["osediff_control", "official_qsample", "direct_residual"]:
            raise ValueError("start_mode must be osediff_control, official_qsample, or direct_residual")
        if latent_scale_mode not in ["training_scaled", "official_infer"]:
            raise ValueError("latent_scale_mode must be training_scaled or official_infer")
        if text_condition_mode not in ["mom", "zero", "direct_token"]:
            raise ValueError("text_condition_mode must be mom, zero, or direct_token")

        lq_image = lq_image.to(self.device).float()
        if text_condition_mode == "zero":
            c_t = torch.full(
                (lq_image.shape[0], self.max_length),
                self.num_classes - 1,
                device=self.device,
                dtype=torch.long,
            )
            alpha = torch.zeros_like(c_t, device=self.device, dtype=torch.float32)
        elif c_t is None:
            # Predict TransOCR tokens and confidence scores.
            with torch.no_grad():
                if use_confidence and hasattr(self.Text_Prediction, "predict_with_confidence"):
                    c_t, alpha = self.Text_Prediction.predict_with_confidence(lq_image)
                    c_t = c_t.to(self.device)
                    alpha = alpha.to(self.device)
                else:
                    c_t = self.Text_Prediction.predict(lq_image).to(self.device)
        else:
            c_t = c_t.to(self.device).long()
            if use_confidence and alpha is not None:
                alpha = alpha.to(self.device).float()
            elif use_confidence:
                alpha = torch.ones_like(c_t, device=self.device, dtype=torch.float32)

        # Encode the LR image.
        z_LR = self.VAE_model.encode(lq_image).sample()
        if latent_scale_mode == "training_scaled":
            z_LR = z_LR * self.scale_factor

        b = z_LR.shape[0]
        one_step_t = max(0, min(999, int(one_step_t)))
        t = torch.full((b,), one_step_t, device=self.device, dtype=torch.long)
        if start_mode == "official_qsample":
            # Sample the noisy latent at the selected fixed timestep.
            noise = torch.randn_like(z_LR, device=z_LR.device) if noise is None else noise.to(z_LR.device)
            z_t = self.IDM_q_sample(x_start=z_LR, t=t, noise=noise)
        else:
            z_t = z_LR

        alpha_for_mom = _transform_confidence_alpha(
            alpha,
            floor=confidence_floor,
            gamma=confidence_gamma,
            threshold=confidence_threshold,
        ) if use_confidence else alpha

        if text_condition_mode == "zero":
            wrapper = self.MoM_module.Transformer.transformer
            context_dim = int(getattr(wrapper.attn_layers, "dim", wrapper.token_emb.embedding_dim))
            Ccond_t = torch.zeros(
                (b, self.max_length, context_dim),
                device=z_LR.device,
                dtype=z_LR.dtype,
            )
        elif text_condition_mode == "direct_token":
            Ccond_t = _text_context(
                self.MoM_module, c_t, alpha_for_mom if use_confidence else None, direct=True,
            )
        else:
            _, Ccond_t = self.MoM_forward(
                c_t, z_LR, z_t, t, alpha=alpha_for_mom, use_confidence=use_confidence,
            )
        if force_null_text_condition:
            Ccond_t = torch.zeros_like(Ccond_t)
        # Run IDM once.
        eps = self.IDM_Unet(x=torch.cat([z_t, z_LR], dim=1), timesteps=t, context=Ccond_t)
        if start_mode == "direct_residual":
            z_0 = z_LR + float(residual_scale) * eps
        else:
            # Recover the coarse clean latent from the noise prediction.
            z_0 = self.IDM_predict_start_from_noise(z_t, t=t, noise=eps)
        lrc_delta = None
        lrc_residual = None
        if hasattr(self, "lrc"):
            # Correct the LR-to-clean residual before decoding.
            lrc_residual = z_LR - z_0
            lrc_delta = self.lrc(z_LR, lrc_residual)
            z_0 = z_LR - (lrc_residual + lrc_delta)
        # Decode the corrected latent.
        img = self.VAE_model.decode(1. / self.scale_factor * z_0)
        img = torch.clamp(img, 0., 1.)

        if return_intermediate:
            return {
                "image": img,
                "z0": z_0,
                "eps": eps,
                "lrc_delta": lrc_delta,
                "lrc_residual": lrc_residual,
                "z_lr": z_LR,
                "z_t": z_t,
                "t": t,
                "one_step_t": one_step_t,
                "residual_scale": residual_scale,
                "c_t": c_t,
                "alpha": alpha_for_mom,
                "raw_alpha": alpha,
                "text_condition_mode": text_condition_mode,
            }
        return img
