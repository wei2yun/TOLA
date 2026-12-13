"""Shared model setup for TOLA training and inference."""
import yaml

from .upstream import difftsr_root


def model_params(paths: dict) -> dict:
    root = difftsr_root()
    config = root / "model/DiffTSR_config.yaml"
    params = yaml.safe_load(config.read_text(encoding="utf-8"))["model"]["params"]
    prediction = params["Text_Prediction_config"]
    prediction["target"] = "tola.text_prediction.Text_Prediction"
    prediction.setdefault("params", {}).update(
        alphabet_path=str(root / "model/TDM/utils/benchmark.txt"),
        ckpt_path=paths["transocr_ckpt"],
    )
    return params


def load_base(paths: dict):
    params = model_params(paths)
    from .pipeline import DiffTSR_pipline

    model = DiffTSR_pipline(**params)
    model.load_model(paths["difftsr_ckpt"])
    return model


def one_step_options(train: dict) -> dict:
    return {
        "start_mode": train.get("start_mode", "official_qsample"),
        "latent_scale_mode": train.get("latent_scale_mode", "official_infer"),
        "one_step_t": int(train.get("single_step_t", 999)),
        "residual_scale": float(train.get("residual_scale", 0.1)),
        "use_confidence": bool(train.get("use_confidence", True)),
        "confidence_floor": float(train.get("confidence_floor", 0.0)),
        "confidence_gamma": float(train.get("confidence_gamma", 1.0)),
        "confidence_threshold": float(train.get("confidence_threshold", 0.0)),
        "text_condition_mode": train.get("text_condition_mode", "mom"),
    }
