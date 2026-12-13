"""Compute OCR cross-entropy loss using a frozen text recognizer."""
# Adapted from YuzheZhang-1999/DiffTSR. See third_party/DiffTSR/LICENSE.
import torch.nn.functional as F
from torch import nn

from model.TDM.utils.util import converter

from .text_prediction import load_transocr


class Trans_OCR_loss(nn.Module):
    def __init__(self, *, alphabet_path, ckpt_path, loss_weight=0.01, imgH=32, imgW=256):
        super().__init__()
        self.size = (imgH, imgW)
        self.loss_weight = loss_weight
        self.trans_ocr_model, _ = load_transocr(alphabet_path, ckpt_path)
        self.trans_ocr_model.requires_grad_(False)

    def forward(self, recon_image, gt_label):
        lengths, prefix, targets, _ = converter(gt_label)
        image = F.interpolate(recon_image, size=self.size)
        logits = self.trans_ocr_model(image, lengths, prefix)["pred"]
        return self.loss_weight * F.cross_entropy(logits, targets)
