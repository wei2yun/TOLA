"""Per-token confidence for DiffTSR's TransOCR predictions."""
# Adapted from YuzheZhang-1999/DiffTSR. See third_party/DiffTSR/LICENSE.
import torch
import torch.nn.functional as F
import zhconv
from torch import nn

from model.IDM.utils.alphabets import alphabet as IDM_alphabet
from model.TDM.models.text_prediction import Text_Prediction as DiffTSRTextPrediction
from model.TDM.models.transocr import Transformer
from model.TDM.utils.util import get_alphabet, tensor2str


def load_transocr(alphabet_path, ckpt_path):
    """Restore raw and DataParallel checkpoints on the current process's GPU."""
    alphabet = get_alphabet(alphabet_path)
    model = Transformer(len(alphabet)).cuda()
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict({
        key.removeprefix("module.").removeprefix("module."): value
        for key, value in state.items()
    })
    return model.eval(), alphabet


class Text_Prediction(DiffTSRTextPrediction):
    def __init__(self, *, alphabet_path, ckpt_path, imgH=32, imgW=256):
        # Use one recognizer per torchrun process in place of upstream DataParallel.
        nn.Module.__init__(self)
        self.imgH, self.imgW = imgH, imgW
        self.alphabet_path = alphabet_path
        self.trans_ocr_model, self.alphabet = load_transocr(alphabet_path, ckpt_path)
        self.IDM_alphabet = IDM_alphabet
        self.max_length = 24

    def predict(self, input_image):
        return self.predict_with_confidence(input_image)[0]

    @torch.no_grad()
    def predict_with_confidence(self, input_image):
        """Return DiffTSR token IDs and greedy probabilities, zeroing padding."""
        image = F.interpolate(input_image, size=(self.imgH, self.imgW))
        batch = image.shape[0]
        prefix = torch.zeros(batch, 1, dtype=torch.long, device=image.device)
        scores = torch.zeros(batch, self.max_length, dtype=torch.float32, device=image.device)
        features = None
        for step in range(self.max_length):
            lengths = prefix.new_full((batch,), step + 1)
            result = self.trans_ocr_model(image, lengths, prefix, conv_feature=features, test=True)
            features = result["conv"]
            confidence, token = result["pred"][:, -1].softmax(dim=-1).max(dim=-1)
            scores[:, step] = confidence
            prefix = torch.cat((prefix, token[:, None]), dim=1)

        # DiffTSR's decoding window counts START as the first of 24 slots.
        end = len(self.alphabet) - 1
        labels = torch.empty(batch, self.max_length, dtype=torch.long)
        for i, tokens in enumerate(prefix[:, 1:self.max_length].tolist()):
            if end in tokens:
                tokens = tokens[:tokens.index(end)]
            text = zhconv.convert(tensor2str(tokens, self.alphabet_path), "zh-cn")
            labels[i] = self.get_padding_label_from_text(text)
            scores[i, len(text):] = 0
        return labels.to(image.device), scores
