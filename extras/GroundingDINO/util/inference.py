import argparse
import functools
import inspect
from typing import Tuple, List

import ldm_patched.modules.model_management as model_management
from ldm_patched.modules.model_patcher import ModelPatcher
from modules.config import path_inpaint
from modules.model_loader import load_file_from_url

import numpy as np
import supervision as sv
import torch
import transformers
from transformers import PreTrainedModel
from transformers.utils import ModelOutput


def _ensure_transformers5_compat():
    if not hasattr(transformers, "RobertaTokenizerFast") and hasattr(transformers, "RobertaTokenizer"):
        transformers.RobertaTokenizerFast = transformers.RobertaTokenizer

    try:
        from transformers.models.bert.modeling_bert import BertEmbeddings
        sig = inspect.signature(BertEmbeddings.forward)
        if "past_key_values_length" not in sig.parameters and "cache_length" in sig.parameters:
            orig_bert_emb_forward = BertEmbeddings.forward

            @functools.wraps(orig_bert_emb_forward)
            def _compat_bert_emb_forward(self, *args, past_key_values_length=0, **kwargs):
                if "cache_length" not in kwargs:
                    kwargs["cache_length"] = past_key_values_length
                return orig_bert_emb_forward(self, *args, **kwargs)

            BertEmbeddings.forward = _compat_bert_emb_forward
    except Exception:
        pass

    if not hasattr(ModelOutput, "past_key_values"):
        ModelOutput.past_key_values = property(lambda self: self.get("cache", self.get("past_key_values")))

    if not hasattr(PreTrainedModel, "get_extended_attention_mask"):
        def get_extended_attention_mask(self, attention_mask, input_shape, device=None, dtype=None):
            if dtype is None:
                dtype = self.dtype
            if attention_mask.dim() == 3:
                extended = attention_mask[:, None, :, :]
            elif attention_mask.dim() == 2:
                if getattr(self.config, "is_decoder", False):
                    batch_size, seq_length = input_shape
                    seq_ids = torch.arange(seq_length, device=attention_mask.device)
                    causal_mask = seq_ids[None, None, :].repeat(batch_size, seq_length, 1) <= seq_ids[None, :, None]
                    causal_mask = causal_mask.to(attention_mask.dtype)
                    if causal_mask.shape[1] < attention_mask.shape[1]:
                        prefix_seq_len = attention_mask.shape[1] - causal_mask.shape[1]
                        causal_mask = torch.cat(
                            [torch.ones((batch_size, seq_length, prefix_seq_len), device=attention_mask.device, dtype=causal_mask.dtype), causal_mask],
                            dim=-1,
                        )
                    extended = causal_mask[:, None, :, :] * attention_mask[:, None, None, :]
                else:
                    extended = attention_mask[:, None, None, :]
            else:
                raise ValueError(f"Wrong shape for attention_mask ({attention_mask.shape})")
            extended = extended.to(dtype=dtype)
            return (1.0 - extended) * torch.finfo(dtype).min

        PreTrainedModel.get_extended_attention_mask = get_extended_attention_mask

    if not hasattr(PreTrainedModel, "invert_attention_mask"):
        def invert_attention_mask(self, encoder_attention_mask):
            if encoder_attention_mask.dim() == 3:
                extended = encoder_attention_mask[:, None, :, :]
            elif encoder_attention_mask.dim() == 2:
                extended = encoder_attention_mask[:, None, None, :]
            else:
                raise ValueError(f"Wrong shape for encoder_attention_mask ({encoder_attention_mask.shape})")
            extended = extended.to(dtype=self.dtype)
            return (1.0 - extended) * torch.finfo(self.dtype).min

        PreTrainedModel.invert_attention_mask = invert_attention_mask

    if not hasattr(PreTrainedModel, "get_head_mask"):
        def get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
            if head_mask is not None:
                if head_mask.dim() == 1:
                    head_mask = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
                    head_mask = head_mask.expand(num_hidden_layers, -1, -1, -1, -1)
                elif head_mask.dim() == 2:
                    head_mask = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
                if is_attention_chunked is True:
                    head_mask = head_mask.unsqueeze(-1)
            else:
                head_mask = [None] * num_hidden_layers
            return head_mask

        PreTrainedModel.get_head_mask = get_head_mask


_ensure_transformers5_compat()

from groundingdino.util.inference import Model
from groundingdino.util.inference import load_model, preprocess_caption, get_phrases_from_posmap


class GroundingDinoModel(Model):
    def __init__(self):
        self.config_file = 'extras/GroundingDINO/config/GroundingDINO_SwinT_OGC.py'
        self.model = None
        self.load_device = torch.device('cpu')
        self.offload_device = torch.device('cpu')

    @torch.no_grad()
    @torch.inference_mode()
    def predict_with_caption(
            self,
            image: np.ndarray,
            caption: str,
            box_threshold: float = 0.35,
            text_threshold: float = 0.25
    ) -> Tuple[sv.Detections, torch.Tensor, torch.Tensor, List[str]]:
        if self.model is None:
            filename = load_file_from_url(
                url="https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth",
                file_name='groundingdino_swint_ogc.pth',
                model_dir=path_inpaint)
            if hasattr(torch.serialization, "safe_globals"):
                with torch.serialization.safe_globals([argparse.Namespace]):
                    model = load_model(model_config_path=self.config_file, model_checkpoint_path=filename)
            else:
                model = load_model(model_config_path=self.config_file, model_checkpoint_path=filename)

            self.load_device = model_management.text_encoder_device()
            self.offload_device = model_management.text_encoder_offload_device()

            model.to(self.offload_device)

            self.model = ModelPatcher(model, load_device=self.load_device, offload_device=self.offload_device)

        model_management.load_model_gpu(self.model)

        processed_image = GroundingDinoModel.preprocess_image(image_bgr=image).to(self.load_device)
        boxes, logits, phrases = predict(
            model=self.model,
            image=processed_image,
            caption=caption,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            device=self.load_device)
        source_h, source_w, _ = image.shape
        detections = GroundingDinoModel.post_process_result(
            source_h=source_h,
            source_w=source_w,
            boxes=boxes,
            logits=logits)
        return detections, boxes, logits, phrases


def predict(
        model,
        image: torch.Tensor,
        caption: str,
        box_threshold: float,
        text_threshold: float,
        device: str = "cuda"
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    caption = preprocess_caption(caption=caption)

    # override to use model wrapped by patcher
    model = model.model.to(device)
    image = image.to(device)

    with torch.no_grad():
        outputs = model(image[None], captions=[caption])

    prediction_logits = outputs["pred_logits"].cpu().sigmoid()[0]  # prediction_logits.shape = (nq, 256)
    prediction_boxes = outputs["pred_boxes"].cpu()[0]  # prediction_boxes.shape = (nq, 4)

    mask = prediction_logits.max(dim=1)[0] > box_threshold
    logits = prediction_logits[mask]  # logits.shape = (n, 256)
    boxes = prediction_boxes[mask]  # boxes.shape = (n, 4)

    tokenizer = model.tokenizer
    tokenized = tokenizer(caption)

    phrases = [
        get_phrases_from_posmap(logit > text_threshold, tokenized, tokenizer).replace('.', '')
        for logit
        in logits
    ]

    return boxes, logits.max(dim=1)[0], phrases


default_groundingdino = GroundingDinoModel().predict_with_caption
