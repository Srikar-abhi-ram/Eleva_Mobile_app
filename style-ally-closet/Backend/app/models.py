import asyncio
from typing import Tuple, Dict
from PIL import Image
import numpy as np
import torch

# SegFormer imports
from transformers import SegformerForSemanticSegmentation, AutoImageProcessor

# mmseg (optional, for advanced users)
try:
    from mmseg.apis import init_segmentor, inference_segmentor
    has_mmseg = True
except ImportError:
    has_mmseg = False


class ModelManager:
    """Lazy loads requested backend and runs inference.
    Returns (mask_array, label_map).
    """
    def __init__(self):
        self._segformer = None
        self._processor = None
        self._mmseg_model = None
        self._lock = asyncio.Lock()

    async def predict(self, pil_image: Image.Image, backend: str = "segformer") -> Tuple[np.ndarray, Dict]:
        if backend == "segformer":
            return await asyncio.get_event_loop().run_in_executor(None, self._predict_segformer, pil_image)
        elif backend == "mmseg":
            if not has_mmseg:
                raise RuntimeError("MMSeg backend requested but not installed.")
            return await asyncio.get_event_loop().run_in_executor(None, self._predict_mmseg, pil_image)
        else:
            raise RuntimeError(f"Unknown backend: {backend}")

    def _ensure_segformer(self):
        if self._segformer is None:
            model_name = "nvidia/segformer-b2-finetuned-ade-512-512"
            self._processor = AutoImageProcessor.from_pretrained(model_name)
            self._segformer = SegformerForSemanticSegmentation.from_pretrained(model_name)
            if torch.cuda.is_available():
                self._segformer.to(torch.device('cuda'))

    def _predict_segformer(self, pil_image: Image.Image):
        self._ensure_segformer()
        inputs = self._processor(images=pil_image, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.to(torch.device('cuda')) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._segformer(**inputs)
            logits = outputs.logits.cpu()

        upsampled_logits = torch.nn.functional.interpolate(
            logits,
            size=pil_image.size[::-1],
            mode="bilinear",
            align_corners=False
        )
        pred_mask = upsampled_logits.argmax(dim=1)[0].numpy()
        id2label = self._segformer.config.id2label
        return pred_mask, id2label

    def _predict_mmseg(self, pil_image: Image.Image):
        if self._mmseg_model is None:
            config_file = "configs/segformer/segformer_mit-b0_512x512_160k_ade20k.py"
            checkpoint_file = "checkpoints/segformer_mit-b0.pth"
            self._mmseg_model = init_segmentor(config_file, checkpoint_file, device="cuda" if torch.cuda.is_available() else "cpu")

        result = inference_segmentor(self._mmseg_model, np.array(pil_image))
        mask = result[0]
        id2label = {i: str(i) for i in np.unique(mask)}
        return mask, id2label
