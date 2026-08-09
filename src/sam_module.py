"""SAM2 segmentation wrapper."""
import numpy as np
import torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

class SAMSegmenter:
    def __init__(self, checkpoint, model_cfg="sam2.1_hiera_l.yaml", device=""):
        if device == "":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        sam2_model = build_sam2(model_cfg, checkpoint, device=device)
        self.predictor = SAM2ImagePredictor(sam2_model)

    def set_image(self, frame_rgb):
        self.predictor.set_image(frame_rgb)

    def segment_boxes(self, boxes):
        if not boxes:
            return []
        input_boxes = np.array(boxes)
        masks, _, _ = self.predictor.predict(
            point_coords=None,
            point_labels=None,
            box=input_boxes,
            multimask_output=False,
        )
        if masks.ndim == 3:
            return [masks[0].astype(bool)]
        return [masks[i, 0].astype(bool) for i in range(masks.shape[0])]
