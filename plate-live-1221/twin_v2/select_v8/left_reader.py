"""Offline three-view detector for calibrated wrist/left/right RGB crops.
Retain network confidence separately from the tracker acceptance flag.
"""
import torch
import numpy as np
import cv2 as cv
from choose import select

@torch.inference_mode()
def detect_ball(reader, images, exposure_times):
    rgb = np.stack([cv.resize(im, (384,384), interpolation=cv.INTER_LINEAR) for im in images])
    data = torch.from_numpy(rgb).to(reader.device).permute(0,3,1,2)
    pred = reader.model((data.half() if reader.half else data.float()) / 255.)[0]
    idx = pred[:,4].topk(64, dim=-1).indices
    idx[:,0] = pred[:,4].argmax(-1)
    boxes = pred[:,:5].transpose(1,2).gather(1, idx[:,:,None].expand(-1,-1,5)).float().cpu().numpy()
    boxes[:,:,:4] *= np.array([len(im)/384 for im in images])[:,None,None]
    raw = boxes[:,0].copy()
    result = raw.copy()
    result[1] = select(boxes[1], result[2], exposure_times[1]-exposure_times[2])
    accepted = result[:,4] >= .25
    accepted[1] = result[1,4] > 0
    return result, accepted, raw
