from pathlib import Path
from typing import List
from concurrent.futures import ProcessPoolExecutor

import rawpy
import bm3d
import numpy as np
import imageio.v3 as iio

from raw_processing import ProcessImages


def split_bayer(raw_image: np.ndarray) -> List:
    ch1 = raw_image[::2, ::2]
    ch2 = raw_image[1::2, ::2]
    ch3 = raw_image[::2, 1::2]
    ch4 = raw_image[1::2, 1::2]
    
    return [ch1, ch2, ch3, ch4]


def process_channel(args):
    img, sigma = args
    return bm3d.bm3d(img, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.ALL_STAGES)


def merge_bayer(channels: np.ndarray):
    c, h_half, w_half = channels.shape
    
    merged = np.zeros((h_half*2, w_half*2), dtype=np.float32)
    
    merged[::2, ::2] = channels[0]
    merged[1::2, ::2] = channels[1]
    merged[::2, 1::2] = channels[2]
    merged[1::2, 1::2] = channels[3]
    
    return merged


def denoise_bm3d_raw(raw_image: np.ndarray, sigma: float = 5.0 / 255.0) -> np.ndarray:
    raw_max = raw_image.max()
    image = raw_image / raw_max
    
    channels = split_bayer(image)
    
    tasks = [(channels[i], sigma) for i in range(4)]
    
    with ProcessPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(process_channel, tasks))
        
    output = merge_bayer(np.array(results))
    output = (output - np.quantile(output, 0.01)) / (np.quantile(output, 0.99) - np.quantile(output, 0.01))
            
    return np.clip(output, 0, 1)