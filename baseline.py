import rawpy
import argparse
from typing import List, Tuple
from pathlib import Path

import cv2
import torch
import numpy as np
import imageio.v3 as iio

from raw_processing import ProcessImages
from bm3d_denoising import denoise_bm3d_raw

import sys
import os

aspan_path = os.path.join(os.path.dirname(__file__), 'ml_aspanformer')
if aspan_path not in sys.path:
    sys.path.append(aspan_path)

import demo.demo_utils  as demo_utils
from src.ASpanFormer.aspanformer import ASpanFormer 
from src.config.default import get_cfg_defaults
from src.utils.misc import lower_config


def parse_args():
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--config_path', type=str, default='ml_aspanformer/configs/aspan/outdoor/aspan_test.py',
        help='path for config file.')
    parser.add_argument('--weights_path', type=str, default='ml_aspanformer/weights/outdoor.ckpt',
        help='path for model weights.')
    parser.add_argument('--long_dim', type=int, default=1920,
        help='resize for half of longest dim of image.')
    parser.add_argument('--images_paths', type=str, required=True,
        help='yaml with images paths')
    
    return parser.parse_args()


def find_homographies(srgb_images: List[np.ndarray], matcher) -> List[np.ndarray]:
    ref_image = cv2.cvtColor(srgb_images[0], cv2.COLOR_RGB2GRAY)
    ref_image = cv2.resize(ref_image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    
    ref_resized = demo_utils.resize(ref_image,args.long_dim)
    img0 = torch.from_numpy(ref_resized/255.)[None,None].cuda().float()
    
    homographies = []
    
    for unaligned in srgb_images[1:]:
        unaligned_g = cv2.cvtColor(unaligned, cv2.COLOR_RGB2GRAY)
        unaligned_g = cv2.resize(unaligned_g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        
        unaligned_resized = demo_utils.resize(unaligned_g, args.long_dim)
        img1 = torch.from_numpy(unaligned_resized/255.)[None,None].cuda().float()

        data={'image0':img0, 'image1':img1} 
        
        with torch.no_grad():   
            matcher(data,online_resize=True)
            corr0, corr1=data['mkpts0_f'].cpu().numpy(), data['mkpts1_f'].cpu().numpy()
            
        H, _ = cv2.findHomography(corr1, corr0, cv2.RANSAC, 10.0)
        
        homographies.append(H)
        
    return homographies


def warp_raw(raw_images: List[np.ndarray], homographies: List[np.ndarray]) -> List[tuple]:
    aligned_data = []
    
    for raw_image, H in zip(raw_images, homographies):
        channels = [
            raw_image[0::2, 0::2],
            raw_image[0::2, 1::2],
            raw_image[1::2, 0::2],
            raw_image[1::2, 1::2]
        ]
            
        h, w = channels[0].shape
        mask_ones = np.ones((h, w), dtype=np.float32)
        warped_mask = cv2.warpPerspective(mask_ones, H, (w, h))
        
        binary_mask_half = (warped_mask > 0.99).astype(np.float32)

        warped_channels = [cv2.warpPerspective(ch, H, (w, h)) for ch in channels]

        aligned_raw = np.empty_like(raw_image)
        aligned_raw[0::2, 0::2] = warped_channels[0]
        aligned_raw[0::2, 1::2] = warped_channels[1]
        aligned_raw[1::2, 0::2] = warped_channels[2]
        aligned_raw[1::2, 1::2] = warped_channels[3]
        
        full_mask = np.empty_like(raw_image)
        full_mask[0::2, 0::2] = binary_mask_half
        full_mask[0::2, 1::2] = binary_mask_half
        full_mask[1::2, 0::2] = binary_mask_half
        full_mask[1::2, 1::2] = binary_mask_half
        
        aligned_data.append((aligned_raw, full_mask))
        
    return aligned_data

def average_raw_images(aligned_data: List[tuple]) -> np.ndarray:
    sum_image = np.zeros(aligned_data[0][0].shape, dtype=np.float32)
    count_map = np.zeros(aligned_data[0][0].shape, dtype=np.float32)
    
    for img, mask in aligned_data:
        sum_image += img * mask
        count_map += mask
    
    return sum_image / np.maximum(count_map, 1)


def read_and_average(images_path: Path) -> Tuple[np.ndarray, list, ProcessImages]:
    img_list = sorted(images_path.glob('*.dng'))

    wb_list = []
    raw_images = []
    srgb_images = []

    for index, img in enumerate(img_list):
        with rawpy.imread(str(img)) as raw:
            raw_images.append(raw.raw_image_visible.copy().astype(np.float32))
            srgb_images.append(raw.postprocess())
            
            black_level = raw.black_level_per_channel
            white_level = raw.white_level
            pattern_matrix = raw.raw_pattern
            wb_list.append(raw.camera_whitebalance)
            camera_matrix = raw.color_matrix[:3, :3]
            
            if not index:
                pipeline = ProcessImages(black_level, white_level, 'BGGR', pattern_matrix, camera_matrix)
                
    config = get_cfg_defaults()
    config.merge_from_file(args.config_path)
    _config = lower_config(config)
    matcher = ASpanFormer(config=_config['aspan'])
    state_dict = torch.load(args.weights_path, map_location='cpu')['state_dict']
    matcher.load_state_dict(state_dict,strict=False)
    matcher.cuda(),matcher.eval()
    
    homographies = find_homographies(srgb_images, matcher)
    warped_data = warp_raw(raw_images[1:], homographies)
    
    ref_raw = raw_images[0]
    ref_mask = np.ones_like(ref_raw, dtype=np.float32)
    
    all_aligned_data = [(ref_raw, ref_mask)] + warped_data
    
    average = average_raw_images(all_aligned_data)
    
    return average, wb_list, pipeline


if __name__ == '__main__':
    args = parse_args()
    
    test_path = Path(args.images_paths)
    
    for val_dir in sorted(test_path.iterdir()):
        output_dir = Path(val_dir.parent.parent.joinpath('baseline_output/'))
        output_dir.mkdir(exist_ok=True, parents=True)
        
        average, wb_list, pipeline = read_and_average(val_dir)
        denoised = denoise_bm3d_raw(average, sigma=3.0/2047.0)
                
        iio.imwrite(str(output_dir / f'{val_dir.name}.png'), (denoised * (2**16 - 1)).astype(np.uint16))