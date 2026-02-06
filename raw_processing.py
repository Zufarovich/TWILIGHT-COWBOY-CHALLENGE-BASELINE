from typing import Literal
from debayering import menon

import cv2
import numpy as np
import numpy.typing as npt


class ProcessImages():
    def __init__(
        self,
        black_level : list,
        white_level: int,
        pattern: Literal['RGGB', 'BGGR', 'GRBG', 'GBRG'],
        pattern_matrix: np.ndarray,
        camera_matrix: np.ndarray
    ):

        self.black_level = np.array(black_level)
        self.white_level = white_level
        self.pattern = pattern
        self.pattern_matrix = pattern_matrix
        self.cst_matrix =  np.linalg.inv(camera_matrix) 
        self.cst_matrix /= self.cst_matrix.sum(axis=1)[:, np.newaxis]


    def normalize_image(self, image: np.ndarray) -> npt.NDArray[np.float32]:
        h, w = image.shape
        
        reshaped_image = image.reshape(h // 2, 2, w // 2, 2)
        black_levels = self.black_level[self.pattern_matrix]
        black_levels_matrix = black_levels.reshape(1, 2, 1, 2)
    
        substracted = reshaped_image - black_levels_matrix
        substracted = np.maximum(substracted, 0)

        scale_factor = self.white_level - black_levels_matrix
        normalized = substracted / scale_factor
        normalized = normalized / normalized.max()

        return normalized.reshape(h, w).astype(np.float32)
    
    
    def debayer_image(self, image: np.ndarray) -> npt.NDArray[np.float32]:
        rgb =  menon.bayer2rgb(image, pattern = self.pattern)
        return np.clip(rgb, 0, 1)
    
    
    @staticmethod
    def apply_wb(image: np.ndarray, camera_wb: list) -> npt.NDArray[np.float32]:
        wb_applied = image * camera_wb[:3]
        
        return np.clip(wb_applied, 0, 1)
    
    
    def apply_cst(self, image: np.ndarray) -> npt.NDArray[np.float32]:
        xyz_image = image @ self.cst_matrix.T
        srgb_image = cv2.cvtColor(xyz_image.astype(np.float32), cv2.COLOR_XYZ2RGB)
        
        return np.array(srgb_image, dtype=np.float32)

    @staticmethod
    def apply_gamma_correction(image: np.ndarray) -> npt.NDArray[np.float32]:
        return np.power(image, 1/2.2)
    
    def render_srgb(self, image: np.ndarray, camera_wb: list)-> npt.NDArray[np.uint8]:
        normalized = self.normalize_image(image)
        debayered = self.debayer_image(normalized)
        wb_applied = self.apply_wb(debayered, camera_wb)
        cst_applied = np.clip(self.apply_cst(wb_applied), 0, 1)
        srgb = self.apply_gamma_correction(cst_applied)
        
        return  (np.clip(srgb, 0, 1) * 255).astype(np.uint8)
    