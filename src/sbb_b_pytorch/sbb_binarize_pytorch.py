#!/usr/bin/env python3
"""
PyTorch conversion of SBB Binarizer with Input/Output Transposition Wrapper
Directly copied code from https://github.com/qurator-spk/eynollah/blob/main/src/eynollah/sbb_binarize.py

Handles the NHWC/NCHW format mismatch by wrapping the original converted model
Added checks for type safety

"""

import os
from pathlib import Path
import numpy as np
import cv2
import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class TransposeWrapper(nn.Module):
    """Wrapper that handles input/output format conversion"""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        # Input: NCHW [1, 3, 224, 448]
        # Convert to NHWC for the wrapped model: [1, 224, 448, 3]
        x_nhwc = x.permute(0, 2, 3, 1)

        # Run the original model
        output = self.model(x_nhwc)

        # Handle different output formats
        if isinstance(output, dict):
            # Named outputs - take the first one
            output = list(output.values())[0]

        # Output is in NHWC format [1, 224, 448, 2]
        # Convert to NCHW: [1, 2, 224, 448]
        if len(output.shape) == 4:
            output = output.permute(0, 3, 1, 2)

        return output


class SbbBinarizerPyTorch:
    """
    Fixed PyTorch implementation of SBB Binarization with format wrapper
    """

    def __init__(self, model_path: str, device: str = "auto", logger=None):
        self.model_path = model_path
        self.log = logger if logger else logging.getLogger("SbbBinarizerPyTorch")

        # Set device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        print(f"🎯 Using device: {self.device}")

        # Load model
        self.model, self.model_height, self.model_width, self.n_classes = (
            self.load_model(model_path)
        )
        print(f"✅ Loaded PyTorch model: {model_path}")
        print(
            f"   Model dimensions: {self.model_height}×{self.model_width}, {self.n_classes} classes"
        )

    def load_model(self, model_path: str):
        """Load a PyTorch model with format wrapper"""
        try:
            # Load with weights_only=False for complex models (trusted source)
            checkpoint = torch.load(
                model_path, map_location=self.device, weights_only=False
            )

            if isinstance(checkpoint, dict) and "model" in checkpoint:
                # Checkpoint format with metadata
                base_model = checkpoint["model"]
                model_info = checkpoint.get("model_info", {})
            else:
                # Direct model format
                base_model = checkpoint
                model_info = {}

            # Wrap the model to handle format conversion
            wrapped_model = TransposeWrapper(base_model)
            wrapped_model.to(self.device)
            wrapped_model.eval()

            # Extract model dimensions from metadata or use defaults
            model_height = model_info.get("model_height", 224)
            model_width = model_info.get("model_width", 448)
            n_classes = model_info.get("output_channels", 2)

            return wrapped_model, model_height, model_width, n_classes

        except Exception as e:
            self.log.error(f"Failed to load {model_path}: {e}")
            raise

    def preprocess_image(self, img: np.ndarray) -> np.ndarray:
        """Preprocess image for model input"""
        # Normalize to [0, 1]
        img_norm = img.astype(np.float32) / 255.0
        return img_norm

    def predict_single_patch(self, patch: np.ndarray) -> np.ndarray:
        """Predict on a single patch"""
        # Convert to tensor: HWC -> CHW -> NCHW
        # patch is (224, 448, 3) -> tensor (1, 3, 224, 448)
        patch_tensor = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0)
        patch_tensor = patch_tensor.to(self.device)

        with torch.no_grad():
            output = self.model(patch_tensor)

            # Output is now in NCHW format [1, 2, 224, 448]
            # Get class predictions
            predictions = torch.argmax(output, dim=1)[
                0
            ]  # Remove batch dimension -> [224, 448]
            predictions_numpy = predictions.cpu().numpy()

            # Invert the predictions (0->1, 1->0) then convert to pixel values (0->255, 1->0)
            predictions_numpy = (1 - predictions_numpy) * 255

        return predictions_numpy

    def predict(
        self, img: np.ndarray, use_patches: bool, n_batch_inference: int = 5
    ) -> np.ndarray:
        """
        Main prediction method with the same interface as original
        """
        img_org_h, img_org_w = img.shape[:2]

        # ===== EXACT PADDING LOGIC FROM ORIGINAL =====
        if img.shape[0] < self.model_height and img.shape[1] >= self.model_width:
            img_padded = np.zeros((self.model_height, img.shape[1], img.shape[2]))
            index_start_h = int(abs(img.shape[0] - self.model_height) / 2.0)
            index_start_w = 0
            img_padded[index_start_h : index_start_h + img.shape[0], :, :] = img[
                :, :, :
            ]

        elif img.shape[0] >= self.model_height and img.shape[1] < self.model_width:
            img_padded = np.zeros((img.shape[0], self.model_width, img.shape[2]))
            index_start_h = 0
            index_start_w = int(abs(img.shape[1] - self.model_width) / 2.0)
            img_padded[:, index_start_w : index_start_w + img.shape[1], :] = img[
                :, :, :
            ]

        elif img.shape[0] < self.model_height and img.shape[1] < self.model_width:
            img_padded = np.zeros((self.model_height, self.model_width, img.shape[2]))
            index_start_h = int(abs(img.shape[0] - self.model_height) / 2.0)
            index_start_w = int(abs(img.shape[1] - self.model_width) / 2.0)
            img_padded[
                index_start_h : index_start_h + img.shape[0],
                index_start_w : index_start_w + img.shape[1],
                :,
            ] = img[:, :, :]

        else:
            index_start_h = 0
            index_start_w = 0
            img_padded = np.copy(img)

        img = np.copy(img_padded)

        if use_patches:
            return self._predict_patches(
                img,
                index_start_h,
                index_start_w,
                img_org_h,
                img_org_w,
                n_batch_inference,
            )
        else:
            return self._predict_full_image(img, img_org_h, img_org_w)

    def _predict_patches(
        self, img, index_start_h, index_start_w, img_org_h, img_org_w, n_batch_inference
    ):
        """Patch-based prediction with exact original logic"""

        margin = int(0.1 * self.model_width)
        width_mid = self.model_width - 2 * margin
        height_mid = self.model_height - 2 * margin

        img = self.preprocess_image(img)
        img_h, img_w = img.shape[:2]

        prediction_true = np.zeros((img_h, img_w, 3))

        nxf = img_w / float(width_mid)
        nyf = img_h / float(height_mid)
        nxf = int(nxf) + 1 if nxf > int(nxf) else int(nxf)
        nyf = int(nyf) + 1 if nyf > int(nyf) else int(nyf)

        # Process patches
        for i in range(nxf):
            for j in range(nyf):
                # Calculate patch coordinates (exact original logic)
                if i == 0:
                    index_x_d = i * width_mid
                    index_x_u = index_x_d + self.model_width
                else:
                    index_x_d = i * width_mid
                    index_x_u = index_x_d + self.model_width

                if j == 0:
                    index_y_d = j * height_mid
                    index_y_u = index_y_d + self.model_height
                else:
                    index_y_d = j * height_mid
                    index_y_u = index_y_d + self.model_height

                if index_x_u > img_w:
                    index_x_u = img_w
                    index_x_d = img_w - self.model_width
                if index_y_u > img_h:
                    index_y_u = img_h
                    index_y_d = img_h - self.model_height

                # Extract and process patch
                patch = img[index_y_d:index_y_u, index_x_d:index_x_u, :]
                seg_in = self.predict_single_patch(patch)
                seg_color = np.repeat(seg_in[:, :, np.newaxis], 3, axis=2)

                # Apply margin logic (exact copy from original)
                if i == 0 and j == 0:
                    seg_color = seg_color[
                        0 : seg_color.shape[0] - margin,
                        0 : seg_color.shape[1] - margin,
                        :,
                    ]
                    prediction_true[
                        index_y_d + 0 : index_y_u - margin,
                        index_x_d + 0 : index_x_u - margin,
                        :,
                    ] = seg_color
                elif i == nxf - 1 and j == nyf - 1:
                    seg_color = seg_color[
                        margin : seg_color.shape[0], margin : seg_color.shape[1], :
                    ]
                    prediction_true[
                        index_y_d + margin : index_y_u,
                        index_x_d + margin : index_x_u,
                        :,
                    ] = seg_color
                elif i == 0 and j == nyf - 1:
                    seg_color = seg_color[
                        margin : seg_color.shape[0], 0 : seg_color.shape[1] - margin, :
                    ]
                    prediction_true[
                        index_y_d + margin : index_y_u,
                        index_x_d + 0 : index_x_u - margin,
                        :,
                    ] = seg_color
                elif i == nxf - 1 and j == 0:
                    seg_color = seg_color[
                        0 : seg_color.shape[0] - margin, margin : seg_color.shape[1], :
                    ]
                    prediction_true[
                        index_y_d + 0 : index_y_u - margin,
                        index_x_d + margin : index_x_u,
                        :,
                    ] = seg_color
                elif i == 0 and j != 0 and j != nyf - 1:
                    seg_color = seg_color[
                        margin : seg_color.shape[0] - margin,
                        0 : seg_color.shape[1] - margin,
                        :,
                    ]
                    prediction_true[
                        index_y_d + margin : index_y_u - margin,
                        index_x_d + 0 : index_x_u - margin,
                        :,
                    ] = seg_color
                elif i == nxf - 1 and j != 0 and j != nyf - 1:
                    seg_color = seg_color[
                        margin : seg_color.shape[0] - margin,
                        margin : seg_color.shape[1],
                        :,
                    ]
                    prediction_true[
                        index_y_d + margin : index_y_u - margin,
                        index_x_d + margin : index_x_u,
                        :,
                    ] = seg_color
                elif i != 0 and i != nxf - 1 and j == 0:
                    seg_color = seg_color[
                        0 : seg_color.shape[0] - margin,
                        margin : seg_color.shape[1] - margin,
                        :,
                    ]
                    prediction_true[
                        index_y_d + 0 : index_y_u - margin,
                        index_x_d + margin : index_x_u - margin,
                        :,
                    ] = seg_color
                elif i != 0 and i != nxf - 1 and j == nyf - 1:
                    seg_color = seg_color[
                        margin : seg_color.shape[0],
                        margin : seg_color.shape[1] - margin,
                        :,
                    ]
                    prediction_true[
                        index_y_d + margin : index_y_u,
                        index_x_d + margin : index_x_u - margin,
                        :,
                    ] = seg_color
                else:
                    seg_color = seg_color[
                        margin : seg_color.shape[0] - margin,
                        margin : seg_color.shape[1] - margin,
                        :,
                    ]
                    prediction_true[
                        index_y_d + margin : index_y_u - margin,
                        index_x_d + margin : index_x_u - margin,
                        :,
                    ] = seg_color

        # Crop back to original size
        prediction_true = prediction_true[
            index_start_h : index_start_h + img_org_h,
            index_start_w : index_start_w + img_org_w,
            :,
        ]
        return prediction_true[:, :, 0].astype(np.uint8)

    def _predict_full_image(self, img, img_org_h, img_org_w):
        """Full image prediction (resize approach)"""
        img = self.preprocess_image(img)

        # Resize to model input size
        img_resized = cv2.resize(
            img, (self.model_width, self.model_height), interpolation=cv2.INTER_NEAREST
        )

        # Predict
        prediction = self.predict_single_patch(img_resized)

        # Convert to 3-channel and resize back
        seg_color = np.repeat(prediction[:, :, np.newaxis], 3, axis=2)
        prediction_true = cv2.resize(
            seg_color, (img_org_w, img_org_h), interpolation=cv2.INTER_NEAREST
        )

        return prediction_true[:, :, 0].astype(np.uint8)

    def run(
        self,
        image: Optional[np.ndarray] = None,
        image_path: Optional[str] = None,
        save: Optional[str] = None,
        use_patches: bool = False,
        dir_in: Optional[str] = None,
        dir_out: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """
        Main inference method - same interface as original SbbBinarizer
        """
        if not dir_in:
            # Single image processing
            if (image is not None and image_path is not None) or (
                image is None and image_path is None
            ):
                raise ValueError("Must pass either a opencv2 image or an image_path")

            if image_path is not None:
                image = cv2.imread(image_path)
                if image is None:
                    raise ValueError(f"Could not load image: {image_path}")

            if image is None:
                raise ValueError("Image is None - cannot proceed with prediction")

            # Single model prediction (unlike original which ensembles multiple models)
            self.log.info(f"Predicting with PyTorch model")
            res = self.predict(image, use_patches)

            # Post-processing (exact original logic)
            img_fin = np.zeros((res.shape[0], res.shape[1], 3))
            res = res.astype(np.float32)
            res[res == 0] = 2
            res = res - 1
            res = res * 255
            img_fin[:, :, 0] = res
            img_fin[:, :, 1] = res
            img_fin[:, :, 2] = res

            img_fin = img_fin.astype(np.uint8)
            img_fin = (res == 0) * 255
            img_last = img_fin

            # Final post-processing
            kernel = np.ones((5, 5), np.uint8)
            img_last[img_last > 0] = 255
            img_last = (img_last == 0) * 255
            img_last = img_last.astype(np.uint8)

            if save:
                cv2.imwrite(save, img_last)

            return img_last

        else:
            # Directory processing
            if not dir_out:
                raise ValueError("dir_out must be specified when dir_in is provided")

            os.makedirs(dir_out, exist_ok=True)
            ls_imgs = os.listdir(dir_in)

            for image_name in ls_imgs:
                if not any(
                    image_name.lower().endswith(ext)
                    for ext in [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]
                ):
                    continue

                image_stem = os.path.splitext(image_name)[0]
                print(f"Processing {image_name}...")

                image = cv2.imread(os.path.join(dir_in, image_name))
                if image is None:
                    continue

                result = self.run(image=image, use_patches=use_patches)
                if result is not None:
                    cv2.imwrite(os.path.join(dir_out, f"{image_stem}.png"), result)

            return None
