import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Optional, Union, List
from segmentation_models_pytorch.encoders import get_encoder
from segmentation_models_pytorch.base import modules as md
from segmentation_models_pytorch.base import (
    SegmentationModel,
    ClassificationHead,)

class SegFormerDecoder(nn.Module):
    def __init__(self, embed_dims, num_classes):
        super(SegFormerDecoder, self).__init__()
        # 1x1 convolutions to align channels of each feature map
        self.conv1x1_layers = nn.ModuleList([
            nn.Conv2d(embed_dim, embed_dims[0], kernel_size=1) for embed_dim in embed_dims
        ])
        
        # Final convolution to produce the segmentation map
        self.final_conv = nn.Conv2d(embed_dims[0] * len(embed_dims), num_classes, kernel_size=1)
        self.norm = nn.LayerNorm(embed_dims[0])  # Apply LayerNorm to stabilize learning

    def forward(self, features):
        # We use features[2:] as features[0] and features[1] are not useful based on the provided shapes
        features = features[2:]
        
        # Upsample to the size of the highest-resolution feature map (128x128 in this case)
        target_size = features[0].shape[-2:]
        upsampled_features = []

        for i, feature in enumerate(features):
            # Upsample the current feature map to the target size
            upsampled = F.interpolate(feature, size=target_size, mode='bilinear', align_corners=False)
            # Apply 1x1 convolution and normalization
            upsampled = self.conv1x1_layers[i](upsampled)
            # Apply LayerNorm
            B, C, H, W = upsampled.shape
            upsampled = upsampled.view(B, C, -1).transpose(1, 2)  # Reshape to (B, H*W, C)
            upsampled = self.norm(upsampled)
            upsampled = upsampled.transpose(1, 2).view(B, C, H, W)  # Reshape back to (B, C, H, W)
            upsampled_features.append(upsampled)
        
        # Concatenate all upsampled features along the channel dimension
        fused_features = torch.cat(upsampled_features, dim=1)
        
        # Produce the final segmentation map
        output = self.final_conv(fused_features)

        # Upsample the final output to match the input image size (e.g., 512x512)
        input_size = (512, 512)  # Assuming the input image size is known
        output = F.interpolate(output, size=input_size, mode='bilinear', align_corners=False)

        return output

class MySegFormer(SegmentationModel):
    def __init__(
        self,
        encoder_name: str = "mit_b0",
        encoder_depth: int = 5,
        encoder_weights: Optional[str] = "imagenet",
        decoder_channels: List[int] = (256, 128, 64, 32, 16),
        in_channels: int = 3,
        classes: int = 1,
        activation: Optional[Union[str, callable]] = None,
        aux_params: Optional[dict] = None,
    ):
        super().__init__()

        # Initialize the encoder
        self.encoder = get_encoder(
            encoder_name,
            in_channels=in_channels,
            depth=encoder_depth,
            weights=encoder_weights,
        )

        # Get the output channels of the encoder's feature maps for use in the decoder
        embed_dims = self.encoder.out_channels[2:]  # Use outputs from index 2 to 5
        
        # Initialize the SegFormerDecoder
        self.decoder = SegFormerDecoder(
            embed_dims=embed_dims, 
            num_classes=classes
        )

        # Add a simple segmentation head to match the base class expectations
        self.segmentation_head = md.Conv2dReLU(
            in_channels=classes,  # Output channels of the decoder
            out_channels=classes,  # Number of classes
            kernel_size=3,
            padding=1,
            use_norm = "batchnorm",
        )

        # Set up the auxiliary classification head if needed
        if aux_params is not None:
            self.classification_head = ClassificationHead(
                in_channels=self.encoder.out_channels[-1], **aux_params
            )
        else:
            self.classification_head = None

        self.name = f"segformer-{encoder_name}"
        self.initialize()

    def forward(self, x):
        # Pass the input through the encoder to get feature maps
        features = self.encoder(x)

        # Pass the encoder's features through the decoder to get the segmentation map
        output = self.decoder(features)

        # Apply the segmentation head
        output = self.segmentation_head(output)

        # If there's a classification head (auxiliary task), compute the auxiliary output
        if self.classification_head is not None:
            aux_output = self.classification_head(features[-1])
            return output, aux_output
        
        return output