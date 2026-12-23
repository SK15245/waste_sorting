"""DINOv2 ViT-B/14 descriptors and the existing EfficientNet reference for ML10."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms

from waste_cnn import NORMALIZE

REVISION = 'f9e44c814b77203eaa57a6bdbbd535f21ede1415'
SIZE = 336
DINO_INPUT = transforms.Compose([transforms.Resize((SIZE,SIZE),interpolation=transforms.InterpolationMode.BICUBIC),
                                 transforms.ToTensor(), NORMALIZE])


def encoder(root, device, *, download=False):
    from transformers import Dinov2Model
    folder = Path(root)/'.cache/dinov2-base'
    if download and not (folder/'model.safetensors').is_file():
        from huggingface_hub import snapshot_download
        snapshot_download('facebook/dinov2-base',revision=REVISION,
                          allow_patterns=['config.json','model.safetensors'],local_dir=folder)
    return Dinov2Model.from_pretrained(folder,local_files_only=True).eval().to(device)


def crop_view(image):
    x,y = image.size
    dx,dy = round(x*.09),round(y*.09)
    return ImageOps.mirror(image.crop((dx,dy,x-dx,y-dy)))


def descriptor(net, pixels):
    tokens = net(pixel_values=pixels).last_hidden_state
    return torch.cat((tokens[:,0],tokens[:,1:].mean(1)),dim=1)
