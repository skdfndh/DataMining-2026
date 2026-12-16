"""Read images directly from course archives. Labels are handled by the evaluators."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

from common import DATA


def backbone():
    weights = ResNet18_Weights.IMAGENET1K_V1
    # An offline copy is optional. Otherwise torchvision uses its own cache.
    path = DATA / 'weights' / Path(weights.url).name
    if path.exists():
        if not hashlib.sha256(path.read_bytes()).hexdigest().startswith('f37072fd'):
            raise ValueError(f'Invalid ResNet-18 weights: {path}')
        model = resnet18(weights=None)
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    else:
        model = resnet18(weights=weights)
    return model.eval().requires_grad_(False)


def image_names(archive: ZipFile, folder: str):
    return sorted(name for name in archive.namelist()
                  if name.endswith('.png') and name.rpartition('/')[0] == folder)


def batches(archive, names, size, batch_size=16):
    transform = Compose([
        Resize((size, size), antialias=True),
        ToTensor(),
        Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    for start in range(0, len(names), batch_size):
        images = []
        for name in names[start:start + batch_size]:
            with archive.open(name) as stream, Image.open(stream) as image:
                images.append(transform(image.convert('RGB')))
        yield torch.stack(images)


def save_metrics(folder, metrics):
    folder.mkdir(exist_ok=True, parents=True)
    content = json.dumps(metrics, indent=2, allow_nan=False)
    (folder / 'metrics.json').write_text(content + '\n', encoding='utf-8')
    print(content)
