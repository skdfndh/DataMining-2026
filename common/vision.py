import io
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from . import SEED

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
PREP = transforms.Compose([transforms.Resize((320, 320)), transforms.ToTensor(),
                           transforms.Normalize([.485, .456, .406], [.229, .224, .225])])


def backbone():
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    return models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).eval().to(DEVICE)


def features(net, z, paths, patches=False):
    batches = []
    for start in range(0, len(paths), 16):
        images = []
        for path in paths[start:start+16]:
            with Image.open(io.BytesIO(z.read(path))) as im:
                images.append(PREP(im.convert('RGB')))
        x = torch.stack(images).to(DEVICE)
        low = net.layer2(net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x))))))
        high = net.layer3(low)
        if patches:
            # 两层感受野不同，平滑后对齐到同一张 20×20 网格。
            a = F.avg_pool2d(low, 3, 2, 1)
            b = F.avg_pool2d(high, 3, 1, 1)
            h = torch.cat([F.normalize(a), F.normalize(b)], dim=1)
            h = h.flatten(2).transpose(1, 2)
        else:
            h = net.avgpool(net.layer4(high)).flatten(1)
        batches.append(F.normalize(h, dim=-1).cpu())
    return torch.cat(batches)
