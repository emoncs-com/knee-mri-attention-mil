# gradcam.py - Grad-CAM through the full pipeline (frozen ResNet-18 layer4 -> MIL attention -> task logit)
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision


class R18Body(nn.Module):
    def __init__(self):
        super().__init__(); m = torchvision.models.resnet18(weights='IMAGENET1K_V1')
        self.body = nn.Sequential(*list(m.children())[:-2]).eval()

    @torch.no_grad()
    def forward(self, x, bs=64):
        out = []
        for i in range(0, len(x), bs):
            with torch.autocast('cuda', dtype=torch.float16):
                out.append(self.body(x[i:i + bs].cuda()).float())
        return torch.cat(out)                     # (S,512,7,7)


def gradcam_volume(body, mil, x, plane, t):
    """x: (S,3,224,224) network input for one volume. Returns cam (S,7,7) >= 0, attention (S,), probability."""
    A = body(x).requires_grad_(True); f = A.mean((2, 3))
    S = len(f); mask = torch.ones(1, S, dtype=torch.bool, device=f.device)
    mil.eval(); lo, att = mil({plane: f[None]}, {plane: mask})
    mil.zero_grad(); lo[0, t].backward()
    w = A.grad.mean((2, 3), keepdim=True)
    cam = F.relu((w * A).sum(1)).detach()
    a = att[plane][0, t].detach() if att[plane] is not None else torch.full((S,), 1 / S, device=f.device)
    return cam, a, torch.sigmoid(lo[0, t]).item()


def upsample(cam, size=320):
    return F.interpolate(cam[:, None], size=(size, size), mode='bilinear', align_corners=False)[:, 0]


def box_mask(bxs, size=320, flip=False):
    m = np.zeros((size, size), bool)
    for _, b in bxs.iterrows():
        x0, y0, w, h = int(b.x), int(b.y), int(b.width), int(b.height)
        if flip: y0 = size - y0 - h
        m[max(y0, 0):y0 + h, max(x0, 0):x0 + w] = True
    return m


def pointing(cam2d, bm):
    """Pointing game hit, fraction of CAM energy inside the boxes, and chance level (box area fraction)."""
    y, x = np.unravel_index(np.argmax(cam2d), cam2d.shape)
    e = cam2d.sum()
    return bool(bm[y, x]), float(cam2d[bm].sum() / e) if e > 0 else np.nan, float(bm.mean())
