# camlib.py - multi-layer CAM family (Grad-CAM, Grad-CAM++, HiResCAM, LayerCAM) through the MIL pipeline
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
from mil import KneeMIL
PLANES = ['axial', 'coronal', 'sagittal']


class E2E(nn.Module):
    """Same structure as train_e2e.py (so the NB05 state dicts load strictly)."""
    def __init__(s, kind='gated', T=3):
        super().__init__()
        bb = torchvision.models.resnet18(weights=None); bb.fc = nn.Identity(); s.bb = bb
        s.frozen = nn.ModuleList([bb.conv1, bb.bn1, bb.layer1, bb.layer2])
        s.mil = KneeMIL(512, PLANES, kind, T)


def frozen_r18():
    bb = torchvision.models.resnet18(weights='IMAGENET1K_V1'); bb.fc = nn.Identity(); return bb


def hooked_forward(bb, x):
    """ResNet forward that keeps layer2/3/4 activations with gradients. x (S,3,224,224)."""
    acts = {}
    h = bb.maxpool(bb.relu(bb.bn1(bb.conv1(x))))
    h = bb.layer1(h); h = bb.layer2(h); h.retain_grad(); acts['L2'] = h
    h = bb.layer3(h); h.retain_grad(); acts['L3'] = h
    h = bb.layer4(h); h.retain_grad(); acts['L4'] = h
    return torch.flatten(bb.avgpool(h), 1), acts


def coronal_logit(mil, f, t, full_head):
    """Task-t logit and task-t slice attention using the coronal plane only.
    full_head=True: 3-plane MRNet head, other planes' embeddings set to zero."""
    S = f.shape[0]; m = torch.ones(1, S, dtype=torch.bool, device=f.device)
    E, A = mil.agg['coronal'](f[None], m)                    # (1,3,h), (1,3,S)
    e = E[:, t]
    if full_head:
        z = torch.zeros_like(e); e = torch.cat([z, e, z], -1)
    return mil.heads[t](e)[0, 0], A[0, t]


def cams_from(acts):
    """All CAM variants per layer from activations A and gradients g. Returns name -> (S,h,w) >= 0."""
    out = {}
    for L, A in acts.items():
        g = A.grad; A = A.detach()
        w = g.mean((2, 3), keepdim=True)
        out[f'Grad-CAM {L}'] = F.relu((w * A).sum(1))
        g2, g3 = g ** 2, g ** 3
        alpha = g2 / (2 * g2 + A.sum((2, 3), keepdim=True) * g3 + 1e-7)
        wpp = (alpha * F.relu(g)).sum((2, 3), keepdim=True)
        out[f'Grad-CAM++ {L}'] = F.relu((wpp * A).sum(1))
        out[f'HiResCAM {L}'] = F.relu((g * A).sum(1))
        out[f'LayerCAM {L}'] = (F.relu(g) * A).sum(1)
    return out


def up_norm(cam, size=320):
    c = F.interpolate(cam[:, None].float(), size=(size, size), mode='bilinear', align_corners=False)[:, 0]
    mx = c.flatten(1).max(1).values.clamp(min=1e-12)
    return c / mx[:, None, None]


def box_masks(bxs, size=320, flip=True, tol=0):
    m = np.zeros((size, size), bool)
    for _, b in bxs.iterrows():
        x0, y0, w, h = int(b.x), int(b.y), int(b.width), int(b.height)
        if flip: y0 = size - y0 - h
        m[max(y0 - tol, 0):y0 + h + tol, max(x0 - tol, 0):x0 + w + tol] = True
    return m
