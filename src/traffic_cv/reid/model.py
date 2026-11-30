from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ConvBNAct(nn.Sequential):
    def __init__(
        self,
        cin: int,
        cout: int,
        k: int = 3,
        s: int = 1,
        groups: int = 1,
        dilation: int = 1,
        act: bool = True,
    ) -> None:
        pad = dilation * (k - 1) // 2
        super().__init__(
            nn.Conv2d(cin, cout, k, s, pad, dilation=dilation, groups=groups, bias=False),
            nn.BatchNorm2d(cout),
            nn.SiLU(inplace=True) if act else nn.Identity(),
        )


class SqueezeExcite(nn.Module):
    def __init__(self, c: int, r: int = 4) -> None:
        super().__init__()
        self.fc1 = nn.Conv2d(c, max(c // r, 8), 1)
        self.fc2 = nn.Conv2d(max(c // r, 8), c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = F.adaptive_avg_pool2d(x, 1)
        return x * torch.sigmoid(self.fc2(F.silu(self.fc1(s))))


class MultiScaleBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1, expand: int = 2) -> None:
        super().__init__()
        mid = cout * expand
        self.expand = ConvBNAct(cin, mid, 1)
        self.local = ConvBNAct(mid, mid, 3, stride, groups=mid)
        self.wide = ConvBNAct(mid, mid, 3, stride, groups=mid, dilation=2)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(mid, max(mid // 4, 8), 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(mid // 4, 8), 2 * mid, 1),
        )
        self.se = SqueezeExcite(mid)
        self.project = ConvBNAct(mid, cout, 1, act=False)
        self.shortcut = (
            nn.Identity()
            if stride == 1 and cin == cout
            else nn.Sequential(
                nn.AvgPool2d(stride, stride) if stride > 1 else nn.Identity(),
                ConvBNAct(cin, cout, 1, act=False),
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.expand(x)
        a, b = self.local(h), self.wide(h)
        w = self.gate(a + b).unflatten(1, (2, -1)).softmax(dim=1)
        h = self.se(a * w[:, 0] + b * w[:, 1])
        return F.silu(self.project(h) + self.shortcut(x))


class GeM(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.tensor(p))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(min=self.eps).pow(self.p)
        return F.adaptive_avg_pool2d(x, 1).flatten(1).pow(1.0 / self.p)


class ReIDNet(nn.Module):
    def __init__(
        self,
        num_ids: int,
        num_classes: int = 4,
        widths: tuple[int, ...] = (32, 64, 128, 256),
        depths: tuple[int, ...] = (1, 2, 2, 2),
        feat_dim: int = 512,
        emb_dim: int = 128,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(ConvBNAct(3, widths[0], 3, 2), ConvBNAct(widths[0], widths[0]))
        stages, cin = [], widths[0]
        for i, (c, d) in enumerate(zip(widths, depths, strict=True)):
            blocks = [MultiScaleBlock(cin, c, stride=1 if i == 0 else 2)]
            blocks += [MultiScaleBlock(c, c) for _ in range(d - 1)]
            stages.append(nn.Sequential(*blocks))
            cin = c
        self.stages = nn.Sequential(*stages)
        self.head = ConvBNAct(cin, feat_dim, 1)
        self.pool = GeM()
        self.embed = nn.Linear(feat_dim, emb_dim, bias=False)
        self.bnneck = nn.BatchNorm1d(emb_dim)
        self.bnneck.bias.requires_grad_(False)
        self.id_head = nn.Linear(emb_dim, num_ids, bias=False)
        self.cls_head = nn.Sequential(nn.Dropout(0.2), nn.Linear(feat_dim, num_classes))
        self._init()

    def _init(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d | nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.head(self.stages(self.stem(x))))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        f = self.features(x)
        e = self.embed(f)
        n = self.bnneck(e)
        out = {"embedding": F.normalize(n, dim=1), "cls_logits": self.cls_head(f)}
        if self.training:
            out["triplet_feat"] = e
            out["id_logits"] = self.id_head(n)
        return out


class ReIDExport(nn.Module):
    def __init__(self, net: ReIDNet, mean: tuple[float, ...], std: tuple[float, ...]) -> None:
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1) * 255.0)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1) * 255.0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net((x - self.mean) / self.std)
        return out["embedding"], out["cls_logits"].softmax(dim=1)


def build_model(num_ids: int, cfg: dict) -> ReIDNet:
    return ReIDNet(
        num_ids=num_ids,
        num_classes=cfg.get("num_classes", 4),
        widths=tuple(cfg.get("widths", (32, 64, 128, 256))),
        depths=tuple(cfg.get("depths", (1, 2, 2, 2))),
        feat_dim=cfg.get("feat_dim", 512),
        emb_dim=cfg.get("emb_dim", 128),
    )
