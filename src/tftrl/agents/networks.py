"""공용 신경망 부품: MLP와 행동 마스크 적용."""
import torch
from torch import nn

MASK_VALUE = -1e9


class MLP(nn.Sequential):
    """Linear-ReLU 은닉층들 뒤에 선형 출력층 (출력에는 활성화 없음)."""

    def __init__(self, in_dim: int, out_dim: int, hidden: tuple[int, ...] = (256, 256)):
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, out_dim))
        super().__init__(*layers)


def masked_logits(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """무효 행동(mask=False)의 값을 큰 음수로 바꾼다. softmax 확률 0, argmax 제외."""
    return x.masked_fill(~mask, MASK_VALUE)
