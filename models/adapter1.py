"""Direct attention/bottleneck Adapter1 blocks, without alternative routes."""
import torch
from torch import nn

class Adapter1(nn.Module):
    def __init__(self, width, bottleneck=64, heads=4):
        super().__init__()
        self.mha_adapter = nn.MultiheadAttention(width, heads, dropout=0.1, batch_first=True)
        self.down_proj = nn.Linear(width, bottleneck)
        self.up_proj = nn.Linear(bottleneck, width)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.activation = nn.GELU()
        with torch.no_grad():
            for layer in (self.down_proj, self.up_proj, self.mha_adapter.out_proj):
                layer.weight.zero_()
                layer.bias.zero_()
            self.mha_adapter.in_proj_weight.zero_()
            self.mha_adapter.in_proj_bias.zero_()

    def forward(self, tokens):
        normalized = self.norm1(tokens)
        attention = self.mha_adapter(normalized, normalized, normalized)[0]
        attended = tokens + attention
        bottleneck = self.up_proj(self.activation(self.down_proj(self.norm2(attended))))
        return attended + bottleneck

class ChannelScale(nn.Module):
    def __init__(self, width, initial):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((width,), float(initial)))
    def forward(self, value):
        return value * self.gamma

class DirectTextBlock(nn.Module):
    """Self-attention block exposing only the paper's text_type=2 route."""
    def __init__(self, width, attention_heads, bottleneck=64, adapter_heads=4,
                 mlp_ratio=4.0, scale_initial=None):
        super().__init__()
        from collections import OrderedDict
        self.attn = nn.MultiheadAttention(width, attention_heads, batch_first=True)
        self.ln_1 = nn.LayerNorm(width)
        self.ln_2 = nn.LayerNorm(width)
        self.ls_1 = nn.Identity() if scale_initial is None else ChannelScale(width, scale_initial)
        self.ls_2 = nn.Identity() if scale_initial is None else ChannelScale(width, scale_initial)
        self.mlp = nn.Sequential(OrderedDict([
            ('c_fc', nn.Linear(width, int(width * mlp_ratio))),
            ('gelu', nn.GELU()),
            ('c_proj', nn.Linear(int(width * mlp_ratio), width)),
        ]))
        self.adapter1 = Adapter1(width, bottleneck, adapter_heads)

    def forward(self, tokens, text_type=2, attention_mask=None):
        if text_type != 2:
            raise ValueError('This block supports text_type=2 only')
        normalized = self.ln_1(tokens)
        attended = tokens + self.ls_1(self.attn(
            normalized, normalized, normalized, need_weights=False,
            attn_mask=attention_mask)[0])
        feedforward = self.mlp(self.ln_2(attended))
        return self.adapter1(attended) + self.ls_2(feedforward)
