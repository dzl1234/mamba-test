# mamba_core.py - 极简 Mamba 核心（纯 PyTorch，无依赖）
import torch
import torch.nn as nn
import torch.nn.functional as F

class MambaBlock(nn.Module):
    def __init__(self, d_model=256, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = expand * d_model  # 512

        # 投影层
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv, groups=self.d_inner, padding=d_conv-1)
        self.x_proj = nn.Linear(self.d_inner, self.d_inner, bias=False)  # 保持 512
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)

        # 状态参数
        A = torch.arange(1, d_state + 1).repeat(self.d_inner, 1)  # (512, 16)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        # x: (B, L, D)
        B, L, D = x.shape
        xz = self.in_proj(x)  # (B, L, 2 * 512)
        x, z = xz.chunk(2, dim=-1)

        x = x.transpose(1, 2)  # (B, 512, L)
        x = self.conv1d(x)[..., :L]  # (B, 512, L)
        x = x.transpose(1, 2)  # (B, L, 512)

        x = F.silu(x)
        y = self.ssm(x)

        y = y * F.silu(z)
        return self.out_proj(y)

    def ssm(self, x):
        A = -torch.exp(self.A_log.float())   # (512, 16)
        D = self.D.float()                   # (512,)
        delta = F.softplus(self.dt_proj(x))  # (B, L, 512)
        B_param = self.x_proj(x)             # (B, L, 512)

        y = self.selective_scan(x, delta, A, B_param, D)
        return y

    def selective_scan(self, x, delta, A, B_param, D):
        """
        x:        (B, L, 512)
        delta:    (B, L, 512)
        A:        (512, 16)
        B_param:  (B, L, 512)
        D:        (512,)
        """
        batch, L, E = x.shape
        N = A.shape[-1]

        deltaA = torch.exp(delta.unsqueeze(-1) * A)  # (B, L, 512, 16)
        deltaB = delta.unsqueeze(-1) * B_param.unsqueeze(-1)  # (B, L, 512, 1)

        h = torch.zeros(batch, E, N, device=x.device)  # (B, 512, 16)
        y = torch.zeros_like(x)

        for t in range(L):
            x_t = x[:, t:t+1].transpose(1, 2)  # (B, 512, 1)
            h = deltaA[:, t] * h + deltaB[:, t] * x_t  # (B, 512, 16)
            y[:, t] = (h * B_param[:, t].unsqueeze(-1)).sum(-1)

        return y + x * D

class MambaModel(nn.Module):
    def __init__(self, vocab_size=32000, d_model=256, n_layer=4):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([MambaBlock(d_model) for _ in range(n_layer)])
        self.norm = nn.RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids):
        x = self.embed(input_ids)
        for layer in self.layers:
            x = x + layer(x)
        x = self.norm(x)
        return self.head(x)
