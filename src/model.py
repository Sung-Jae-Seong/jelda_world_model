"""EDM model for generating the next frame from four frames and four actions."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class Block(nn.Module):
    """Residual block conditioned on actions and noise level."""

    def __init__(self, inputs, outputs, condition):
        super().__init__()
        self.norm1 = nn.GroupNorm(math.gcd(32, inputs), inputs)
        self.norm2 = nn.GroupNorm(math.gcd(32, outputs), outputs)
        self.conv1 = nn.Conv2d(inputs, outputs, 3, padding=1)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1)
        self.condition = nn.Linear(condition, outputs * 2)
        self.skip = (
            nn.Conv2d(inputs, outputs, 1) if inputs != outputs else nn.Identity()
        )

    def forward(self, features, condition):
        """Apply a feature map and condition vector to the residual block."""
        hidden = self.conv1(F.silu(self.norm1(features)))
        scale, shift = self.condition(condition)[:, :, None, None].chunk(2, dim=1)
        hidden = self.conv2(F.silu(self.norm2(hidden) * (1 + scale) + shift))
        return self.skip(features) + hidden


class Denoiser(nn.Module):
    """U-Net that takes a noisy next frame and previous frames.

    context has shape (B, 4, 3, H, W), and actions has shape (B, 4, 5).
    Frames are RGB floats in [-1, 1]; each action is (up, down, left, right, attack).
    Applying the last action to the last context frame produces the next frame.
    """

    def __init__(self, channels, sample_steps):
        super().__init__()
        self.sample_steps = sample_steps
        self.action_embedding = nn.Linear(4 * 5, 256)
        self.noise_embedding = nn.Sequential(
            nn.Linear(64, 256), nn.SiLU(), nn.Linear(256, 256)
        )
        self.input = nn.Conv2d(3 * 5, channels[0], 3, padding=1)
        self.down = nn.ModuleList(
            Block(channels[max(i - 1, 0)], width, 256)
            for i, width in enumerate(channels)
        )
        self.middle = Block(channels[-1], channels[-1] * 2, 256)
        self.attention_norm = nn.LayerNorm(channels[-1] * 2)
        self.attention = nn.MultiheadAttention(channels[-1] * 2, 8, batch_first=True)
        self.up = nn.ModuleList(
            Block(width + deeper, width, 256)
            for width, deeper in zip(channels, (*channels[1:], channels[-1] * 2))
        )
        self.output = nn.Sequential(
            nn.GroupNorm(math.gcd(32, channels[0]), channels[0]),
            nn.SiLU(),
            nn.Conv2d(channels[0], 3, 3, padding=1),
        )

    def forward(self, noisy, noise, context, actions):
        """Predict a denoised estimate of the scaled noisy frame."""
        frequencies = torch.linspace(0, math.log(1000), 32, device=noise.device).exp()
        angles = noise[:, None] * frequencies
        condition = self.noise_embedding(torch.cat((angles.sin(), angles.cos()), 1))
        condition = condition + self.action_embedding(actions.float().flatten(1))
        features = self.input(torch.cat((noisy, context.flatten(1, 2)), 1))
        skips = []
        for block in self.down:
            features = block(features, condition)
            skips.append(features)
            features = F.avg_pool2d(features, 2)
        features = self.middle(features, condition)
        tokens = features.flatten(2).transpose(1, 2)
        normalized = self.attention_norm(tokens)
        tokens = (
            tokens
            + self.attention(normalized, normalized, normalized, need_weights=False)[0]
        )
        features = tokens.transpose(1, 2).reshape_as(features)
        for block, skip in zip(reversed(self.up), reversed(skips)):
            features = F.interpolate(features, size=skip.shape[-2:], mode="nearest")
            features = block(torch.cat((features, skip), 1), condition)
        return self.output(features)

    def denoise(self, noisy, sigma, context, actions):
        """Return the estimated next frame at noise level sigma."""
        sigma = sigma[:, None, None, None]
        total = sigma.square() + 0.5**2
        scale = total.sqrt()
        skip = 0.5**2 / total
        output = sigma * 0.5 / scale
        return skip * noisy + output * self(
            noisy / scale, sigma.flatten().log() / 4, context, actions
        )


def edm_loss(model, context, actions, target):
    """Compute next-frame reconstruction loss with log-normal noise and EDM weighting."""
    sigma = (torch.randn(len(target), device=target.device) * 1.2 + 0.4).exp()
    scale = sigma[:, None, None, None]
    noisy = target + scale * torch.randn_like(target)
    denoised = model.denoise(noisy, sigma, context, actions)
    weight = (scale.square() + 0.5**2) / (scale * 0.5).square()
    return (weight * (denoised - target).square()).mean()


@torch.no_grad()
def sample(model, context, actions):
    """Generate the next frame with an EDM noise schedule and Euler steps."""
    sigmas = torch.linspace(5.0 ** (1 / 7), 0.002 ** (1 / 7), model.sample_steps,
                            device=context.device).pow(7)
    frame = torch.randn_like(context[:, -1]) * sigmas[0]
    with torch.autocast(
        context.device.type, dtype=torch.bfloat16, enabled=context.is_cuda
    ):
        for index, sigma in enumerate(sigmas):
            denoised = model.denoise(frame, sigma.expand(len(frame)), context, actions)
            following = sigmas[index + 1] if index + 1 < len(sigmas) else 0.0
            frame = denoised + (frame - denoised) * following / sigma
    return frame.float().clamp(-1, 1)
