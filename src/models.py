"""Mel-spectrogram SED model.

Raw waveform -> log-mel (on GPU) -> SpecAugment (train) -> timm backbone ->
attention pooling head -> per-class clipwise probabilities.

The attention head (AttBlockV2) follows the SED design used by past BirdCLEF
winners: it weights time frames before pooling, which is well suited to sparse
calls inside a 5 s window.
"""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torchaudio


class AttBlockV2(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.att = nn.Conv1d(in_features, out_features, 1, bias=True)
        self.cla = nn.Conv1d(in_features, out_features, 1, bias=True)

    def forward(self, x):  # x: (B, C, T)
        norm_att = torch.softmax(torch.tanh(self.att(x)), dim=-1)
        cla = torch.sigmoid(self.cla(x))
        clipwise = torch.sum(norm_att * cla, dim=2)  # (B, n_classes)
        return clipwise, cla


class SEDModel(nn.Module):
    def __init__(
        self,
        backbone: str = "tf_efficientnet_b0_ns",
        n_classes: int = 234,
        pretrained: bool = True,
        sr: int = 32_000,
        n_fft: int = 2048,
        hop_length: int = 512,
        n_mels: int = 128,
        f_min: int = 20,
        f_max: int = 16_000,
        top_db: float = 80.0,
        spec_aug: bool = True,
    ):
        super().__init__()
        self.spec_aug = spec_aug
        self.melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels,
            f_min=f_min, f_max=f_max, power=2.0,
        )
        self.to_db = torchaudio.transforms.AmplitudeToDB(top_db=top_db)
        self.freq_mask = torchaudio.transforms.FrequencyMasking(n_mels // 8)
        self.time_mask = torchaudio.transforms.TimeMasking(20)
        self.bn0 = nn.BatchNorm2d(n_mels)

        self.encoder = timm.create_model(
            backbone, pretrained=pretrained, in_chans=1, num_classes=0, global_pool=""
        )
        enc_dim = self.encoder.num_features
        self.fc1 = nn.Linear(enc_dim, enc_dim, bias=True)
        self.att_block = AttBlockV2(enc_dim, n_classes)

    def _logmel(self, wave):  # wave: (B, T)
        # Feature extraction must run in fp32: mel / log / per-sample normalize
        # are numerically unsafe under fp16 autocast (quiet crops -> tiny std ->
        # NaN/Inf -> CUDA BCE assert). Force fp32 and scrub any non-finite values.
        with torch.amp.autocast("cuda", enabled=False):
            wave = wave.float()
            x = self.to_db(self.melspec(wave))      # (B, n_mels, frames)
            mean = x.mean(dim=(1, 2), keepdim=True)
            std = x.std(dim=(1, 2), keepdim=True)
            x = (x - mean) / (std + 1e-5)
            x = torch.nan_to_num(x)
        return x

    def forward(self, wave):
        x = self._logmel(wave).unsqueeze(1)         # (B, 1, mel, frames)
        # BatchNorm over the mel-frequency axis (channels-as-freq trick)
        x = x.transpose(1, 2)                        # (B, mel, 1, frames)
        x = self.bn0(x)
        x = x.transpose(1, 2)                        # (B, 1, mel, frames)

        if self.training and self.spec_aug:
            x = self.time_mask(self.freq_mask(x))

        x = self.encoder(x)                          # (B, C, F', T')
        x = x.mean(dim=2)                            # pool freq -> (B, C, T')
        x = self.fc1(x.transpose(1, 2)).transpose(1, 2)
        x = torch.relu(x)
        clipwise, _ = self.att_block(x)              # (B, n_classes), probabilities
        return clipwise


def bce_loss(pred_prob, target, eps: float = 1e-6):
    """Clipwise output is already a probability -> stable BCE.

    Must be called OUTSIDE an autocast region (binary_cross_entropy on
    probabilities is disallowed under autocast); we force fp32 here.
    """
    p = pred_prob.float().clamp(eps, 1.0 - eps)
    return nn.functional.binary_cross_entropy(p, target.float())
