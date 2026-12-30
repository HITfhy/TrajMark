import torch
import torch.nn as nn
import torchaudio
import torchaudio.functional as tf
from typing import Optional, Tuple
import math
import torch.nn.functional as F
import subprocess
import tempfile
import torchaudio.transforms as T
import os
import numpy as np


class Attacker(nn.Module):
    def __init__(self, sr=16000):
        super().__init__()

        self.sr = sr
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    def speed(
            self, waveform: torch.Tensor, orig_freq: int, factor: float, lengths: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:

        source_sample_rate = int(factor * orig_freq)
        target_sample_rate = int(orig_freq)

        gcd = math.gcd(source_sample_rate, target_sample_rate)
        source_sample_rate = source_sample_rate // gcd
        target_sample_rate = target_sample_rate // gcd

        if lengths is None:
            out_lengths = None
        else:
            out_lengths = torch.ceil(lengths * target_sample_rate / source_sample_rate).to(lengths.dtype)

        return torchaudio.functional.resample(waveform, source_sample_rate, target_sample_rate), out_lengths

    def add_noise(
            self, waveform: torch.Tensor, noise: torch.Tensor, snr: torch.Tensor, lengths: Optional[torch.Tensor] = None
    ) -> torch.Tensor:

        device = self.device
        L = waveform.size(-1)

        if L != noise.size(-1):
            raise ValueError(f"Length dimensions of waveform and noise don't match (got {L} and {noise.size(-1)}).")

        if lengths is not None:
            mask = torch.arange(0, L, device=lengths.device).expand(waveform.shape) < lengths.unsqueeze(
                -1
            )
            masked_waveform = waveform * mask
            masked_noise = noise * mask
        else:
            masked_waveform = waveform
            masked_noise = noise

        energy_signal = torch.linalg.vector_norm(masked_waveform, ord=2, dim=-1) ** 2
        energy_noise = torch.linalg.vector_norm(masked_noise, ord=2, dim=-1) ** 2
        original_snr_db = 10 * (torch.log10(energy_signal) - torch.log10(energy_noise))
        scale = 10 ** ((original_snr_db - snr) / 20.0)

        scaled_noise = scale.unsqueeze(-1) * noise
        scaled_noise = scaled_noise.to(device)
        waveform = waveform.to(device)
        return waveform + scaled_noise

    def gaussian_noise(self, wmd, level=5.0):
        wmd = torch.from_numpy(wmd).to(self.device)
        noise = torch.randn_like(wmd).to(self.device)
        noise_level = torch.tensor([level]).to(self.device)
        attacked = self.add_noise(wmd, noise, noise_level)
        attacked = attacked.cpu().numpy()
        return attacked

    def lowpass_filtering(self, wmd, cutoff_freq=3000):
        wmd = torch.from_numpy(wmd).to(self.device)
        attacked = tf.lowpass_biquad(wmd, self.sr, cutoff_freq)
        attacked = attacked.cpu().numpy()
        return attacked

    def highpass_filtering(self, wmd, cutoff_freq=500):
        wmd = torch.from_numpy(wmd).to(self.device)
        attacked = tf.highpass_biquad(wmd, self.sr, cutoff_freq)
        attacked = attacked.cpu().numpy()
        return attacked

    def stretch(self, wmd, factor=0.5):
        wmd = torch.from_numpy(wmd).to(self.device)
        orig_len = wmd.shape[-1]
        wmd = wmd.unsqueeze(0)
        stretch_input, _ = self.speed(wmd.unsqueeze(1), self.sr, factor)
        attacked = F.interpolate(stretch_input, orig_len, mode="linear")
        attacked = attacked.squeeze()
        attacked = attacked.cpu().numpy()
        return attacked

    def suppress(self, wmd, ratio=0.5, front=True):
        wmd = torch.from_numpy(wmd).to(self.device)
        crop_input = wmd.clone()
        split_point = int(wmd.shape[-1] * ratio)
        if front:
            crop_input[:split_point] = 0
        else:
            crop_input[split_point:] = 0
        attacked = crop_input.cpu().numpy()
        return attacked

    def mp3_compression(self, wmd: np.ndarray, bitrate: str = "128k", remove_tmp: bool = True) -> np.ndarray:
        if not isinstance(wmd, np.ndarray):
            wmd = np.array(wmd)

        if wmd.ndim == 1:
            tensor = torch.from_numpy(wmd).float().unsqueeze(0)
        elif wmd.ndim == 2:
            tensor = torch.from_numpy(wmd).float()
        else:
            raise ValueError("wmd must be 1D (mono) or 2D (channels, samples) numpy array")

        tmp_dir = tempfile.mkdtemp()
        in_wav = os.path.join(tmp_dir, "in.wav")
        mp3_file = os.path.join(tmp_dir, "tmp.mp3")
        out_wav = os.path.join(tmp_dir, "out.wav")

        try:
            torchaudio.save(in_wav, tensor, self.sr, format="wav")
        except Exception as e:
            raise RuntimeError(f"torchaudio.save failed: {e}")

        try:
            subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", in_wav, "-b:a", bitrate, mp3_file],
                check=True
            )
            subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", mp3_file, out_wav],
                check=True
            )
        except subprocess.CalledProcessError as e:
            if remove_tmp:
                try:
                    for p in (in_wav, mp3_file, out_wav):
                        if os.path.exists(p):
                            os.remove(p)
                    os.rmdir(tmp_dir)
                except Exception:
                    pass
            raise RuntimeError(f"ffmpeg failed: {e}")

        try:
            attacked_tensor, sr2 = torchaudio.load(out_wav)
        except Exception as e:
            raise RuntimeError(f"torchaudio.load failed: {e}")

        attacked_np = attacked_tensor.cpu().numpy()
        if attacked_np.shape[0] == 1:
            attacked_np = attacked_np.squeeze(0)
        else:
            attacked_np = np.mean(attacked_np, axis=0)

        if remove_tmp:
            try:
                for p in (in_wav, mp3_file, out_wav):
                    if os.path.exists(p):
                        os.remove(p)
                os.rmdir(tmp_dir)
            except Exception:
                pass

        return attacked_np

    def resample(self, wmd, target_sr=8000):
        """
        Resampling attack: downsample to a low sample rate then upsample back.
        Destroys high-frequency watermarks (> target_sr/2).

        Parameters:
            target_sr:  target sample rate for the downsampling step (e.g. 4000, 8000)
        """
        wmd = torch.from_numpy(wmd).float().to(self.device)
        wmd = wmd.unsqueeze(0)  # (1, L)

        # Downsample: sr -> target_sr
        down = torchaudio.functional.resample(wmd, self.sr, target_sr)
        # Upsample: target_sr -> sr
        up = torchaudio.functional.resample(down, target_sr, self.sr)

        # Trim/pad to match original length
        if up.shape[-1] > wmd.shape[-1]:
            up = up[..., :wmd.shape[-1]]
        elif up.shape[-1] < wmd.shape[-1]:
            up = F.pad(up, (0, wmd.shape[-1] - up.shape[-1]))

        attacked = up.squeeze().cpu().numpy()
        return attacked

    def median_filtering(self, wmd, kernel_size=5):
        wmd = torch.from_numpy(wmd).to(self.device)
        pad = kernel_size // 2
        padded = F.pad(wmd.unsqueeze(0), (pad, pad), mode='reflect')
        windows = padded.unfold(1, kernel_size, 1)
        attacked = windows.median(dim=-1).values
        attacked = attacked.squeeze(0).cpu().numpy()
        return attacked

    def attack_function(self, wmd, choice, **kwargs):
        """
        mapping:
            1: gaussian_noise       (level=5.0)
            2: lowpass_filtering    (cutoff_freq=3000)
            3: highpass_filtering   (cutoff_freq=500)
            4: stretch              (factor=0.5)
            5: suppress             (ratio=0.5, front=True)
            6: mp3_compression      (bitrate="128k")
            7: resample             (target_sr=8000)
            8: median_filtering     (kernel_size=5)
        """
        if choice == 1:
            return self.gaussian_noise(wmd, level=kwargs.get('level', 5.0))
        elif choice == 2:
            return self.lowpass_filtering(wmd, cutoff_freq=kwargs.get('cutoff_freq', 3000))
        elif choice == 3:
            return self.highpass_filtering(wmd, cutoff_freq=kwargs.get('cutoff_freq', 500))
        elif choice == 4:
            return self.stretch(wmd, factor=kwargs.get('factor', 0.5))
        elif choice == 5:
            return self.suppress(wmd,
                                 ratio=kwargs.get('ratio', 0.5),
                                 front=kwargs.get('front', True))
        elif choice == 6:
            return self.mp3_compression(wmd, bitrate=kwargs.get('bitrate', '128k'))
        elif choice == 7:
            return self.resample(wmd, target_sr=kwargs.get('target_sr', 8000))
        elif choice == 8:
            return self.median_filtering(wmd, kernel_size=kwargs.get('kernel_size', 5))
        else:
            return wmd

    def forward(self, stego, choice=0, **kwargs):
        attacked = self.attack_function(stego, choice, **kwargs)
        return attacked
