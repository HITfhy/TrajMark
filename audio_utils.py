import torch
import numpy as np
from torchvision import transforms
from PIL import Image, ImageFilter
import random
import torchaudio
from torchaudio.transforms import Resample


def set_random_seed(seed=0):
    torch.manual_seed(seed + 0)
    torch.cuda.manual_seed(seed + 1)
    torch.cuda.manual_seed_all(seed + 2)
    np.random.seed(seed + 3)
    torch.cuda.manual_seed_all(seed + 4)
    random.seed(seed + 5)


# Audio processing functions
def transform_audio(audio, target_sample_rate=16000):
    """
    Convert audio data to the desired sample rate and normalize it to [-1, 1].
    :param audio: Input audio tensor of shape (channel, length)
    :param target_sample_rate: Target sample rate (default: 16000 Hz)
    :return: Processed audio tensor
    """
    # Resample with torchaudio
    resample = Resample(orig_freq=audio.shape[1], new_freq=target_sample_rate)
    audio = resample(audio)

    # Normalize audio data to [-1, 1]
    audio = 2.0 * audio / torch.max(torch.abs(audio)) - 1.0
    return audio


def latents_to_audio(pipe, latents):
    """
    Convert latent representations to audio data
    :param pipe: Diffusion model
    :param latents: Latent representation
    :return: Audio data
    """
    audio = pipe.decode_audio(latents)  # Assuming pipe has a decode_audio method
    audio = pipe.torch_to_numpy(audio)  # Convert to numpy array
    return audio
