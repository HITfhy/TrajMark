import argparse
import copy
import os
from tqdm import tqdm
import torch
from transformers import CLIPModel, CLIPTokenizer
from diffusers import DPMSolverMultistepScheduler, DDIMScheduler
import pandas as pd
from PLR import GuidanceNet
from audio_utils import *
from watermark import *
import soundfile as sf
import scipy
import librosa
import matplotlib.pyplot as plt
from Attacks import Attacker
from inverse_audioldm2 import InversableAudioLDM2Pipeline

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ['CUDA_VISIBLE_DEVICES'] = '3'


def main(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    pipe = InversableAudioLDM2Pipeline.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16,
        revision='fp16',
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.safety_checker = None
    pipe = pipe.to(device)

    attacker = Attacker()

    watermark = Gaussian_Shading_audio(args.ch, args.hw, args.th)
    
    os.makedirs(args.output_path, exist_ok=True)

    df = pd.read_csv(args.csv_path, encoding="windows-1252")

    run_prompt = df["caption"].tolist()

    acc = []
    seed = 42
    set_random_seed(seed)

    audio_subdir = 'audio'
    key_subdir = 'key'
    watermark_subdir = 'watermark'
    embed_subdir = 'embeds'
    audio_dir = os.path.join(args.output_path, audio_subdir)
    key_dir = os.path.join(args.output_path, key_subdir)
    watermark_dir = os.path.join(args.output_path, watermark_subdir)
    embed_dir = os.path.join(args.output_path, embed_subdir)
    os.makedirs(audio_dir, exist_ok=True)
    os.makedirs(key_dir, exist_ok=True)
    os.makedirs(watermark_dir, exist_ok=True)
    os.makedirs(embed_dir, exist_ok=True)

    for i in tqdm(range(args.num)):
        current_prompt = run_prompt[i]
        audio_name = df["youtube_id"].iloc[i]
        key_filename = f"{audio_name}_key.pt"
        watermark_filename = f"{audio_name}_watermark.pt"

        init_latents_w = watermark.create_watermark_and_return_w(
            key_save_path=os.path.join(key_dir, key_filename),
            watermark_save_path=os.path.join(watermark_dir, watermark_filename),
        )
        

        outputs = pipe(
            current_prompt,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            latents=init_latents_w,
            audio_length_in_s=10,
            output_type='np',
            p=0.5,
        )

        audio = outputs.audios[0]

        audio_filename = f"{audio_name}.wav"
        audio_path = os.path.join(audio_dir, audio_filename)

        scipy.io.wavfile.write(audio_path, rate=16000, data=audio)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Gaussian Shading')
    parser.add_argument('--num', default=1000, type=int)
    parser.add_argument('--csv_path', default="./selected_1000_audio_info.csv", type=str,
                        help='Path to the audio info CSV file (columns: caption, youtube_id)')
    parser.add_argument('--model_path', default="./pretrained/audioldm2", type=str,
                        help='Path to the pretrained AudioLDM2 model')
    parser.add_argument('--guidance_scale', default=7.5, type=float)
    parser.add_argument('--num_inference_steps', '-steps', default=50, type=int)
    parser.add_argument('--output_path', default='./output/')
    parser.add_argument('--ch', '-c', default=4, type=int, help='Number of channels in the watermark grid (e.g. 2, 4)')
    parser.add_argument('--hw', '-w', default=10, type=int, help='Height and width of the watermark grid (e.g. 10, 20)')
    parser.add_argument('--th', '-t', default=4, type=int, help='Temporal size of the watermark grid (e.g. 4, 8)')


    args = parser.parse_args()
    main(args)
