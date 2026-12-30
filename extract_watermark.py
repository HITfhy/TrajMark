import argparse
import os
import torch
import pandas as pd
import librosa
import soundfile as sf
from tqdm import tqdm
from transformers import CLIPModel, CLIPTokenizer
from inverse_audioldm2 import InversableAudioLDM2Pipeline
from diffusers import DDIMScheduler
from PLR import GuidanceNet
from watermark import Gaussian_Shading_audio
from Attacks import Attacker
from audio_utils import *


os.environ["TOKENIZERS_PARALLELISM"] = "false"


def load_models(checkpoint_path, device, key_dir, watermark_dir, ch=4, hw=10, th=8, model_path="./pretrained/audioldm2"):
    """Load all required models"""
    print("Loading models...")
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    guidance_net = GuidanceNet().to(device)
    guidance_net.load_state_dict(checkpoint['guidance_net'])
    guidance_net.eval()
    
    pipe = InversableAudioLDM2Pipeline.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        revision='fp16',
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.safety_checker = None
    pipe = pipe.to(device)
    
    attacker = Attacker()
    
    watermark = Gaussian_Shading_audio(ch=ch, hw=hw, th=th)
    
    print("Models loaded!")
    return guidance_net, pipe, attacker, watermark, key_dir, watermark_dir


def extract_watermark_from_audio(audio_path, audio_name, pipe, guidance_net, attacker, watermark,
                                  text_embeddings, attention_mask, generated_prompt_embeds,
                                  key_dir, watermark_dir,
                                  num_inference_steps=50, use_attack=True,
                                  att_type=0, attack_kwargs=None):
    """Extract the watermark from a single audio file"""

    key_filename = f"{audio_name}_key.pt"
    watermark_filename = f"{audio_name}_watermark.pt"
    key_path = os.path.join(key_dir, key_filename)
    watermark_path = os.path.join(watermark_dir, watermark_filename)

    if not os.path.exists(key_path):
        raise FileNotFoundError(f"Key file not found: {key_path}")
    if not os.path.exists(watermark_path):
        raise FileNotFoundError(f"Watermark file not found: {watermark_path}")

    watermark.key = torch.load(key_path, weights_only=True).cuda()
    watermark.watermark = torch.load(watermark_path, weights_only=True).cuda()

    waveform, sample_rate = librosa.load(audio_path, sr=16000)

    if use_attack and att_type > 0:
        attacked = attacker(waveform, choice=att_type, **(attack_kwargs or {}))
    else:
        attacked = waveform
    
    audio_latents = pipe.get_audio_latents(attacked, sample=False)
    
    reversed_latents = pipe.forward_diffusion(
        latents=audio_latents,
        text_embeddings=text_embeddings,
        attention_mask=attention_mask,
        generated_prompt_embeds=generated_prompt_embeds,
        guidance_scale=1,
        num_inference_steps=num_inference_steps,
        guidance_net=guidance_net,
        front=args.front,
        step=args.step,
    )
    
    acc_soft_metric = watermark.soft_decode(reversed_latents)
    
    return acc_soft_metric


def batch_extract_watermark(args):
    """Batch watermark extraction"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    guidance_net, pipe, attacker, watermark, key_dir, watermark_dir = load_models(
        args.checkpoint_path, device, args.key_dir, args.watermark_dir,
        ch=args.ch, hw=args.hw, th=args.th, model_path=args.model_path
    )
    
    tester_prompt = ''
    text_embeddings, attention_mask, generated_prompt_embeds = pipe.encode_prompt(prompt=tester_prompt,do_classifier_free_guidance=False,
                                                                                    device="cuda",num_waveforms_per_prompt=1)
    
    
    
    if args.audio_list is not None:
        df = pd.read_csv(args.audio_list, encoding="windows-1252")
        audio_names = df["youtube_id"].tolist()
        captions = df["caption"].tolist()
    elif args.audio_dir is not None:
        audio_files = [f for f in os.listdir(args.audio_dir) if f.endswith('.wav')]
        audio_names = [os.path.splitext(f)[0] for f in audio_files]
        captions = [''] * len(audio_names)
    else:
        raise ValueError("Either --audio_list or --audio_dir must be specified")
    
    attack_kwargs = {}
    if args.att_type == 1:
        attack_kwargs['level'] = args.noise_level
    elif args.att_type == 2:
        attack_kwargs['cutoff_freq'] = args.lowpass_cutoff
    elif args.att_type == 3:
        attack_kwargs['cutoff_freq'] = args.highpass_cutoff
    elif args.att_type == 4:
        attack_kwargs['factor'] = args.stretch_factor
    elif args.att_type == 5:
        attack_kwargs['ratio'] = args.suppress_ratio
        attack_kwargs['front'] = bool(args.suppress_front)
    elif args.att_type == 6:
        attack_kwargs['bitrate'] = args.mp3_bitrate
    elif args.att_type == 7:
        attack_kwargs['target_sr'] = args.target_sr
    elif args.att_type == 8:
        attack_kwargs['kernel_size'] = args.median_kernel

    print(f"Found {len(audio_names)} audio files")
    print(f"Key directory: {key_dir}")
    print(f"Watermark directory: {watermark_dir}")
    
    results = []
    seed = 42
    set_random_seed(seed)
    for i in tqdm(range(len(audio_names)), desc="Extracting watermarks"):
        audio_name = audio_names[i]
        caption = captions[i]
        
        if args.audio_dir is not None:
            audio_path = os.path.join(args.audio_dir, f"{audio_name}.wav")
        else:
            audio_path = os.path.join(args.audio_dir, f"{audio_name}.wav")
        
        if not os.path.exists(audio_path):
            print(f"Warning: audio not found {audio_path}")
            results.append({
                'audio_name': audio_name,
                'caption': caption,
                'watermark_acc_soft': -1.0,
                'status': 'audio_not_found'
            })
            continue
        
        try:
            acc_soft = extract_watermark_from_audio(
                audio_path, audio_name, pipe, guidance_net, attacker, watermark,
                text_embeddings, attention_mask, generated_prompt_embeds,
                key_dir, watermark_dir,
                num_inference_steps=args.num_inference_steps,
                use_attack=args.use_attack,
                att_type=args.att_type,
                attack_kwargs=attack_kwargs
            )
            
            results.append({
                'audio_name': audio_name,
                'caption': caption,
                'watermark_acc_soft': acc_soft,
                'status': 'success'
            })
            
        except FileNotFoundError as e:
            print(f"Warning: {str(e)}")
            results.append({
                'audio_name': audio_name,
                'caption': caption,
                'watermark_acc_soft': -1.0,
                'status': 'file_not_found'
            })
    
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    
    successful = [r for r in results if r['status'] == 'success']
    if successful:
        acc_softs = [r['watermark_acc_soft'] for r in successful]
        avg_acc_soft = sum(acc_softs) / len(acc_softs)
        max_acc_soft = max(acc_softs)
        min_acc_soft = min(acc_softs)
        
        print(f"\nStatistics:")
        print(f"  Successful: {len(successful)}/{len(results)}")
        print(f"  Mean soft accuracy: {avg_acc_soft:.4f}")
        print(f"  Max soft accuracy: {max_acc_soft:.4f}")
        print(f"  Min soft accuracy: {min_acc_soft:.4f}")
        
        with open(args.output_csv, 'w', encoding='utf-8') as f:
            f.write(f"# Statistics\n")
            f.write(f"# Successful: {len(successful)}/{len(results)}\n")
            f.write(f"# Mean soft accuracy: {avg_acc_soft:.4f}\n")
            f.write(f"# Max soft accuracy: {max_acc_soft:.4f}\n")
            f.write(f"# Min soft accuracy: {min_acc_soft:.4f}\n")
            f.write("\n")
        
        df_results = pd.DataFrame(results)
        df_results.to_csv(args.output_csv, mode='a', index=False, encoding='utf-8')
        
        print(f"\nResults saved to: {args.output_csv}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Batch watermark extraction')
    
    parser.add_argument('--checkpoint_path', type=str, 
                        default="./pretrained/best_model.pt",
                        help='Path to the guidance_net checkpoint')
    parser.add_argument('--model_path', type=str,
                        default="./pretrained/audioldm2",
                        help='Path to the pretrained AudioLDM2 model')
    parser.add_argument('--audio_list', type=str, default=None,
                        help='Path to the audio list CSV file (columns: youtube_id, caption)')
    parser.add_argument('--audio_dir', type=str, default=None,
                        help='Directory of audio files (.wav)')
    parser.add_argument('--key_dir', type=str, default=None,
                        help='Directory of key files ({audio_name}_key.pt)')
    parser.add_argument('--watermark_dir', type=str, default=None,
                        help='Directory of watermark files ({audio_name}_watermark.pt)')
    
    parser.add_argument('--output_csv', type=str,
                        default='/home/fanghaoyu/AnchorWatermark/test//extraction_results.csv',
                        help='Path to the output CSV file')
    
    parser.add_argument('--num_inference_steps', type=int, default=50,
                        help='Number of diffusion inference steps')
    parser.add_argument('--use_attack', action='store_true', default=True,
                        help='Whether to apply an attack to the audio')
    parser.add_argument('--att_type', type=int, default=0,
                        help='Attack type: 1=gaussian_noise, 2=lowpass, 3=highpass, 4=stretch, '
                             '5=suppress, 6=mp3, 7=resample, 8=median')

    parser.add_argument('--noise_level', type=float, default=5.0,
                        help='Gaussian noise SNR level (choice=1)')
    parser.add_argument('--lowpass_cutoff', type=float, default=3000,
                        help='Lowpass cutoff frequency in Hz (choice=2)')
    parser.add_argument('--highpass_cutoff', type=float, default=500,
                        help='Highpass cutoff frequency in Hz (choice=3)')
    parser.add_argument('--stretch_factor', type=float, default=0.5,
                        help='Time stretch factor (choice=4)')
    parser.add_argument('--suppress_ratio', type=float, default=0.5,
                        help='Silence suppression ratio (choice=5)')
    parser.add_argument('--suppress_front', type=int, default=1,
                        help='Suppress front=1 / back=0 (choice=5)')
    parser.add_argument('--mp3_bitrate', type=str, default='128k',
                        help='MP3 compression bitrate (choice=6)')
    parser.add_argument('--target_sr', type=int, default=8000,
                        help='Resampling target sample rate in Hz (choice=7)')
    parser.add_argument('--median_kernel', type=int, default=5,
                        help='Median filter kernel size (choice=8)')                  
    
    parser.add_argument('--ch', type=int, default=4,
                        help='Number of watermark channels')
    parser.add_argument('--hw', type=int, default=10,
                        help='Watermark height and width')
    parser.add_argument('--th', type=int, default=8,
                        help='Watermark temporal dimension')
    
    parser.add_argument('--front', type=int, default=0,
                        help='Use guidance for the first `front` steps')
    parser.add_argument('--step', type=int, default=10,
                        help='Apply guidance every `step` steps')
    args = parser.parse_args()
    
    if args.audio_list is None and args.audio_dir is None:
        parser.error("Either --audio_list or --audio_dir must be specified")
    
    batch_extract_watermark(args)