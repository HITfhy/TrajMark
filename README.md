# TrajMark: Trajectory-Aligned Diffusion Audio Watermarking

This repository hosts the official PyTorch implementation of the paper: "TrajMark: Trajectory-Aligned Diffusion Audio Watermarking".

# About
We embed binary watermarks into the latent space of AudioLDM2 using Gaussian Shading, and extract them via guided inversion with a lightweight GuidanceNet. During extraction, the watermark is recovered with soft decoding, which produces a soft accuracy metric. The framework supports evaluation under common audio attacks such as noise addition, filtering, resampling, cropping, and MP3 compression.

# Getting Started

# Prerequisites
```
conda create -n audiowm python=3.8
conda activate audiowm
pip install torch torchaudio diffusers transformers pandas numpy scipy librosa soundfile tqdm matplotlib
```
`ffmpeg` is also required for the MP3 compression attack.

# Embedding

1. Prepare a CSV file with `youtube_id` and `caption` columns.
2. Download the AudioLDM2 pretrained model and put it in `./pretrained/audioldm2` (or pass `--model_path`).
3. Run:

```
python embed_save_watermark.py \
  --csv_path ./selected_1000_audio_info.csv \
  --model_path ./pretrained/audioldm2 \
  --num 1000 \
  --output_path ./output/ \
  --ch 4 --hw 10 --th 4
```

The generated audio, keys, and watermarks are saved under `output/audio`, `output/key`, and `output/watermark`.

# Extraction

Put the guidance checkpoint in `./pretrained/best_model.pt` (or pass `--checkpoint_path`), then run:

```
python extract_watermark.py \
  --checkpoint_path ./pretrained/best_model.pt \
  --model_path ./pretrained/audioldm2 \
  --audio_dir ./output/audio \
  --key_dir ./output/key \
  --watermark_dir ./output/watermark \
  --output_csv ./results/extraction_results.csv \
  --ch 4 --hw 10 --th 8 \
  --use_attack --att_type 0
```

Use `--att_type` to select an attack: `1` Gaussian noise, `2` lowpass, `3` highpass, `4` stretch, `5` suppress, `6` MP3 compression, `7` resampling, `8` median filtering. The output CSV records the soft accuracy for each sample.


