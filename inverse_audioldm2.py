from typing import Callable, List, Optional, Union, Any, Dict
import math
from functools import partial
from typing import Callable, Optional

import numpy as np
import torch
import librosa
from transformers import (
    ClapFeatureExtractor,
    ClapModel,
    GPT2Model,
    RobertaTokenizer,
    RobertaTokenizerFast,
    SpeechT5HifiGan,
    T5EncoderModel,
    T5Tokenizer,
    T5TokenizerFast,
    VitsModel,
    VitsTokenizer,
)
from diffusers import AudioLDM2Pipeline
from diffusers.utils import logging

from DeNS import ModifiedAudioLDM2Pipeline

logger = logging.get_logger(__name__)

def backward_ddim(x_t: torch.Tensor, alpha_t: float, alpha_tm1: float, eps_xt: torch.Tensor) -> torch.Tensor:
    """
    Perform one step of DDIM sampling (backward diffusion).
    
    This function computes the previous timestep's latent from the current timestep
    using the DDIM (Denoising Diffusion Implicit Models) formula.
    
    Args:
        x_t: Latent at timestep t
        alpha_t: Cumulative alpha at timestep t
        alpha_tm1: Cumulative alpha at timestep t-1
        eps_xt: Predicted noise at timestep t
        
    Returns:
        x_tm1: Latent at timestep t-1
    """
    return (
        alpha_tm1**0.5
        * (
            (alpha_t**-0.5 - alpha_tm1**-0.5) * x_t
            + ((1 / alpha_tm1 - 1) ** 0.5 - (1 / alpha_t - 1) ** 0.5) * eps_xt
        )
        + x_t
    )


def forward_ddim(x_t: torch.Tensor, alpha_t: float, alpha_tp1: float, eps_xt: torch.Tensor) -> torch.Tensor:
    """
    Perform one step of forward DDIM (forward diffusion).
    
    This function computes the next timestep's latent from the current timestep,
    which is equivalent to backward DDIM with swapped alpha values.
    
    Args:
        x_t: Latent at timestep t
        alpha_t: Cumulative alpha at timestep t
        alpha_tp1: Cumulative alpha at timestep t+1
        eps_xt: Predicted noise at timestep t
        
    Returns:
        x_tp1: Latent at timestep t+1
    """
    return backward_ddim(x_t, alpha_t, alpha_tp1, eps_xt)


class InversableAudioLDM2Pipeline(ModifiedAudioLDM2Pipeline):
    """
    Pipeline for audio generation and inversion with AudioLDM2.
    
    This pipeline extends ModifiedAudioLDM2Pipeline to support both forward and backward
    diffusion processes, enabling guided inversion and watermark embedding.
    """
    
    def __init__(
        self,
        vae,
        text_encoder,
        text_encoder_2,
        projection_model,
        language_model,
        tokenizer,
        tokenizer_2,
        feature_extractor,
        unet,
        scheduler,
        vocoder,
        requires_safety_checker: bool = False,
    ):
        """
        Initialize the InversableAudioLDM2Pipeline.
        
        Args:
            vae: Variational Autoencoder for encoding/decoding
            text_encoder: First text encoder (CLAP)
            text_encoder_2: Second text encoder (T5)
            projection_model: Projection model for text embeddings
            language_model: Language model for generating embeddings
            tokenizer: First tokenizer (CLAP)
            tokenizer_2: Second tokenizer (T5)
            feature_extractor: Feature extractor for audio
            unet: UNet model for diffusion
            scheduler: Diffusion scheduler
            vocoder: Vocoder for audio generation
            requires_safety_checker: Whether to use safety checker
        """
        super(InversableAudioLDM2Pipeline, self).__init__(
            vae,
            text_encoder,
            text_encoder_2,
            projection_model,
            language_model,
            tokenizer,
            tokenizer_2,
            feature_extractor,
            unet,
            scheduler,
            vocoder
        )
        self.requires_safety_checker = requires_safety_checker
        # Alias forward_diffusion to backward_diffusion with reverse_process=True
        self.forward_diffusion = partial(self.backward_diffusion, reverse_process=True)
        self.count = 0
    
    def get_random_latents(
        self, 
        latents: Optional[torch.FloatTensor] = None, 
        audio_length_in_s: float = 10.0, 
        generator: Optional[torch.Generator] = None
    ) -> torch.FloatTensor:
        """
        Generate random latents for audio generation.
        
        Args:
            latents: Optional pre-existing latents to use
            audio_length_in_s: Length of audio in seconds
            generator: Random number generator
            
        Returns:
            Random latent tensor
        """
        batch_size = 1
        device = self.device
        num_channels_latents = self.unet.in_channels
        num_frames = int(audio_length_in_s * 16000)  # Assuming 16kHz sample rate

        latents = self.prepare_latents(
            batch_size,
            num_channels_latents,
            num_frames,
            self.text_encoder.dtype,
            device,
            generator,
            latents,
        )

        return latents

    def get_text_embedding(self, prompt: str, max_new_tokens: int = 128):
        """
        Generate text embeddings for the given prompt.
        
        Args:
            prompt: Input text prompt
            max_new_tokens: Maximum number of tokens to generate
            
        Returns:
            tuple: (prompt_embeds, attention_mask, generated_prompt_embeds)
                - prompt_embeds: Text embeddings from T5 encoder
                - attention_mask: Attention mask for text embeddings
                - generated_prompt_embeds: Generated embeddings from language model
        """
        device = self.device
        batch_size = 1
        tokenizers = [self.tokenizer, self.tokenizer_2]
        text_encoders = [self.text_encoder, self.text_encoder_2]

        prompt_embeds_list = []
        attention_mask_list = []

        # Process text with both tokenizers and encoders
        for tokenizer, text_encoder in zip(tokenizers, text_encoders):
            # Tokenize input
            text_inputs = tokenizer(
                prompt,
                padding="max_length"
                    if isinstance(tokenizer, (RobertaTokenizer, RobertaTokenizerFast, VitsTokenizer))
                    else True,
                max_length=tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            
            text_input_ids = text_inputs.input_ids.to(device)
            attention_mask = text_inputs.attention_mask.to(device)
            
            # Check for truncation
            untruncated_ids = tokenizer(prompt, padding="longest", return_tensors="pt").input_ids.to(device)
            if untruncated_ids.shape[-1] >= text_input_ids.shape[-1] \
                    and not torch.equal(text_input_ids, untruncated_ids):
                removed_text = tokenizer.batch_decode(
                    untruncated_ids[:, tokenizer.model_max_length - 1: -1])
                print(f"The following part of your input was truncated because "
                      f"{text_encoder.config.model_type} can only handle sequences up to "
                      f"{tokenizer.model_max_length} tokens: {removed_text}")

            # Encode text
            with torch.no_grad():
                if text_encoder.config.model_type == "clap":
                    prompt_embeds = text_encoder.get_text_features(
                        text_input_ids,
                        attention_mask=attention_mask,
                    )
                    prompt_embeds = prompt_embeds[:, None, :]
                    attention_mask = attention_mask.new_ones((batch_size, 1))
                else:
                    prompt_embeds = text_encoder(
                        text_input_ids,
                        attention_mask=attention_mask,
                    )
                    prompt_embeds = prompt_embeds[0]

            prompt_embeds_list.append(prompt_embeds)
            attention_mask_list.append(attention_mask)

        # Project embeddings
        projection_output = self.projection_model(
            hidden_states=prompt_embeds_list[0],
            hidden_states_1=prompt_embeds_list[1],
            attention_mask=attention_mask_list[0],
            attention_mask_1=attention_mask_list[1],
        )
        projected_prompt_embeds = projection_output.hidden_states
        projected_attention_mask = projection_output.attention_mask

        # Generate additional embeddings with language model
        generated_prompt_embeds = self.generate_language_model(
            projected_prompt_embeds,
            attention_mask=projected_attention_mask,
            max_new_tokens=max_new_tokens,
        )

        # Prepare output tensors
        prompt_embeds = prompt_embeds.to(dtype=self.text_encoder_2.dtype, device=device)
        attention_mask = (
            attention_mask.to(device=device)
            if attention_mask is not None
            else torch.ones(prompt_embeds.shape[:2], dtype=torch.long, device=device)
        )
        generated_prompt_embeds = generated_prompt_embeds.to(
            dtype=self.language_model.dtype, 
            device=device
        )

        return prompt_embeds, attention_mask, generated_prompt_embeds
    
    def get_audio_latents(self, audio, sample=True, rng_generator=None):
        """
        Convert audio to latent representation using VAE encoder.
        
        Args:
            audio: Audio array as numpy array (shape: [n_samples])
            sample: If True, sample from latent distribution; otherwise use mode
            rng_generator: Random generator for sampling
            
        Returns:
            latents: Latent representation tensor
        """
        # Ensure audio is 1D numpy array
        if isinstance(audio, torch.Tensor):
            audio = audio.detach().cpu().numpy()
        
        audio = np.asarray(audio)
        
        # Remove extra dimensions
        while audio.ndim > 1:
            audio = audio.squeeze()
        
        # Ensure 1D
        if audio.ndim == 0:
            audio = audio.reshape(1)
        
        # Compute mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio, 
            sr=16000, 
            n_mels=64, 
            hop_length=160, 
            n_fft=640,
            power=1.0
        )
        
        # Convert to log scale
        mel_spec_db = np.log(np.clip(mel_spec, 1e-5, None))
        mel_spec_db = mel_spec_db.T
        
        # Convert to tensor and add batch/channel dimensions
        mel_spec_tensor = torch.from_numpy(mel_spec_db).unsqueeze(0).unsqueeze(0)
        mel_spec_tensor = mel_spec_tensor.half().to(self.device)
        
        # Encode using VAE
        with torch.no_grad():
            encoding_dist = self.vae.encode(mel_spec_tensor).latent_dist
        
        # Sample or use mode
        if sample:
            encoding = encoding_dist.sample(generator=rng_generator)
        else:
            encoding = encoding_dist.mode()
        
        # Scale latents
        latents = encoding * self.vae.config.scaling_factor
        return latents

    
    def backward_diffusion(
        self,
        use_old_emb_i: int = 25,
        text_embeddings: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.LongTensor] = None,
        generated_prompt_embeds: Optional[torch.FloatTensor] = None,
        old_text_embeddings: Optional[torch.FloatTensor] = None,
        new_text_embeddings: Optional[torch.FloatTensor] = None,
        latents: Optional[torch.FloatTensor] = None,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        callback: Optional[Callable[[int, int, torch.FloatTensor], None]] = None,
        callback_steps: Optional[int] = 1,
        reverse_process: bool = True,
        guidance_net: Optional[torch.nn.Module] = None,
        front: Optional[int] = None,
        step: Optional[int] = None,
        noise_predictor: Optional[torch.nn.Module] = None,
        train_mode: bool = False,
        **kwargs
    ) -> torch.FloatTensor:
        """
        Generate audio from text prompt and latents using diffusion process.
        
        Args:
            use_old_emb_i: Step threshold for switching between old and new text embeddings
            text_embeddings: Text embeddings for conditioning
            attention_mask: Attention mask for text embeddings
            generated_prompt_embeds: Generated prompt embeddings from language model
            old_text_embeddings: Original text embeddings (for prompt-to-prompt editing)
            new_text_embeddings: New text embeddings (for prompt-to-prompt editing)
            latents: Initial latent representation
            num_inference_steps: Number of diffusion steps
            guidance_scale: Classifier-free guidance scale
            callback: Optional callback function for monitoring progress
            callback_steps: Frequency of callback calls
            reverse_process: If True, perform forward diffusion; otherwise reverse
            guidance_net: Optional guidance network for guided inversion
            
        Returns:
            latents: Generated latent representation
        """
        # Setup classifier-free guidance
        do_classifier_free_guidance = guidance_scale > 1.0
        self.scheduler.set_timesteps(num_inference_steps)
        timesteps_tensor = self.scheduler.timesteps.to(self.device)
        latents = latents * self.scheduler.init_noise_sigma
        
        # Check if prompt-to-prompt editing is enabled
        prompt_to_prompt = old_text_embeddings is not None and new_text_embeddings is not None
        # for i, t in enumerate(self.progress_bar(timesteps_tensor if not reverse_process else reversed(timesteps_tensor))):

        # Main diffusion loop
        timesteps_to_iterate = timesteps_tensor if not reverse_process else reversed(timesteps_tensor)
        for i, t in enumerate(timesteps_to_iterate):
            # Switch text embeddings for prompt-to-prompt editing
            if prompt_to_prompt:
                if i < use_old_emb_i:
                    text_embeddings = old_text_embeddings
                else:
                    text_embeddings = new_text_embeddings

            # Prepare latent input (duplicate for classifier-free guidance)
            latent_model_input = (
                torch.cat([latents] * 2) if do_classifier_free_guidance else latents
            )
            latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)
            
            # Predict noise residual (no gradient needed for UNet)
            with torch.no_grad():
                noise_pred = self.unet(
                    latent_model_input,
                    t,
                    encoder_hidden_states=generated_prompt_embeds,
                    encoder_hidden_states_1=text_embeddings,
                    encoder_attention_mask_1=attention_mask,
                    return_dict=False,
                )[0]
            
            # Apply classifier-free guidance
            if do_classifier_free_guidance:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

            # ---- Noise predictor correction (applied every step) ----
            if noise_predictor is not None:
                t_tensor = torch.full((latents.size(0),), t, device=latents.device, dtype=torch.long)
                noise_correction = noise_predictor(latents.float(), t_tensor)
                noise_pred = (noise_pred.float() + noise_correction).half()

            # Calculate previous timestep
            prev_timestep = (
                t - self.scheduler.config.num_train_timesteps // self.scheduler.num_inference_steps
            )

            # Call callback if provided
            if callback is not None and i % callback_steps == 0:
                callback(i, t, latents)
            
            # DDIM sampling
            alpha_prod_t = self.scheduler.alphas_cumprod[t]
            alpha_prod_t_prev = (
                self.scheduler.alphas_cumprod[prev_timestep]
                if prev_timestep >= 0
                else self.scheduler.final_alpha_cumprod
            )
            
            # Swap alphas for reverse process
            if reverse_process:
                alpha_prod_t, alpha_prod_t_prev = alpha_prod_t_prev, alpha_prod_t

            # Apply DDIM update
            latents = backward_ddim(
                x_t=latents,
                alpha_t=alpha_prod_t,
                alpha_tm1=alpha_prod_t_prev,
                eps_xt=noise_pred,
            )
            
            # Apply guidance network if provided (dense in early steps, sparse in later steps)
            if guidance_net is not None and (i < front or i % step == 0):
                t_tensor = torch.full((latents.size(0),), t, device=latents.device, dtype=torch.long)

                if train_mode:
                    # Training mode: keep gradients across steps (no detach)
                    latents_gn = latents.float()
                    with torch.enable_grad():
                        delta = guidance_net(latents_gn, t_tensor)
                        latents = latents_gn + delta
                    latents = latents.half()
                else:
                    latents_gn = latents.detach().requires_grad_()
                    with torch.enable_grad():
                        delta = guidance_net(latents_gn, t_tensor)
                        latents = latents_gn + delta
                    latents = latents.half()
        
        return latents




