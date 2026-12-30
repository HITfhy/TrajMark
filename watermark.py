import torch
from functools import reduce
import numpy as np
from scipy.stats import norm, truncnorm
import os

class Gaussian_Shading_audio:
    def __init__(self, ch, hw, th):
        self.ch = ch
        self.hw = hw
        self.th = th
        self.key = None
        self.watermark = None
        self.latentlength = 8 * 250 * 16  # Audio latent size
        self.marklength = self.latentlength // (self.ch * self.hw * self.th)  # Watermark length
        

        self.threshold = 1 if self.hw == 1 and self.ch == 1 else self.ch * self.hw * self.th // 2
        

    def _load_tensor(self, save_path, tensor_name):
        if os.path.exists(save_path):
            print(f"Loading existing {tensor_name}: {save_path}")
            return torch.load(save_path,weights_only=True).cuda()
        else:
            return None

    def truncSampling(self, message):
        z = np.zeros(self.latentlength)
        denominator = 2.0
        ppf = [norm.ppf(j / denominator) for j in range(int(denominator) + 1)]
        for i in range(self.latentlength):
            dec_mes = reduce(lambda a, b: 2 * a + b, message[i : i + 1])
            dec_mes = int(dec_mes)
            z[i] = truncnorm.rvs(ppf[dec_mes], ppf[dec_mes + 1])
        z = torch.from_numpy(z).reshape(1, 8, 250, 16).half()
        return z.cuda()

    def create_watermark_and_return_w(self, key_save_path, watermark_save_path):

        self.key = self._load_tensor(key_save_path, "key")
        self.watermark = self._load_tensor(watermark_save_path, "watermark")

        if self.key is None:
            print("Generating and saving a new key")
            self.key = torch.randint(0, 2, [1, 8, 250, 16]).cuda()
            torch.save(self.key, key_save_path)

        if self.watermark is None:
            print("Generating and saving a new watermark")
            self.watermark = torch.randint(0, 2, [1, 8 // self.ch, 250 // self.hw, 16 // self.th]).cuda()
            torch.save(self.watermark, watermark_save_path)
        
        sd = self.watermark.repeat(1, self.ch, self.hw, self.th)
        m = ((sd + self.key) % 2).flatten().cpu().numpy()

        w = self.truncSampling(m)
        return w

    def soft_decode(self, z_hat, tau=0.1):
    # Step 1: soft sign
        m_prob = torch.sigmoid(z_hat / tau)

        # Step 2: soft XOR
        key = self.key.float()
        sd_prob = m_prob * (1 - key) + (1 - m_prob) * key

        # Step 3: soft vote
        watermark_prob = self.soft_diffusion_inverse(sd_prob, tau)
        w_pred = (watermark_prob > 0.5).int()
        correct = (w_pred == self.watermark).float().mean().item()

        return correct

    def soft_diffusion_inverse(self, watermark_sd, tau=0.1):
        ch_stride = 8 // self.ch
        hw_stride = 250 // self.hw
        th_stride = 16 // self.th

        ch_list = [ch_stride] * self.ch
        hw_list = [hw_stride] * self.hw
        th_list = [th_stride] * self.th

        split_dim1 = torch.cat(torch.split(watermark_sd, tuple(ch_list), dim=1), dim=0)
        split_dim2 = torch.cat(torch.split(split_dim1, tuple(hw_list), dim=2), dim=0)
        split_dim3 = torch.cat(torch.split(split_dim2, tuple(th_list), dim=3), dim=0)

        vote = torch.sum(split_dim3, dim=0)

        # soft voting
        prob = torch.sigmoid((vote - self.threshold) / tau)

        return prob