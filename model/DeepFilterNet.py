import torch
import torchaudio
from df.enhance import enhance, init_df, load_audio, save_audio

class DeepFilterNet:
    def __init__(self, alpha: float = 0.98):
        self.model, self.df_state, _ = init_df()
        self.alpha = alpha

    def denoise(self, wav_tensor: torch.Tensor, sr: int) -> torch.Tensor:
        """
        wav_tensor: (samples,) mono float32
        반환: 동일 shape의 디노이즈된 텐서
        """
        # df.enhance는 (1, samples) 입력을 기대함
        audio_in = wav_tensor.unsqueeze(0)

        # alpha 적용: enhanced = alpha * denoised + (1 - alpha) * original
        enhanced = enhance(self.model, self.df_state, audio_in)
        mixed = self.alpha * enhanced + (1.0 - self.alpha) * audio_in

        return mixed.squeeze(0)