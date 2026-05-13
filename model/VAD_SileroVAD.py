import librosa
import torch


# /home/ubuntu/ahc/py/model/VAD_SileroVAD.py

class SileroVAD:
    def __init__(self, use_gpu=True):
        self.device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")

        self.model, self.utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=True
        )
        self.model = self.model.to(self.device)

        utils = self.utils

        self.get_speech_timestamps = utils[0]
        self.save_audio = utils[1]
        self.read_audio = utils[2]
        self.VADIterator = utils[3]
        self.collect_chunks = utils[4]

    def load_audio(self, file_path, sampling_rate=16000):
        try:
            wav, _ = librosa.load(file_path, sr=sampling_rate, mono=True)
            wav_tensor = torch.from_numpy(wav).contiguous()
            return wav_tensor
        except Exception as e:
            print(f" failed load librosa ({file_path}): {e}")
            return torch.zeros(1)

    def get_timestamps(self, wav_tensor, sampling_rate=16000,
                       threshold=0.5,  # 음성 판단 임계값
                       min_silence_duration_ms= 400 ,
                       min_speech_duration_ms=150, #문장 끝남 기준
                       speech_pad_ms= 300 ,  #앞뒤 여백. Whisper 앞글자 짤림 방지

                       max_seconds=30):

        wav_tensor = wav_tensor.contiguous().to(self.device)

        raw_timestamps = self.get_speech_timestamps(
            wav_tensor,
            self.model,
            sampling_rate=sampling_rate,
            threshold=threshold,
            min_silence_duration_ms=min_silence_duration_ms,
            min_speech_duration_ms=min_speech_duration_ms,
            speech_pad_ms=speech_pad_ms  # 앞뒤 100ms씩 여유
        )

        max_seconds = 28.0
        max_samples = int(max_seconds * sampling_rate)

        refined_timestamps = []

        # 30초 초과 시 분할
        for ts in raw_timestamps:
            start = ts['start']
            end = ts['end']
            duration = end - start

            if duration > max_samples:
                print(f"VAD: Exceeds {max_seconds}s. Splitting with overlap.")
                overlap_samples = int(2.0 * sampling_rate) #2초식 앞뒤로 오버랩 (단어 중간에 잘림 방지)

                current_start = start
                while current_start < end:
                    current_end = min(current_start + max_samples, end)
                    refined_timestamps.append({'start': current_start, 'end': current_end})

                    # 다음 시작점을 현재 끝점보다 앞당겨서 겹치게
                    current_start = current_end - overlap_samples

                    if current_end == end:
                        break
            else:
                refined_timestamps.append(ts)

        return refined_timestamps

    def get_audio_chunks(self, wav_tensor, timestamps):
        chunks = []
        for ts in timestamps:
            chunk = wav_tensor[ts['start']:ts['end']]
            chunks.append(chunk)
        return chunks

    def save_chunks(self, wav_tensor, timestamps, prefix="chunk"):
        for i, ts in enumerate(timestamps):
            if wav_tensor.dim() == 2:
                chunk = wav_tensor[:, ts['start']:ts['end']]
            else:
                chunk = wav_tensor[ts['start']:ts['end']]

            file_name = f"{prefix}_{i}.wav"
            self.save_audio(file_name, chunk.unsqueeze(0) if chunk.dim() == 1 else chunk, sampling_rate=16000)
