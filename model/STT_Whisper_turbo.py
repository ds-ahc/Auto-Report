import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline


class WhisperSTT:
    def __init__(self, model_id="openai/whisper-large-v3-turbo", use_gpu=True):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16

        self.processor = AutoProcessor.from_pretrained(model_id)

        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            attn_implementation="sdpa"
        )
        self.model.to(self.device)

        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model,
            tokenizer=self.processor.tokenizer,
            feature_extractor=self.processor.feature_extractor,
            torch_dtype=self.dtype,
            device=0 if self.device == "cuda" else -1,
            chunk_length_s=30
        )
        chunk_length_s = 30

    def transcribe_batch(self, audio_list, initial_prompt="", batch_size=16):
        generate_kwargs = {
            "task": "transcribe",
            "language": "ko",
            "condition_on_prev_tokens": False,
            "no_repeat_ngram_size": 5 ,
            "temperature": 0.0
        }

        #"suppress_tokens": [],
        #"compression_ratio_threshold": 1.8,  # 텍스트가 비정상적으로 반복 억제
        #"logprob_threshold": -0.8,
        #"no_speech_threshold": 0.6 #음성 구간 판단
        #"repetition_penalty" : 1.2,

        if initial_prompt:
                # Whisper 모델이 문맥을 파악하도록 프롬프트를 ID로 변환
            prompt_ids = self.processor.get_prompt_ids(initial_prompt, return_tensors="pt").to(self.device)
            generate_kwargs["prompt_ids"] = prompt_ids

        outputs = self.pipe(
                audio_list,
                batch_size=batch_size,
                generate_kwargs=generate_kwargs,
                return_timestamps = True
        )
        #chunk_length_s = 30

        results = [out["text"].strip() for out in outputs]
        return results

