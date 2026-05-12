import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

class WhisperSTT:
    def __init__(self, model_id="openai/whisper-large-v3", use_gpu=True):
        self.device = "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"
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
            chunk_length_s = 30
            # stride_length_s=5, 청크 간 겹침
        )


    def transcribe_batch(self, audio_list, initial_prompt="", batch_size=32):
        generate_kwargs = {
            "task": "transcribe",
            "language": "ko",
            "condition_on_prev_tokens": False,
            "no_repeat_ngram_size": 5,
            "temperature": 0.0, #(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),  # 폴백 활성화
            #"repetition_penalty": 1.1,
        }


        if initial_prompt:
            prompt_ids = self.processor.get_prompt_ids(initial_prompt, return_tensors="pt").to(self.device)
            generate_kwargs["prompt_ids"] = prompt_ids

        outputs = self.pipe(
            audio_list,
            batch_size=batch_size,
            generate_kwargs=generate_kwargs,
            return_timestamps=True
        )

        with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=False, enable_mem_efficient=True):
            outputs = self.pipe(
                audio_list,
                batch_size=batch_size,
                generate_kwargs=generate_kwargs,
                return_timestamps=True
            )

        if isinstance(outputs, dict):
            outputs = [outputs]

        results = [out["text"].strip() for out in outputs]
        return results