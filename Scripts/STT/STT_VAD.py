import os
import sys
import yaml
import pandas as pd
import time
import torchaudio
import re
from tqdm import tqdm
from glob import glob
from datetime import datetime
import torch


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from model.STT_Whisper_Large   import WhisperSTT as HF_WhisperSTT
from model.STT_Whisper_turbo   import WhisperSTT as Turbo_WhisperSTT
from model.DeepFilterNet       import DeepFilterNet
from model.VAD_SileroVAD       import SileroVAD


from utils.metrics       import normalize_text, calculate_wer, calculate_cer


def change_speed(waveform: torch.Tensor, sr: int, speed_factor: float) -> torch.Tensor:

    if speed_factor == 1.0:
        return waveform
    orig_freq = int(sr * speed_factor)
    return torchaudio.functional.resample(waveform, orig_freq, sr)

def load_stt_model(model_id: str):

    name = model_id.lower()
    if name == "openai/whisper-large-v3-turbo":         return Turbo_WhisperSTT(model_id=model_id)
    elif name == "openai/whisper-large-v3":               return HF_WhisperSTT(model_id=model_id)
    else:
        raise ValueError(f"지원하지 않는 모델: {model_id}")

def get_full_text_from_srt(srt_path: str) -> str:

    if not os.path.exists(srt_path):
        return ""

    content = ""
    for enc in ['utf-8', 'utf-16', 'utf-16-sig', 'cp949']:
        try:
            with open(srt_path, 'r', encoding=enc) as f:
                content = f.read().replace('\r\n', '\n')
            if content.strip():
                break
        except Exception:
            continue

    if not content:
        return ""

    texts = []
    try:
        for block in re.split(r'\n\s*\n', content.strip()):
            lines = [l.strip() for l in block.split('\n') if l.strip()]
            if len(lines) >= 3 and ' --> ' in lines[1]:
                texts.append(" ".join(lines[2:]))
    except Exception as ex:
        print(f"  [SRT 파싱 에러] {srt_path}: {ex}")

    return " ".join(texts).strip()

# ──────────────────────────────────────────────────────────────
# 메인 파이프라인 함수화
# ──────────────────────────────────────────────────────────────

def run_stt_pipeline(config_path=None, overrides=None, preloaded_models=None):
    if config_path is None:
        config_path = os.path.join(PROJECT_ROOT, "config", "endoscopy_stt.yaml")
    
    # ── 1. Config 로드 ──────────────────────────────────────────
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # overrides 적용
    if overrides:
        for key, value in overrides.items():
            if isinstance(value, dict) and key in config:
                config[key].update(value)
            else:
                config[key] = value

    wav_dir          = config['paths']['wav_dir']
    base_output_dir  = config['paths']['output_dir']

    # 상대 경로인 경우 PROJECT_ROOT 기준으로 절대 경로 변환
    if not os.path.isabs(wav_dir):
        wav_dir = os.path.join(PROJECT_ROOT, wav_dir)
    if not os.path.isabs(base_output_dir):
        base_output_dir = os.path.join(PROJECT_ROOT, base_output_dir)

    result_dir       = os.path.join(base_output_dir, "results")
    target_sr        = config['audio']['target_sr']
    os.makedirs(result_dir, exist_ok=True)

    stt_model_id = config['stt']['model_id']
    batch_size   = config['stt']['batch_size']
    stt_prompt   = config['stt'].get('initial_prompt', "")

    vad_cfg        = config.get('vad', {})
    vad_threshold  = vad_cfg.get('threshold', 0.3)
    vad_min_silence= vad_cfg.get('min_silence_duration_ms', 1500)
    vad_speech_pad = vad_cfg.get('speech_pad_ms', 300)

    chunk_cfg    = config.get('chunking', {})
    speed_factor = config['audio']['speed_factor']
    merge_limit  = chunk_cfg.get('merge_limit_sec', 28.0)

    df_cfg     = config.get('deepfilter', {})
    df_enabled = df_cfg.get('enabled', False)
    df_alpha   = df_cfg.get('alpha', 0.98)

    # ── 2. 파일 목록 조회 ───────────────────────────────────────
    wav_files = sorted(glob(os.path.join(wav_dir, "**/*.m4a"), recursive=True))
    if not wav_files:
        print(f"[ERROR] '{wav_dir}' 에서 m4a 파일을 찾을 수 없습니다.")
        return None

    wav_files = wav_files[:] # 원하는 만큼 슬라이싱 적용 (예: wav_files[:25])

    print(f"\n{'='*60}")
    print(f"  총 파일 수      : {len(wav_files)}")
    print(f"  STT 모델        : {stt_model_id}")
    print(f"  STT Batch Size  : {batch_size}")
    print(f"  VAD Threshold   : {vad_threshold}")
    print(f"  VAD Min Silence : {vad_min_silence} ms")

    print(f"  VAD Speech Pad  : {vad_speech_pad} ms")
    print(f"  DeepFilter      : {'ON (alpha=' + str(df_alpha) + ')' if df_enabled else 'OFF'}")
    print(f"  Speed Factor    : {speed_factor}x")
    print(f"  Merge Limit     : {merge_limit}s")
    print(f"{'='*60}\n")

    # ── 3. 모델 로드 ───────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if preloaded_models is not None:
        print(f"[1/3] Preloaded STT 모델 사용 중 ({stt_model_id} @ {device})...")
        stt = preloaded_models['stt']
        
        print("[2/3] Preloaded VAD 모델 사용 중...")
        vad = preloaded_models['vad']
        
        if df_enabled:
            print(f"[3/3] Preloaded DeepFilterNet 사용 중 (alpha={df_alpha})...")
            denoiser = preloaded_models.get('denoiser')
            if denoiser is not None:
                denoiser.alpha = df_alpha
            else:
                denoiser = DeepFilterNet(alpha=df_alpha)
        else:
            denoiser = None
            print("[3/3] DeepFilterNet: 비활성화")
    else:
        print(f"[1/3] STT 모델 로드 중 ({stt_model_id} @ {device})...")
        stt = load_stt_model(stt_model_id)

        print("[2/3] VAD 모델 로드 중...")
        vad = SileroVAD(use_gpu=False)

        denoiser = None
        if df_enabled:
            print(f"[3/3] DeepFilterNet 로드 중 (alpha={df_alpha})...")
            denoiser = DeepFilterNet(alpha=df_alpha)
        else:
            print("[3/3] DeepFilterNet: 비활성화")

    # ── 4. 파이프라인 실행 ─────────────────────────────────────
    all_file_records = []
    total_pipeline_start = time.time()

    for wav_path in tqdm(wav_files, desc="Processing Files"):
        filename = os.path.basename(wav_path)
        srt_path = os.path.splitext(wav_path)[0] + ".srt"
        file_start_time = time.time()

        # 정답 SRT 파일 전체 로드
        gt_full_text = get_full_text_from_srt(srt_path)

        # [Phase 1: 오디오 로드 및 VAD 청킹]
        vad_start_time = time.time()

        # 원본 오디오 로드
        wav_tensor = vad.load_audio(wav_path, sampling_rate=target_sr)
        if wav_tensor.dim() > 1:
            wav_tensor = wav_tensor.mean(dim=0)

        if wav_tensor.numel() == 0:
            tqdm.write(f"  [SKIP] 오디오 로드 실패: {filename}")
            continue

        original_duration = wav_tensor.shape[-1] / target_sr

        if denoiser is not None:
            wav_for_vad = denoiser.denoise(wav_tensor, sr=target_sr)
            if wav_for_vad.shape[-1] != wav_tensor.shape[-1]:
                min_len = min(wav_for_vad.shape[-1], wav_tensor.shape[-1])
                wav_for_vad = wav_for_vad[..., :min_len]
                wav_tensor  = wav_tensor[..., :min_len]
        else:
            wav_for_vad = wav_tensor

        # VAD 추출
        vad_timestamps = vad.get_timestamps(
            wav_for_vad,
            sampling_rate=target_sr,
            threshold=vad_threshold,
            min_silence_duration_ms=vad_min_silence,
            speech_pad_ms=vad_speech_pad
        )

        file_chunks = []
        current_chunks = []
        current_duration = 0.0

        def flush_chunks():
            """모인 청크를 병합하고 배속(Speed Factor)을 적용한 뒤 저장"""
            nonlocal current_chunks, current_duration
            if current_chunks:
                merged = torch.cat(current_chunks, dim=0)
                merged = change_speed(merged.unsqueeze(0), target_sr, speed_factor)
                file_chunks.append(merged.squeeze(0).numpy().copy())
                current_chunks = []
                current_duration = 0.0

        for ts in vad_timestamps:
            s_samp, e_samp = ts['start'], ts['end']
            dur = (e_samp - s_samp) / target_sr
            chunk = wav_tensor[s_samp:e_samp]

            if current_chunks and (current_duration + dur) > merge_limit:
                flush_chunks()

            current_chunks.append(chunk)
            current_duration += dur

        flush_chunks()
        vad_time_taken = time.time() - vad_start_time

        # [Phase 2: STT 추론]
        stt_start_time = time.time()
        pred_texts = []

        if file_chunks:
            # 배치 단위로 병렬 STT 처리
            for i in range(0, len(file_chunks), batch_size):
                batch_audio = file_chunks[i:i + batch_size]
                preds = stt.transcribe_batch(
                    audio_list=batch_audio,
                    initial_prompt=stt_prompt,
                    batch_size=batch_size
                )
                pred_texts.extend(preds)

        stt_time_taken = time.time() - stt_start_time

        # [Phase 3: 파일 단위 결과 통합 및 mWER / mCER 계산]
        full_prediction = " ".join(pred_texts).strip()
        total_time_taken = time.time() - file_start_time

        # RTF 계산
        rtf = total_time_taken / original_duration if original_duration > 0 else 0.0

        # 평가 계산 (텍스트 정규화 적용)
        gt_n = normalize_text(gt_full_text)
        pred_n = normalize_text(full_prediction)

        if gt_n:
            wer_val = calculate_wer(gt_n, pred_n)
            cer_val = calculate_cer(gt_n, pred_n)
        else:
            wer_val = "NA"
            cer_val = "NA"

        all_file_records.append({
            "File_Name": filename,
            "Audio_Duration_sec": round(original_duration, 2),
            "VAD_Time_sec": round(vad_time_taken, 2),
            "STT_Time_sec": round(stt_time_taken, 2),
            "Total_Time_sec": round(total_time_taken, 2),
            "RTF": round(rtf, 4),
            "Ground_Truth_Text": gt_full_text,
            "Prediction_Text": full_prediction,
            "WER": wer_val,
            "CER": cer_val,
            # 파라미터 로깅 추가
            "param_vad_threshold": vad_threshold,
            "param_vad_min_silence": vad_min_silence,

            "param_vad_speech_pad": vad_speech_pad,
            "param_speed_factor": speed_factor,
            "param_merge_limit": merge_limit,
            "param_df_alpha": df_alpha
        })

    # ── 5. 결과 저장 및 요약 출력 ──────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_model = stt_model_id.replace("/", "_")
    csv_path = os.path.join(result_dir, f"pipeline_stats_{safe_model}_{timestamp}.csv")

    df_results = pd.DataFrame(all_file_records)
    df_results.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # 통계 계산을 위한 유효 평가 필터링 (결측치 제외)
    eval_df = df_results[df_results["WER"] != "NA"].copy()

    total_pipeline_time = time.time() - total_pipeline_start
    total_audio_length = df_results['Audio_Duration_sec'].sum()
    avg_rtf = df_results['RTF'].mean()

    print(f"\n{'='*60}")
    print(f"  [파이프라인 & 파일 단위 평가 완료]")
    print(f"{'='*60}")
    print(f"  처리된 파일 수 : {len(all_file_records)} 개")
    print(f"  총 오디오 길이 : {total_audio_length:.2f} 초")
    print(f"  총 파이프라인 시간: {total_pipeline_time:.2f} 초")
    print(f"  평균 RTF       : {avg_rtf:.4f} (낮을수록 빠름)")

    if len(eval_df) > 0:
        avg_wer = eval_df["WER"].mean() * 100
        avg_cer = eval_df["CER"].mean() * 100
        print(f"  평균 WER      : {avg_wer:.2f}% (파일 단위 문맥 정렬 기반)")
        print(f"  평균 CER      : {avg_cer:.2f}%")
    else:
        print("  평가 가능한 정답(SRT) 데이터가 없습니다.")

    print(f"  결과 저장 경로 : {csv_path}")
    print(f"{'='*60}\n")

    return csv_path

if __name__ == "__main__":
    run_stt_pipeline()
