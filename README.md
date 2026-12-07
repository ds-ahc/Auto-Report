# Auto Report: 내시경 음성 → 구조화 판독문 자동 생성

위내시경(EGD) 중 녹음한 음성을 EMR 판독문 형식(Eso / Sto / Duo / Imp)으로 변환하는 로컬 파이프라인입니다.

> 프리베노틱스 인턴 프로젝트 (2026.03 ~ 2026.07, 16주)
> 환자 음성·판독문 등 실제 데이터는 이 저장소에 포함하지 않습니다.

## 제약 조건

- 외부 API 없이 로컬 모델만 사용
- 8GB VRAM (RTX 5060)
- 보안 규정상 LLM은 국산 모델 사용

## 파이프라인

```mermaid
flowchart LR
    A[녹음] --> B[VAD<br/>Silero VAD]
    B --> C[STT<br/>Whisper + LoRA]
    C --> D[용어 교정<br/>Fuzzy Matching]
    D --> E[LLM<br/>EXAONE 3.5 7.8B]
    E --> F[판독문<br/>Eso/Sto/Duo/Imp]
```

| 단계 | 구성 | 핵심 처리 |
|---|---|---|
| VAD | Silero VAD | speech_pad 0.3s, 최대 28s 병합, 2s overlap |
| STT | Whisper + LoRA | 1.05배속, `condition_on_previous_text=False` |
| 교정 | 의학 용어 사전 | 자모 분해 후 유사도 80% 기준 매칭 |
| LLM | EXAONE 3.5 7.8B (Q4_K_M, llama-cpp-python) | 환각 억제, 음성 소견(negative finding) 보존, 시술 잡담 제거 |

### 출력 예시 (가상 데이터)

```text
Eso: free
Sto: Antrum, erosion
Duo: free
Imp: Erosive gastritis
```

## 데이터

- 실제 내시경 녹음에서 의사 발화만 직접 전사해 정답(GT) 구축
- LoRA 학습 클립: train 약 847 / validation 212
- 부족한 데이터는 TTS 의료 발화에 소음을 합성해 보강

## 성능

| 지표 | 값 | 조건 |
|---|---|---|
| CER | 약 13% | STT, 1.05배속 |
| mWER | 15.45% | STT, 1.05배속 |
| RTF | 0.055 | STT 단계 |
| 전체 처리 시간 | 녹음 길이의 약 10~20% | LLM 포함, 7분 녹음 기준 |

mWER(Medical Word Error Rate)는 관련 논문을 참고해 이 프로젝트에 맞게 정의한 의학 용어 중심 지표입니다.

## 주요 문제와 해결

- **VAD 평가 오류**: Recall 계산 버그와 TEN VAD 정렬 문제를 수정한 뒤 50개 파일, 10ms 프레임, ±200ms collar로 비교해 Silero VAD 선정
- **Whisper 환각**: zero-padding 구간에서 발생하는 환각 확인, 생성 파라미터로 대응
- **소형 LLM 전환**: Groq 70B 베이스라인에서 로컬 모델로 바꾼 뒤 구조 붕괴·환각이 발생해 프롬프트를 단계적으로 개선
- **재학습 파이프라인**: 신규 데이터를 녹음 단위로 분할해 데이터 누수 방지

## 한계

- 파인튜닝 데이터 양이 적음
- 최종 판독문 일치도는 정량 평가하지 못함 (육안 확인)
- 재학습 시 성능 하락 모델의 배포를 막는 검증 게이트 없음
- 의료진 검토를 전제로 한 초안 생성 도구임
