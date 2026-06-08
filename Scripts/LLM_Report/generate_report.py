import yaml
import os
import pandas as pd
from tqdm import tqdm
from datetime import datetime

# ==========================================
# 설정 파일 로드
# ==========================================
def load_config(config_path="../../config/llm_config.yaml"):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # 상대 경로를 절대 경로로 변환 (스크립트 실행 위치 무관하게)
    abs_config_path = os.path.normpath(os.path.join(script_dir, config_path))
    
    if not os.path.exists(abs_config_path):
        abs_config_path = "/home/venotics/ahc/config/llm_config.yaml"

    with open(abs_config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

# ==========================================
# 모델 초기화 (llama.cpp 또는 transformers)
# ==========================================
def initialize_model(config):
    active_model_name = config['active_model']
    model_info = config['models'][active_model_name]
    engine = model_info['engine']
    
    print(f"[{active_model_name.upper()}] 모델 로딩 시작. 엔진: {engine}")
    
    if engine == 'llama.cpp':
        try:
            from llama_cpp import Llama
        except ImportError:
            raise ImportError("llama-cpp-python 라이브러리가 필요합니다. 'pip install llama-cpp-python'을 실행해주세요.")
            
        model_path = model_info['model_path']
        if not os.path.isabs(model_path):
            model_path = os.path.join("/home/venotics/ahc", model_path)
            
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"GGUF 모델 파일을 찾을 수 없습니다: {model_path}\n"
                                    f"huggingface-cli download {model_info['repo_id']} [파일명.gguf] --local-dir LLM_models/ 로 다운로드해주세요.")
            
        print(f"모델 파일 경로: {model_path}")
        llm = Llama(
            model_path=model_path,
            n_gpu_layers=model_info['parameters'].get('n_gpu_layers', -1), # -1이면 전부 GPU
            n_ctx=8192, # 컨텍스트 길이 (필요시 조절)
            verbose=False
        )
        return {"engine": engine, "model": llm, "info": model_info}
        
    elif engine == 'transformers':
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        except ImportError:
            raise ImportError("transformers, torch, bitsandbytes 라이브러리가 필요합니다.")
            
        repo_id = model_info['repo_id']
        quantization = model_info.get('quantization', None)
        
        tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
        
        # 8GB VRAM 환경을 위한 4-bit 양자화 설정
        if quantization == "4bit":
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16
            )
            print("4-bit 양자화(BitsAndBytes)를 적용하여 모델을 로드합니다...")
            model = AutoModelForCausalLM.from_pretrained(
                repo_id,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                repo_id,
                device_map="auto",
                torch_dtype=torch.float16,
                trust_remote_code=True
            )
            
        return {"engine": engine, "model": model, "tokenizer": tokenizer, "info": model_info}
    else:
        raise ValueError(f"지원하지 않는 엔진입니다: {engine}")

# ==========================================
# 추론 (텍스트 생성) 함수
# ==========================================
def generate_text(model_dict, system_prompt, user_text):
    engine = model_dict['engine']
    info = model_dict['info']
    
    if engine == 'llama.cpp':
        llm = model_dict['model']
        # EXAONE(llama.cpp)의 경우 Chat format 적용
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"입력: {user_text}\n출력:"}
        ]
        response = llm.create_chat_completion(
            messages=messages,
            temperature=info['parameters'].get('temperature', 0.1),
            top_p=info['parameters'].get('top_p', 0.9),
            max_tokens=info['parameters'].get('max_tokens', 256)
        )
        return response['choices'][0]['message']['content'].strip()
        
    elif engine == 'transformers':
        model = model_dict['model']
        tokenizer = model_dict['tokenizer']
        
        # HyperCLOVA, Midm 용 Chat template (모델별 템플릿 차이가 있을 수 있음, 기본 템플릿 사용)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"입력: {user_text}\n출력:"}
        ]
        
        # Tokenizer에 apply_chat_template이 있는 경우
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
            text_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            # 기본 프롬프트 형태 (필요에 따라 각 모델에 맞게 수정)
            text_prompt = f"System: {system_prompt}\nUser: 입력: {user_text}\n출력:\nAssistant: "

        inputs = tokenizer(text_prompt, return_tensors="pt").to(model.device)
        
        outputs = model.generate(
            **inputs,
            max_new_tokens=info['parameters'].get('max_tokens', 256),
            temperature=max(info['parameters'].get('temperature', 0.1), 0.01), # transformers는 temp=0 불가 (do_sample=False로 대체해야 함)
            top_p=info['parameters'].get('top_p', 0.9),
            do_sample=True if info['parameters'].get('temperature', 0.1) > 0 else False,
            pad_token_id=tokenizer.eos_token_id
        )
        
        # 입력 프롬프트를 제외한 생성된 텍스트만 추출
        input_length = inputs.input_ids.shape[1]
        generated_tokens = outputs[0][input_length:]
        result_text = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        return result_text

# ==========================================
# 메인 실행부
# ==========================================
def main():
    config = load_config()
    
    # 데이터 경로
    input_csv = config['paths']['input_csv']
    excel_gt_path = config['paths']['excel_gt_path']
    output_dir = config['paths']['output_dir']
    
    # 프롬프트 로드
    prompt_path = config['prompt'].get('system_prompt_path', 'prompts/few_shot_baseline_prompt.md')
    script_dir = os.path.dirname(os.path.abspath(__file__))
    abs_prompt_path = os.path.normpath(os.path.join(script_dir, "../../", prompt_path))
    
    if not os.path.exists(abs_prompt_path):
        abs_prompt_path = os.path.join("/home/venotics/ahc", prompt_path)
        
    with open(abs_prompt_path, 'r', encoding='utf-8') as f:
        system_prompt = f.read()
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 정답 데이터(GT) 로드
    print(f"정답 데이터 로드 중: {excel_gt_path}")
    gt_df = pd.read_excel(excel_gt_path)
    gt_map = gt_df.set_index('patient_deidentified_id')['egd_report_text'].to_dict()

    # 2. 입력 데이터(Fuzzy 평가 완료된 CSV) 로드
    print(f"입력 데이터 로드 중: {input_csv}")
    df = pd.read_csv(input_csv)
    
    import re
    def extract_v_num(filename):
        match = re.search(r'(V\d+)', str(filename))
        return match.group(1) if match else None

    df['v_number'] = df['File_Name'].apply(extract_v_num)

    test_df = df.copy()

    print("파일(v_number) 단위로 세그먼트를 병합합니다...")

    # 순서 정렬
    if 'Segment_Index' in test_df.columns:
        test_df = test_df.sort_values(by=['v_number', 'Segment_Index'])
    else:
        test_df = test_df.sort_values(by=['v_number'])

    # LLM_Checked CSV인지 확인하여 입력 텍스트 컬럼 결정
    input_text_col = 'Prediction_LLM' if 'Prediction_LLM' in test_df.columns else 'Prediction_Fuzzy'
    print(f"사용할 입력 텍스트 컬럼: {input_text_col}")

    # 파일별 그룹화
    if test_df.empty:
        print(f"[Error] No data found.")
        return

    agg_dict = {
        input_text_col: lambda x: ' '.join(x.dropna().astype(str)),
        'File_Name': 'first'
    }
    if 'TP' in test_df.columns:
        agg_dict['TP'] = 'sum'

    grouped_df = test_df.groupby('v_number').agg(agg_dict).reset_index()

    print(f"총 {len(grouped_df)}개의 통합된 파일 처리 예정")

    # 3. 모델 로드
    model_dict = initialize_model(config)
    
    import time
    llm_results = []
    total_inference_time = 0
    inference_count = 0
    
    # 4. 추론 루프
    for index, row in tqdm(grouped_df.iterrows(), total=len(grouped_df), desc=f"Generating with {config['active_model']}"):
        v_num = row['v_number']
        merged_input_text = str(row[input_text_col])
        inference_time = 0

        if not merged_input_text or merged_input_text.lower() == 'nan':
            generated_report = "내용 없음"
        else:
            try:
                start_time = time.time()
                generated_report = generate_text(model_dict, system_prompt, merged_input_text)
                inference_time = time.time() - start_time
                total_inference_time += inference_time
                inference_count += 1
            except Exception as e:
                generated_report = f"추론 오류: {e}"

        llm_results.append({
            'Original_File': row['File_Name'],
            'v_number': v_num,
            'Merged_Fuzzy_Text': merged_input_text,
            'Actual_GT': gt_map.get(v_num, "정답 없음"),
            'LLM_Structured_Report': generated_report,
            'Inference_Time_Sec': round(inference_time, 2),
            'Total_TP': row.get('TP', 0)
        })

    # 5. 결과 저장
    results_df = pd.DataFrame(llm_results)
    
    print("\n[샘플 결과 출력]")
    for i, r in results_df.head(2).iterrows():
        print(f"파일: {r['v_number']}")
        print(f"■ 입력: {r['Merged_Fuzzy_Text']}")
        print(f"■ 출력:\n{r['LLM_Structured_Report']}")
        print(f"소요 시간: {r['Inference_Time_Sec']} 초")
        print("-" * 50)
        
    if inference_count > 0:
        avg_time = total_inference_time / inference_count
        print(f"\n[{config['active_model'].upper()}] 평균 추론 시간: {avg_time:.2f} 초/건 (총 {inference_count}건 처리)")
        
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_filename = f"structuring_result_{config['active_model']}_{timestamp}.csv"
    out_csv = os.path.join(output_dir, out_filename)
    
    results_df.to_csv(out_csv, index=False, encoding='utf-8-sig')
    print(f"\n결과 저장 완료: {out_csv}")

if __name__ == "__main__":
    main()