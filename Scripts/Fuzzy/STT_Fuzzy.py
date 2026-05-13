import os
import sys
import pandas as pd
from utils.fuzzy_dict import apply_nbest_fuzzy_matching
from utils.metrics import normalize_text, calculate_cer

# 1. 프로젝트 최상단 경로 추가
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

def apply_fuzzy_correction(csv_path):
    if not os.path.exists(csv_path):
        print(f"파일을 찾을 수 없습니다: {csv_path}")
        return None

    print(f"[{os.path.basename(csv_path)}] 파일을 불러옵니다...\n")
    df = pd.read_csv(csv_path)

    improved_count = 0
    results = []

    print("Fuzzy matching...")

    for index, row in df.iterrows():
        gt_raw = str(row.get('Ground_Truth_Text', ''))
        pred_raw = str(row.get('Prediction_Text', ''))

        pred_fuzzy, corrections = apply_nbest_fuzzy_matching(pred_raw, return_details=True)

        gt_clean = normalize_text(gt_raw)
        pred_raw_clean = normalize_text(pred_raw)
        pred_fuzzy_clean = normalize_text(pred_fuzzy)

        cer_before = calculate_cer(gt_clean, pred_raw_clean) if gt_clean else float('nan')
        cer_after = calculate_cer(gt_clean, pred_fuzzy_clean) if gt_clean else float('nan')

        is_improved = False
        if pd.notna(cer_before) and pd.notna(cer_after):
            if cer_after < cer_before:
                is_improved = "True"
                improved_count += 1
            elif cer_after == cer_before:
                is_improved = "Same"
            else:
                is_improved = "False"

        new_row = row.to_dict()
        for col in ['Note',"Ground_Truth_Clean",'Prediction_normalize', "WER", "CER"]:
            new_row.pop(col, None)
        new_row['Prediction_Fuzzy'] = pred_fuzzy
        new_row['CER_Before'] = cer_before
        new_row['CER_After'] = cer_after
        new_row['Improved'] = is_improved
        new_row['Correction_Log'] = ", ".join(corrections) if corrections else ""
        results.append(new_row)

    new_df = pd.DataFrame(results)

    cols = list(new_df.columns)
    eval_cols = ['Prediction_Text','Prediction_Fuzzy', 'CER_Before', 'CER_After', 'Improved', 'Correction_Log']
    front_cols = [c for c in cols if c not in eval_cols]
    new_df = new_df[front_cols + eval_cols]

    filename = os.path.basename(csv_path)

    base_dir = os.path.dirname(os.path.dirname(csv_path))
    after_fuzzy_dir = os.path.join(base_dir, "after_fuzzy")

    os.makedirs(after_fuzzy_dir, exist_ok=True)

    new_filename = filename.replace(".csv", "_fuzzy_evaluated.csv")
    out_csv_path = os.path.join(after_fuzzy_dir, new_filename)

    # 5. CSV 저장
    new_df.to_csv(out_csv_path, index=False, encoding="utf-8-sig")

    valid_df = new_df[new_df['CER_Before'].notna()].copy()
    if len(valid_df) > 0:
        mean_cer_before = valid_df['CER_Before'].mean() * 100
        mean_cer_after = valid_df['CER_After'].mean() * 100

        print(f" 총 세그먼트: {len(valid_df)} 개")
        print(f" 퍼지 적용 전 (원본) 평균 CER: {mean_cer_before:.2f}%")
        print(f" 퍼지 적용 후 (교정) 평균 CER: {mean_cer_after:.2f}%")
        print(f" 퍼지 매칭으로 성능이 개선된 구간: {improved_count} 개 ({(improved_count/len(valid_df))*100:.1f}%)")

    print(f"\n Fuzzy correction saved : {out_csv_path}")
    return out_csv_path

if __name__ == "__main__":

    sample_csv = os.path.join(PROJECT_ROOT, "")
    apply_fuzzy_correction(sample_csv)