import os
import sys
import pandas as pd
import re
import json
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)


def load_target_terms():
    path = os.path.join(PROJECT_ROOT, "config", "target_medical_terms.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

TARGET_MEDICAL_TERMS = load_target_terms()


def calculate_wer_details(ref_seq, hyp_seq):
    r = ref_seq.split()
    h = hyp_seq.split()
    n_ref = len(r)
    n_hyp = len(h)

    if n_ref == 0 and n_hyp == 0: return 0.0, 0, 0, 0, 0
    if n_ref == 0: return float('inf'), n_hyp, 0, 0, 0

    d = [[0] * (n_hyp + 1) for _ in range(n_ref + 1)]
    for i in range(n_ref + 1): d[i][0] = i
    for j in range(n_hyp + 1): d[0][j] = j

    for i in range(1, n_ref + 1):
        for j in range(1, n_hyp + 1):
            if r[i - 1] == h[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                d[i][j] = min(d[i - 1][j - 1] + 1, d[i][j - 1] + 1, d[i - 1][j] + 1)

    i, j = n_ref, n_hyp
    ins, dele, sub = 0, 0, 0

    while i > 0 or j > 0:
        if i > 0 and j > 0 and r[i - 1] == h[j - 1]:
            i -= 1; j -= 1
        elif i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + 1:
            sub += 1; i -= 1; j -= 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            dele += 1; i -= 1
        else:
            ins += 1; j -= 1

    wer = (ins + dele + sub) / n_ref
    return wer, ins, dele, sub, n_ref


def extract_strict_sequence(text, target_list):

    if not isinstance(text, str): return ""
    text_lower = text.lower()
    mask = [False] * len(text_lower)
    found_items = []

    # 긴 단어 우선 매칭
    sorted_terms = sorted(target_list, key=len, reverse=True)

    for term in sorted_terms:
        term_lower = term.lower()
        if re.match(r'^[a-z0-9 ]+$', term_lower):
            pattern = r'(?<![a-z0-9])' + re.escape(term_lower) + r'(?![a-z0-9])'
        else:
            pattern = re.escape(term_lower)

        for match in re.finditer(pattern, text_lower):
            start, end = match.start(), match.end()
            if any(mask[start:end]): continue
            for i in range(start, end): mask[i] = True

            found_items.append({
                "start": start,
                "word": term.lower() # 항상 소문자로 정규화하여 저장
            })

    found_items.sort(key=lambda x: x["start"])
    return " ".join([item["word"] for item in found_items])

def save_evaluation_plots(tp, fp, fn, precision, recall, f1, save_dir):


    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['axes.unicode_minus'] = False

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    cm = np.array([[tp, fn],
                   [fp, 0]])

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['Pred O (STT Detected)', 'Pred X (STT Missed)'],
                yticklabels=['Actual O (GT Exists)', 'Actual X (GT None)'],
                annot_kws={"size": 16})

    axes[0].set_title('Medical Terms Confusion Matrix', fontsize=16, pad=15)
    axes[0].set_xlabel('Prediction (STT Output)', fontsize=12)
    axes[0].set_ylabel('Ground Truth (Actual Voice)', fontsize=12)


    metrics_names = ['Precision', 'Recall', 'F1-Score']
    metrics_values = [precision, recall, f1]

    bars = axes[1].bar(metrics_names, metrics_values, color=['#4c72b0', '#55a868', '#c44e52'])
    axes[1].set_ylim(0, 1.1)
    axes[1].set_title('Evaluation Metrics', fontsize=16, pad=15)

    for bar in bars:
        yval = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2, yval + 0.02,
                     f'{yval:.3f}', ha='center', va='bottom', fontsize=14, fontweight='bold')

    plt.tight_layout()

    save_path = os.path.join(save_dir, 'evaluation_metrics_report.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    return save_path
def evaluate_mwer(input_csv_path):
    if not os.path.exists(input_csv_path):
        print(f"[Error] File not found: {input_csv_path}")
        return

    print(f"[Process] Strict Objective Evaluation for {os.path.basename(input_csv_path)}...\n")
    df = pd.read_csv(input_csv_path)

    results = []

    for index, row in df.iterrows():
        gt_raw = str(row.get('Ground_Truth_Text', ''))
        pred_fuzzy = str(row.get('Prediction_Fuzzy', ''))

        # 엄격한 리스트 기반 시퀀스 추출
        gt_final = extract_strict_sequence(gt_raw, TARGET_MEDICAL_TERMS)
        pred_final = extract_strict_sequence(pred_fuzzy, TARGET_MEDICAL_TERMS)

        tp, fp, fn, tn, mwer = 0, 0, 0, 0, float('nan')
        ins, dele, sub = 0, 0, 0

        if not gt_final and not pred_final:
            tn = 1; mwer = 0.0
        elif not gt_final and pred_final:
            fp = len(pred_final.split())
            ins = fp
            mwer = float('inf')
        else:
            mwer, ins, dele, sub, n_words = calculate_wer_details(gt_final, pred_final)
            tp = n_words - dele - sub
            fp = ins + sub   # sub을 FP에도 추가
            fn = dele + sub  # sub은 FN 유지

        new_row = row.to_dict()
        new_row['GT_mWER_Seq'] = gt_final
        new_row['Pred_mWER_Seq'] = pred_final
        new_row['mWER'] = mwer
        new_row['TP'] = tp
        new_row['FP'] = fp
        new_row['FN'] = fn
        new_row['TN'] = tn
        new_row['Ins'] = ins
        new_row['Dele'] = dele
        new_row['Sub'] = sub
        results.append(new_row)


    new_df = pd.DataFrame(results)

    target_cols = [
        'File_Name', 'Ground_Truth_Text',
        'Prediction_Text', 'Prediction_Fuzzy', 'CER_Before', 'CER_After',
        'GT_mWER_Seq', 'Pred_mWER_Seq', 'mWER', 'TP', 'FP', 'FN', 'TN', 'Ins', 'Dele', 'Sub'
    ]


    final_cols = [col for col in target_cols if col in new_df.columns]

    new_df = new_df[final_cols]

    out_csv_path = input_csv_path.replace(".csv", "_mwer_evaluated.csv")
    new_df.to_csv(out_csv_path, index=False, encoding="utf-8-sig")

    total_tp = new_df['TP'].sum()
    total_fp = new_df['FP'].sum()
    total_fn = new_df['FN'].sum()
    total_gt = total_tp + total_fn

    total_ins = new_df['Ins'].sum()
    total_dele = new_df['Dele'].sum()
    total_sub = new_df['Sub'].sum()

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    overall_mwer = (total_ins + total_dele + total_sub) / total_gt if total_gt > 0 else 0

    print("-" * 50)
    print(" [Strict Objective mWER Evaluation Report]")
    print("-" * 50)
    print(f"Total Segments Evaluated : {len(df)}")
    print(f"Total Ground Truth Terms : {total_gt}")
    print(f"True Positives (TP)      : {total_tp}")
    print(f"False Positives (FP)     : {total_fp}")
    print(f"False Negatives (FN)     : {total_fn}")
    print("-" * 50)
    print(f"Precision                : {precision:.4f}")
    print(f"Recall                   : {recall:.4f}")
    print(f"F1-Score                 : {f1:.4f}")
    print(f"Overall mWER             : {overall_mwer:.4f}")
    print("-" * 50 + "\n")

    save_dir = os.path.dirname(out_csv_path)
    img_path = save_evaluation_plots(total_tp, total_fp, total_fn, precision, recall, f1, save_dir)
    print(f"[Success] 평가 메트릭스 시각화 이미지가 저장되었습니다: \n -> {img_path}")

    return overall_mwer

if __name__ == "__main__":
    sample_csv = os.path.join(PROJECT_ROOT, "")
    evaluate_mwer(sample_csv)