import re
import jiwer

import re
import jiwer

def normalize_text(text):
    text = text.lower()
    text = re.sub(r'\((.*?)\)/\((.*?)\)', r'\1', text)
    text = re.sub(r"\(.*?\)", "", text)
    text = re.sub(r"[^\w\s가-힣]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def calculate_wer(ground_truth, predict_text):

    if isinstance(ground_truth, list):
        gt_list, pt_list = [], []
        for gt, pt in zip(ground_truth, predict_text):
            norm_gt = normalize_text(gt)
            norm_pt = normalize_text(pt)

            if norm_gt:
                gt_list.append(norm_gt)
                pt_list.append(norm_pt)

        if not gt_list: return 0.0
        return jiwer.wer(gt_list, pt_list)


    else:
        gt = normalize_text(ground_truth)
        pt = normalize_text(predict_text)

        if not gt:
            return 0.0 if not pt else 1.0
        return jiwer.wer(gt, pt)

def calculate_cer(ground_truth, predict_text, remove_space=True):

    if isinstance(ground_truth, list):
        gt_list, pt_list = [], []
        for gt, pt in zip(ground_truth, predict_text):
            norm_gt = normalize_text(gt)
            norm_pt = normalize_text(pt)

            if remove_space:
                norm_gt = norm_gt.replace(" ", "")
                norm_pt = norm_pt.replace(" ", "")

            if norm_gt:
                gt_list.append(norm_gt)
                pt_list.append(norm_pt)

        if not gt_list: return 0.0
        return jiwer.cer(gt_list, pt_list)

    else:
        gt = normalize_text(ground_truth)
        pt = normalize_text(predict_text)

        if remove_space:
            gt = gt.replace(" ", "")
            pt = pt.replace(" ", "")

        if not gt:
            return 0.0 if not pt else 1.0
        return jiwer.cer(gt, pt)

