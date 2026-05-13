import re
import difflib
import unicodedata
import json
import os


DICT_PATH = os.path.join(os.path.dirname(__file__), '..', 'config', 'medical_dict.json')

def load_medical_dict_v2():

    if os.path.exists(DICT_PATH):
        try:
            with open(DICT_PATH, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, dict) and "fuzzy_mappings" in data:
                    return data

                return {"fuzzy_mappings": data, "mwer_eval_ignore": []}
        except Exception as e:
            print(f"Error loading medical dict: {e}")
            
    return {"fuzzy_mappings": {}, "mwer_eval_ignore": []}

# 엔진에서 사용할 매핑 데이터만 로드
V2_FULL_DATA = load_medical_dict_v2()
MEDICAL_DICT = V2_FULL_DATA["fuzzy_mappings"]
MWER_IGNORE_LIST = V2_FULL_DATA.get("mwer_eval_ignore", [])

def load_medical_dict():

    return MEDICAL_DICT

def decompose_text(text):

    return unicodedata.normalize('NFD', text.lower()) # 한글 자소 분리, 영어 대소문자 무시

def apply_nbest_fuzzy_matching(nbest_texts, return_details=False):
    tail_pattern = re.compile(r'(의|에서|로|으로|가|이|은|는|을|를|하고|입니다|하겠습니다|할게요|도|만)$')

    if isinstance(nbest_texts, str):
        nbest_texts = [nbest_texts]

    max_matches = -1
    final_corrected_text = nbest_texts[0]
    final_corrections = []

    for text in nbest_texts:
        current_corrections = []

        for dict_key, correct_term in MEDICAL_DICT.items():
            if " " in dict_key:
                safe_term = correct_term.replace(" ", "_")
                pattern = re.compile(re.escape(dict_key), re.IGNORECASE)
                new_text, num_subs = pattern.subn(safe_term, text)
                if num_subs > 0:
                    current_corrections.append(f"'{dict_key}'->'{correct_term}'")
                text = new_text

        words = text.split()
        corrected_words = []
        match_count = 0

        for word in words:
            stripped_word = tail_pattern.sub('', word)
            match_found = False

            # 1) 100% 매칭
            for dict_key, correct_term in MEDICAL_DICT.items():
                if dict_key.lower() == stripped_word.lower() or dict_key.lower() == word.lower():
                    tail = word[len(stripped_word):]
                    corrected_words.append(correct_term + tail)
                    match_count += 1
                    match_found = True
                    if stripped_word != correct_term:
                        current_corrections.append(f"'{stripped_word}'->'{correct_term}'")
                    break

            # 2) 자소 분리 + difflib 퍼지 매칭 검사
            if not match_found:

                if "_" in stripped_word:
                    corrected_words.append(word)
                    match_count += 1
                    continue

                best_dict_match = None
                highest_similarity = 0.0

                decomp_stripped = decompose_text(stripped_word) #자소분리

                for dict_key in MEDICAL_DICT.keys():
                    decomp_dict = decompose_text(dict_key)

                    similarity = difflib.SequenceMatcher(None, decomp_stripped, decomp_dict).ratio()

                    if similarity > highest_similarity:
                        highest_similarity = similarity
                        best_dict_match = dict_key

                # 유사도 70% 이상 교정
                if highest_similarity >= 0.7:
                    tail = word[len(stripped_word):]
                    corrected_term = MEDICAL_DICT[best_dict_match]
                    corrected_words.append(corrected_term + tail)
                    match_count += 1
                    match_found = True
                    if stripped_word != corrected_term:
                        current_corrections.append(f"'{stripped_word}'->'{corrected_term}'(fuzzy)")

            if not match_found:
                corrected_words.append(word)

        if match_count > max_matches:
            max_matches = match_count
            final_corrected_text = " ".join(corrected_words).replace("_", " ")
            final_corrections = current_corrections

    if return_details:
        return final_corrected_text, final_corrections
    return final_corrected_text