import re, sys
sys.path.insert(0, "artifacts/file_generation/ttl=63d/output")
import generate_showrunner_dataset as gsd

SECTIONS = [
    "=== 01_CONCEPT_LOCK ===",
    "=== 02_ELEVENLABS_COLD_OPEN ===",
    "=== 03_SUNO_LYRICS ===",
    "=== 04_SUNO_STYLE ===",
    "=== 05_ELEVENLABS_PAYOFF ===",
    "=== 06_VISUAL_AND_LYRIC_STYLE ===",
    "=== 07_TEACHING_LAYER ===",
]

def extract_sections(text):
    out = {}
    for i, hdr in enumerate(SECTIONS):
        idx = text.find(hdr)
        if idx == -1:
            return None
        start = idx + len(hdr)
        end = len(text)
        if i + 1 < len(SECTIONS):
            nxt = text.find(SECTIONS[i + 1], start)
            if nxt == -1:
                return None
            end = nxt
        out[hdr] = text[start:end].strip()
    return out

def has_word_run(text, max_consec=2):
    words = re.findall(r"[a-zA-Z0-9']+", text.lower())
    run = 1
    for i in range(1, len(words)):
        if words[i] == words[i - 1]:
            run += 1
            if run > max_consec:
                return True
        else:
            run = 1
    return False

def jaccard(a, b):
    sa = set(re.findall(r"[a-z0-9']+", a.lower()))
    sb = set(re.findall(r"[a-z0-9']+", b.lower()))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)

def score_v13_grpo(dossier_text, output_text, stop_reason="stop"):
    # Strip any trailing special tokens
    clean = re.sub(r"<\|.*?\|>", "", output_text).strip()
    base = gsd.score_showrunner_output(dossier_text, clean)
    secs = extract_sections(clean)
    if secs is None:
        return {"reward": 0.0, "base_reward": base.reward, "details": {"all_7": False}}

    reward = 0.0
    details = {}

    # 1. Clean stop + all 7 sections (0.15)
    clean_stop = (stop_reason == "stop")
    details["all_7_and_stop"] = clean_stop
    reward += 0.15 if clean_stop else 0.03

    # 2. Cold open strict: 22-40 words, no YAML keys, no [Spoken] tag (0.20)
    co = secs["=== 02_ELEVENLABS_COLD_OPEN ==="]
    co_words = len(re.findall(r"\b\w+(?:'\w+)?\b", co))
    co_no_yaml = not any(k in co.lower() for k in ["target_duration:", "bed_cue:", "script:", "[spoken]"])
    if 22 <= co_words <= 40 and co_no_yaml:
        reward += 0.20
        details["cold_open"] = f"ok({co_words}w)"
    elif 18 <= co_words <= 48 and co_no_yaml:
        reward += 0.08
        details["cold_open"] = f"near({co_words}w)"
    else:
        details["cold_open"] = f"miss({co_words}w,no_yaml={co_no_yaml})"

    # 3. Payoff strict + distinct from cold open (0.15)
    po = secs["=== 05_ELEVENLABS_PAYOFF ==="]
    po_words = len(re.findall(r"\b\w+(?:'\w+)?\b", po))
    po_no_yaml = not any(k in po.lower() for k in ["target_duration:", "bed_cue:", "script:", "[spoken]"])
    sim = jaccard(co, po)
    if 18 <= po_words <= 45 and po_no_yaml and sim < 0.45:
        reward += 0.15
        details["payoff"] = f"ok({po_words}w,sim={sim:.2f})"
    elif 15 <= po_words <= 55 and po_no_yaml and sim < 0.65:
        reward += 0.06
        details["payoff"] = f"near({po_words}w,sim={sim:.2f})"
    else:
        details["payoff"] = f"miss({po_words}w,sim={sim:.2f})"

    # 4. Suno lyrics structure & anti-loop (0.20)
    lyr = secs["=== 03_SUNO_LYRICS ==="]
    lyr_lines = [l.strip().lower() for l in lyr.splitlines() if l.strip() and not l.strip().startswith("[") and not l.strip().startswith("(")]
    # Check for consecutive identical lyric lines > 2 or any 3+ consecutive identical words
    max_line_run = 1
    cur = 1
    for i in range(1, len(lyr_lines)):
        if lyr_lines[i] == lyr_lines[i - 1]:
            cur += 1
            max_line_run = max(max_line_run, cur)
        else:
            cur = 1
    # Check unique line ratio in lyrics
    uniq_ratio = len(set(lyr_lines)) / max(1, len(lyr_lines))
    no_loop_all = (not has_word_run(clean, 2)) and (max_line_run <= 2) and (uniq_ratio >= 0.45)
    if base.checks.get("suno_structure") and no_loop_all:
        reward += 0.20
        details["lyrics_no_loop"] = f"ok(uniq={uniq_ratio:.2f})"
    elif base.checks.get("suno_structure") and not has_word_run(clean, 2):
        reward += 0.10
        details["lyrics_no_loop"] = f"near(run={max_line_run},uniq={uniq_ratio:.2f})"
    else:
        details["lyrics_no_loop"] = f"miss(word_run={has_word_run(clean,2)},run={max_line_run},uniq={uniq_ratio:.2f})"

    # 5. Suno style clean & non-repetitive (0.10)
    sty = secs["=== 04_SUNO_STYLE ==="]
    sty_words = re.findall(r"[a-zA-Z0-9'-]+", sty.lower())
    from collections import Counter
    max_sty_freq = max(Counter(sty_words).values()) if sty_words else 0
    sty_ok = base.checks.get("suno_style_clean") and base.checks.get("no_ai_cliches") and (max_sty_freq <= 2) and (len(sty_words) <= 40)
    if sty_ok:
        reward += 0.10
        details["style_clean"] = "ok"
    else:
        details["style_clean"] = f"miss(freq={max_sty_freq},w={len(sty_words)},base={base.checks.get('suno_style_clean')})"

    # 6. Section 07 exact 7-column Markdown table with [L#] citations (0.20)
    tbl = secs["=== 07_TEACHING_LAYER ==="]
    tlines = [l.strip() for l in tbl.splitlines() if l.strip().startswith("|")]
    col_counts = [len([c for c in l.strip("|").split("|")]) for l in tlines]
    data_rows = [l for l in tlines[2:] if re.search(r"\[L\d+\]", l)] if len(tlines) >= 3 else []
    exact_7col = bool(col_counts) and all(c == 7 for c in col_counts) and len(data_rows) >= 5
    if exact_7col and base.checks.get("teaching_table_grounded"):
        reward += 0.20
        details["table_7col"] = f"ok({len(data_rows)}rows)"
    elif base.checks.get("teaching_table_grounded"):
        reward += 0.08
        details["table_7col"] = f"near(cols={set(col_counts)},lrows={len(data_rows)})"
    else:
        details["table_7col"] = f"miss(cols={set(col_counts)},lrows={len(data_rows)})"

    return {
        "reward": round(reward, 4),
        "base_reward": round(base.reward, 4),
        "details": details,
    }
