import pandas as pd
import numpy as np
import requests
import io
from itertools import combinations
from datetime import timedelta, datetime, timezone

VN_TZ = timezone(timedelta(hours=7))

URLS = {
    "Mega 6/45": "https://raw.githubusercontent.com/vietvudanh/vietlott-data/main/data/power645.jsonl",
    "Power 6/55": "https://raw.githubusercontent.com/vietvudanh/vietlott-data/main/data/power655.jsonl"
}

def load_data(url):
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    df = pd.read_json(io.StringIO(r.text), lines=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["id"]).sort_values("date").reset_index(drop=True)
    return df

def next_draw_date(last_date, weekdays):
    d = last_date + timedelta(days=1)
    while d.weekday() not in weekdays:
        d += timedelta(days=1)
    return d

def normalize(arr):
    arr = np.maximum(arr.astype(float), 1e-6)
    return arr / arr.sum()

def fmt_nums(nums):
    return "[" + ", ".join(f"{int(x):02d}" for x in nums) + "]"

def max_consecutive(combo):
    best = cur = 1
    for i in range(1, len(combo)):
        if combo[i] == combo[i - 1] + 1:
            cur += 1
            best = max(best, cur)
        else:
            cur = 1
    return best

def optimize_combo(scores, mean_sum, std_sum):
    """Chọn 1 dãy 6 số tối ưu từ top 14 bóng: cân bằng Chẵn/Lẻ, Tổng, trải >=3 nhóm chục, tối đa 2 số liên tiếp."""
    top_pool = (np.argsort(scores)[-14:] + 1).tolist()
    low_sum, high_sum = mean_sum - std_sum, mean_sum + std_sum

    best_strict, val_strict = None, -1.0
    best_relaxed, val_relaxed = None, -1.0

    for combo in combinations(top_pool, 6):
        c = sorted(combo)
        evens = sum(1 for x in c if x % 2 == 0)
        s = sum(c)
        if not (2 <= evens <= 4 and low_sum <= s <= high_sum):
            continue

        val = sum(scores[x - 1] for x in c)
        tens_groups = len(set(x // 10 for x in c))
        consec = max_consecutive(c)

        if tens_groups >= 3 and consec <= 2:
            if val > val_strict:
                val_strict, best_strict = val, c
        elif val > val_relaxed:
            val_relaxed, best_relaxed = val, c

    if best_strict is not None:
        return best_strict
    if best_relaxed is not None:
        return best_relaxed
    return sorted((np.argsort(scores)[-6:] + 1).tolist())

def pick_by_position(pos_counts):
    """Chọn 1 bóng xác suất cao nhất cho từng khe S1..S6 (không trùng lặp), đảm bảo trải đều tự nhiên."""
    chosen = []
    used = set()
    for p in range(6):
        order = np.argsort(pos_counts[p, 1:])[::-1] + 1
        for num in order:
            n_int = int(num)
            if n_int not in used:
                chosen.append(n_int)
                used.add(n_int)
                break
    return sorted(chosen)

def run_tournament_v5(df, name, max_num, weekdays, is_power=False, win=50, test_n=300, eta=0.06):
    draws = df["result"].apply(lambda x: sorted(int(v) for v in x[:6])).tolist()
    specials = (
        df["result"].apply(lambda x: int(x[6]) if isinstance(x, list) and len(x) > 6 and pd.notna(x[6]) else None).tolist()
        if is_power else []
    )

    n = len(draws)
    last_id = int(df["id"].iloc[-1])
    last_date = df["date"].iloc[-1]
    nxt_date = next_draw_date(last_date, weekdays)

    all_sums = [sum(d) for d in draws]
    mean_sum, std_sum = float(np.mean(all_sums)), float(np.std(all_sums))

    base_models = [
        "Nóng (50k)",
        "Lạnh (50k)",
        "EWMA (Suy giảm)",
        "Số gan (Gap)",
        "Markov (t->t+1)",
        "Cặp số (Co-occur)",
        "Vị trí (S1->S6)"
    ]
    all_model_names = base_models + ["Tổ hợp tự học (Meta)"]
    w = np.ones(len(base_models)) / len(base_models)

    trans = np.zeros((max_num + 1, max_num + 1))
    cooc = np.zeros((max_num + 1, max_num + 1))
    pos_counts = np.zeros((6, max_num + 1))
    ewma = np.zeros(max_num + 1)
    last_seen = np.full(max_num + 1, -1)
    decay = 0.96

    start = max(win, n - test_n)
    for i in range(start):
        d = draws[i]
        ewma *= decay
        for pos_idx, num in enumerate(d):
            ewma[num] += 1.0
            pos_counts[pos_idx, num] += 1
            last_seen[num] = i
            for b in d:
                if num != b:
                    cooc[num, b] += 1
        if i > 0:
            for a in draws[i - 1]:
                for b in d:
                    trans[a, b] += 1

    def get_base_scores(idx):
        cw = np.bincount([x for d in draws[idx - win:idx] for x in d], minlength=max_num + 1)[1:].astype(float)
        s_hot = normalize(cw)
        s_cold = normalize(1.0 / (cw + 1.0))
        s_ewma = normalize(ewma[1:])

        gaps = np.array([idx - 1 - last_seen[num] for num in range(1, max_num + 1)], dtype=float)
        s_gap = normalize(gaps + 1.0)

        prev_draw = draws[idx - 1]
        s_markov = normalize(np.sum(trans[prev_draw, 1:], axis=0))
        s_cooc = normalize(np.sum(cooc[prev_draw, 1:], axis=0))

        # Chuẩn hóa từng khe S1..S6 về đỉnh = 1.0 để khe giữa không bị khe biên đè bẹp
        pos_probs = np.array([normalize(pos_counts[p, 1:]) for p in range(6)])
        pos_scaled = np.array([p / max(p.
