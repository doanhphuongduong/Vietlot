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
        pos_scaled = np.array([p / max(p.max(), 1e-9) for p in pos_probs])
        s_pos = normalize(np.max(pos_scaled, axis=0))

        return [s_hot, s_cold, s_ewma, s_gap, s_markov, s_cooc, s_pos]

    hits = {k: [] for k in all_model_names}
    hits_random = []
    rng = np.random.default_rng(42)

    last_audit_model = None
    last_audit_pred = None

    for i in range(start, n):
        act = set(draws[i])
        sc_list = get_base_scores(i)
        preds_this_round = {}

        rew = []
        for k, s in zip(base_models, sc_list):
            if k == "Vị trí (S1->S6)":
                pred_list = pick_by_position(pos_counts)
            else:
                pred_list = sorted((np.argsort(s)[-6:] + 1).tolist())
            preds_this_round[k] = pred_list
            h = len(act & set(pred_list))
            hits[k].append(h)
            rew.append(h)

        meta_score = sum(wi * si for wi, si in zip(w, sc_list))
        pred_meta_list = optimize_combo(meta_score, mean_sum, std_sum)
        preds_this_round["Tổ hợp tự học (Meta)"] = pred_meta_list
        hits["Tổ hợp tự học (Meta)"].append(len(act & set(pred_meta_list)))

        # Ghi nhận đúng dự đoán của Champion (tính đến trước kỳ cuối) để đối chiếu sai sót trung thực
        if i == n - 1:
            if len(hits["Tổ hợp tự học (Meta)"]) > 1:
                prev_rank = sorted(
                    all_model_names,
                    key=lambda m: (np.mean(hits[m][:-1]), int(np.sum(np.array(hits[m][:-1]) >= 3))),
                    reverse=True
                )
                last_audit_model = prev_rank[0]
            else:
                last_audit_model = "Tổ hợp tự học (Meta)"
            last_audit_pred = preds_this_round[last_audit_model]

        pred_rnd = set(rng.choice(range(1, max_num + 1), size=6, replace=False))
        hits_random.append(len(act & pred_rnd))

        # Fixed-Share Multiplicative Weights: học mượt, chống sụp đổ trọng số về 0%
        w = w * np.exp(eta * np.array(rew, dtype=float))
        w /= w.sum()
        w = 0.95 * w + 0.05 / len(base_models)

        # Cập nhật dữ liệu thực tế kỳ i
        d = draws[i]
        ewma *= decay
        for pos_idx, num in enumerate(d):
            ewma[num] += 1.0
            pos_counts[pos_idx, num] += 1
            last_seen[num] = i
            for b in d:
                if num != b:
                    cooc[num, b] += 1
        for a in draws[i - 1]:
            for b in d:
                trans[a, b] += 1

    # Xếp hạng toàn bộ 8 mô hình
    actual_test_n = n - start
    ranking = []
    for k in all_model_names:
        arr = np.array(hits[k])
        ranking.append((k, arr.mean(), int(np.sum(arr >= 3)), int(arr.max())))
    ranking.sort(key=lambda x: (x[1], x[2]), reverse=True)

    champion_name = ranking[0][0]
    final_scores_list = get_base_scores(n)
    if champion_name == "Vị trí (S1->S6)":
        # Dùng điểm vị trí đã chuẩn hóa từng khe kết hợp bộ lọc cấu trúc
        champ_scores = final_scores_list[base_models.index("Vị trí (S1->S6)")]
    elif champion_name == "Tổ hợp tự học (Meta)":
        champ_scores = sum(wi * si for wi, si in zip(w, final_scores_list))
    else:
        champ_scores = final_scores_list[base_models.index(champion_name)]

    pick = optimize_combo(champ_scores, mean_sum, std_sum)
    even_cnt = sum(1 for x in pick if x % 2 == 0)
    total_sum = sum(pick)
    tens_cnt = len(set(x // 10 for x in pick))

    # Dự đoán số đặc biệt cho Power 6/55 bằng EWMA (ưu tiên xu hướng gần đây, tránh trùng 6 số chính)
    actual_sp_str = ""
    special_str = ""
    if is_power:
        valid_sp = [int(s) for s in specials if pd.notna(s)]
        if specials and pd.notna(specials[-1]):
            actual_sp_str = f" | ĐB: `{int(specials[-1]):02d}`"
        if valid_sp:
            sp_ewma = np.zeros(max_num + 1)
            for sp in valid_sp:
                sp_ewma *= 0.97
                sp_ewma[sp] += 1.0
            for cand in (np.argsort(sp_ewma[1:])[::-1] + 1):
                if int(cand) not in pick:
                    special_str = f" | **Số đặc biệt:** `{int(cand):02d}`"
                    break

    # Đối chiếu sai sót kỳ gần nhất
    actual_last = draws[-1]
    matched_nums = sorted(list(set(actual_last) & set(last_audit_pred)))
    diff_sum = sum(last_audit_pred) - sum(actual_last)
    diff_even = sum(1 for x in last_audit_pred if x % 2 == 0) - sum(1 for x in actual_last if x % 2 == 0)

    arr_rnd = np.array(hits_random)
    rnd_ge3 = int(np.sum(arr_rnd >= 3))
    now_vn = datetime.now(VN_TZ).strftime('%d/%m/%Y %H:%M (GMT+7)')

    lines = [
        f"## {name}",
        f"- **Cập nhật lúc:** {now_vn}",
        f"- **Kỳ mới nhất trong dữ liệu:** #{last_id} ({last_date.strftime('%d/%m/%Y')}) -> `{fmt_nums(actual_last)}`{actual_sp_str}",
        f"- **Đối chiếu sai sót kỳ #{last_id} (Champion trước kỳ: {last_audit_model}):** `{fmt_nums(last_audit_pred)}` → Trùng **{len(matched_nums)} số** (`{fmt_nums(matched_nums)}`)",
        f"  - *Phân tích lệch:* Lệch tổng `{diff_sum:+d}` điểm | Lệch số chẵn `{diff_even:+d}` bóng.\n",
        f"### Bảng xếp hạng hiệu suất ({actual_test_n} kỳ gần nhất)",
        f"| Hạng | Mô hình | TB bóng trúng | Trúng >= 3 số | Cao nhất |",
        f"| :---: | :--- | :---: | :---: | :---: |"
    ]
    for idx_r, (m_name, mean_h, ge3, max_h) in enumerate(ranking, 1):
        lines.append(f"| {idx_r} | **{m_name}** | `{mean_h:.4f}` | `{ge3}/{actual_test_n}` ({ge3/actual_test_n*100:.2f}%) | `{max_h}` |")
    lines.append(f"| *Đối chứng* | *Ngẫu nhiên (Quick Pick)* | `{arr_rnd.mean():.4f}` | `{rnd_ge3}/{actual_test_n}` ({rnd_ge3/actual_test_n*100:.2f}%) | `{int(arr_rnd.max())}` |\n")

    lines.append(f"- **Trọng số tự học hiện tại:** " + ", ".join([f"{k}: `{wi*100:.1f}%`" for k, wi in zip(base_models, w)]))
    lines.append(f"- **Mô hình Tối ưu nhất (Champion):** **`{champion_name}`**")
    lines.append(f"- **Dãy số duy nhất dự đoán Kỳ #{last_id + 1} (Ngày {nxt_date.strftime('%d/%m/%Y')} - 18h00):** **`{fmt_nums(pick)}`**{special_str} *(Chẵn/Lẻ: {even_cnt}/{6-even_cnt} | Tổng: {total_sum} | Phủ {tens_cnt} nhóm chục)*\n")
    return "\n".join(lines)

if __name__ == "__main__":
    output = ["# Báo cáo tự động Vietlott — Đấu trường Mô hình v5 (Hoàn chỉnh Mega & Power)\n"]
    df_mega = load_data(URLS["Mega 6/45"])
    output.append(run_tournament_v5(df_mega, "Mega 6/45", 45, {2, 4, 6}, is_power=False))

    df_power = load_data(URLS["Power 6/55"])
    output.append(run_tournament_v5(df_power, "Power 6/55", 55, {1, 3, 5}, is_power=True))

    with open("latest_prediction.md", "w", encoding="utf-8") as f:
        f.write("\n".join(output))
    print("Đã chạy đấu trường mô hình v5 và cập nhật file latest_prediction.md!")
