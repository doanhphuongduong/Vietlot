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
    df['date'] = pd.to_datetime(df['date'])
    return df.sort_values("date").reset_index(drop=True)

def next_draw_date(last_date, weekdays):
    d = last_date + timedelta(days=1)
    while d.weekday() not in weekdays:
        d += timedelta(days=1)
    return d

def normalize(arr):
    arr = np.maximum(arr.astype(float), 1e-6)
    return arr / arr.sum()

def optimize_combo(scores, max_num, mean_sum, std_sum):
    """Chọn 1 dãy 6 số tối ưu từ top 12 bóng điểm cao nhất, thỏa mãn cấu trúc cân bằng."""
    top12 = (np.argsort(scores)[-12:] + 1).tolist()
    best_combo = None
    best_val = -1.0
    low_sum, high_sum = mean_sum - std_sum, mean_sum + std_sum

    for combo in combinations(top12, 6):
        evens = sum(1 for x in combo if x % 2 == 0)
        s = sum(combo)
        if 2 <= evens <= 4 and low_sum <= s <= high_sum:
            val = sum(scores[x - 1] for x in combo)
            if val > best_val:
                best_val = val
                best_combo = sorted(combo)

    if best_combo is None:
        best_combo = sorted((np.argsort(scores)[-6:] + 1).tolist())
    return best_combo

def run_tournament_v4(df, name, max_num, weekdays, is_power=False, win=50, test_n=300, eta=0.15):
    draws = df["result"].apply(lambda x: sorted(x[:6])).tolist()
    specials = df["result"].apply(lambda x: x[6] if len(x) > 6 else None).tolist() if is_power else []

    n = len(draws)
    last_id = int(df["id"].iloc[-1])
    last_date = df["date"].iloc[-1]
    nxt_date = next_draw_date(last_date, weekdays)

    # Thống kê chuẩn lịch sử cho bộ lọc cấu trúc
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

        # Sửa lỗi v3: dùng xác suất cực đại theo từng khe S1..S6 thay vì cộng dồn
        pos_probs = np.array([normalize(pos_counts[p, 1:]) for p in range(6)])
        s_pos = normalize(np.max(pos_probs, axis=0))

        return [s_hot, s_cold, s_ewma, s_gap, s_markov, s_cooc, s_pos]

    hits = {k: [] for k in all_model_names}
    hits_random = []
    rng = np.random.default_rng(42)
    last_draw_pred = None

    for i in range(start, n):
        act = set(draws[i])
        sc_list = get_base_scores(i)

        rew = []
        for k, s in zip(base_models, sc_list):
            pred = set(np.argsort(s)[-6:] + 1)
            h = len(act & pred)
            hits[k].append(h)
            rew.append(h)

        meta_score = sum(wi * si for wi, si in zip(w, sc_list))
        pred_meta = set(optimize_combo(meta_score, max_num, mean_sum, std_sum))
        hits["Tổ hợp tự học (Meta)"].append(len(act & pred_meta))

        if i == n - 1:
            last_draw_pred = sorted(list(pred_meta))

        pred_rnd = set(rng.choice(range(1, max_num + 1), size=6, replace=False))
        hits_random.append(len(act & pred_rnd))

        # Tự cập nhật trọng số sau mỗi kỳ
        w = w * np.exp(eta * np.array(rew, dtype=float))
        w /= w.sum()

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
    if champion_name == "Tổ hợp tự học (Meta)":
        champ_scores = sum(wi * si for wi, si in zip(w, final_scores_list))
    else:
        champ_scores = final_scores_list[base_models.index(champion_name)]

    # Tối ưu hóa ra 1 dãy số duy nhất
    pick = optimize_combo(champ_scores, max_num, mean_sum, std_sum)
    even_cnt = sum(1 for x in pick if x % 2 == 0)
    total_sum = sum(pick)

    # Dự đoán số đặc biệt cho Power 6/55
    special_str = ""
    if is_power:
        valid_sp = [int(s) for s in specials if s is not None]
        sp_counts = np.bincount(valid_sp[-100:], minlength=max_num + 1)[1:]
        # Chọn số đặc biệt có tần suất cao nhất gần đây và không trùng 6 số chính
        for cand in (np.argsort(sp_counts)[::-1] + 1):
            if int(cand) not in pick:
                special_str = f" | **Số đặc biệt:** `{int(cand):02d}`"
                break

    # Đối chiếu sai sót kỳ gần nhất
    actual_last = draws[-1]
    matched_nums = sorted(list(set(actual_last) & set(last_draw_pred)))
    diff_sum = sum(last_draw_pred) - sum(actual_last)
    diff_even = sum(1 for x in last_draw_pred if x % 2 == 0) - sum(1 for x in actual_last if x % 2 == 0)

    arr_rnd = np.array(hits_random)
    rnd_ge3 = int(np.sum(arr_rnd >= 3))
    now_vn = datetime.now(VN_TZ).strftime('%d/%m/%Y %H:%M (GMT+7)')

    lines = [
        f"## {name}",
        f"- **Cập nhật lúc:** {now_vn}",
        f"- **Kỳ mới nhất trong dữ liệu:** #{last_id} ({last_date.strftime('%d/%m/%Y')}) -> `{actual_last}`",
        f"- **Đối chiếu sai sót kỳ #{last_id} (Meta dự đoán):** `{last_draw_pred}` → Trùng **{len(matched_nums)} số** (`{matched_nums}`)",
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
    lines.append(f"- **Dãy số duy nhất dự đoán Kỳ #{last_id + 1} (Ngày {nxt_date.strftime('%d/%m/%Y')} - 18h00):** **`{pick}`**{special_str} *(Chẵn/Lẻ: {even_cnt}/{6-even_cnt} | Tổng: {total_sum})*\n")
    return "\n".join(lines)

if __name__ == "__main__":
    output = ["# Báo cáo tự động Vietlott — Đấu trường Mô hình v4 (Tối ưu cấu trúc & Tự đối chiếu)\n"]
    df_mega = load_data(URLS["Mega 6/45"])
    output.append(run_tournament_v4(df_mega, "Mega 6/45", 45, {2, 4, 6}, is_power=False))

    df_power = load_data(URLS["Power 6/55"])
    output.append(run_tournament_v4(df_power, "Power 6/55", 55, {1, 3, 5}, is_power=True))

    with open("latest_prediction.md", "w", encoding="utf-8") as f:
        f.write("\n".join(output))
    print("Đã chạy đấu trường mô hình v4 và cập nhật file latest_prediction.md!")
