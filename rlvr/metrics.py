"""Pass-at-k and paired, family-stratified intervals."""

import math
import random
from collections import defaultdict


def _is_valid_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_valid_int(n) and _is_valid_int(c) and _is_valid_int(k)):
        raise ValueError("n, c, k must be ints")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Must satisfy 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b, families must be dicts")
    if not a or set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("a, b, families must be non-empty and have the exact same keys")
    if not _is_valid_int(iters) or iters < 1:
        raise ValueError("iters must be a positive int")
    if not _is_valid_int(seed):
        raise ValueError("seed must be an int")

    by_family: dict[str, list[tuple[str, float]]] = defaultdict(list)
    total_delta = 0.0
    for row_id in a:
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("IDs must be non-empty strings")
        va, vb, fam = a[row_id], b[row_id], families[row_id]
        if not _is_finite_num(va) or not _is_finite_num(vb):
            raise ValueError("a and b values must be finite numbers")
        if not isinstance(fam, str) or not fam:
            raise ValueError("family names must be non-empty strings")
        delta = float(va - vb)
        total_delta += delta
        by_family[fam].append((row_id, delta))

    point_est = total_delta / len(a)

    family_deltas: list[list[float]] = []
    for fam in sorted(by_family.keys()):
        items = sorted(by_family[fam], key=lambda x: x[0])
        family_deltas.append([d for _, d in items])

    rng = random.Random(seed)
    boot_means: list[float] = []
    n_total = len(a)
    for _ in range(iters):
        s = 0.0
        for fam_d in family_deltas:
            m = len(fam_d)
            for _ in range(m):
                s += fam_d[rng.randrange(m)]
        boot_means.append(s / n_total)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (float(point_est), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not isinstance(k_list, (list, tuple)):
        raise ValueError("k_list must be a sequence")
    k_vals = list(k_list)
    if not all(_is_valid_int(k) and k >= 1 for k in k_vals) or len(set(k_vals)) != len(k_vals):
        raise ValueError("k_list must contain unique positive ints")

    if not rows:
        return {}

    by_ckpt_id: dict[tuple[str, str], list[dict]] = defaultdict(list)
    ckpt_id_family: dict[tuple[str, str], str] = {}
    ckpt_id_samples: dict[tuple[str, str], set[int]] = defaultdict(set)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        row_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not isinstance(ckpt, str) or not ckpt:
            raise ValueError("Invalid checkpoint")
        if not isinstance(fam, str) or not fam:
            raise ValueError("Invalid family")
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("Invalid id")
        if not _is_valid_int(sample_idx) or sample_idx < 0:
            raise ValueError("Invalid sample_idx")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, truncated must be bool")
        if not _is_valid_int(correct) or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if not _is_valid_int(length) or length < 0:
            raise ValueError("length must be non-negative int")

        key = (ckpt, row_id)
        if key in ckpt_id_family and ckpt_id_family[key] != fam:
            raise ValueError("Conflicting family for (checkpoint, id)")
        ckpt_id_family[key] = fam
        if sample_idx in ckpt_id_samples[key]:
            raise ValueError("Duplicate sample_idx for (checkpoint, id)")
        ckpt_id_samples[key].add(sample_idx)
        by_ckpt_id[key].append(row)

    by_ckpt: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for (ckpt, row_id), grp in by_ckpt_id.items():
        reg = [r for r in grp if not r["greedy"]]
        grd = [r for r in grp if r["greedy"]]
        if not reg or len(grd) != 1:
            raise ValueError("Each (checkpoint, id) must have >= 1 regular sample and exactly 1 greedy sample")
        for k in k_vals:
            if k > len(reg):
                raise ValueError("k exceeds number of regular samples")
        by_ckpt[ckpt][row_id] = grp

    def _agg(id_map: dict[str, list[dict]]) -> dict:
        n_ids = len(id_map)
        all_rows = [r for grp in id_map.values() for r in grp]
        n_all = len(all_rows)
        res: dict[str, object] = {}
        for k in k_vals:
            res[f"pass_at_{k}"] = float(
                sum(
                    pass_at_k(
                        len([r for r in grp if not r["greedy"]]),
                        sum(r["correct"] for r in grp if not r["greedy"]),
                        k,
                    )
                    for grp in id_map.values()
                )
                / n_ids
            )
        res["greedy_accuracy"] = float(
            sum(next(r["correct"] for r in grp if r["greedy"]) for grp in id_map.values()) / n_ids
        )
        res["format_rate"] = float(sum(1 for r in all_rows if r["formatted"]) / n_all)
        res["truncation_rate"] = float(sum(1 for r in all_rows if r["truncated"]) / n_all)
        res["mean_length"] = float(sum(r["length"] for r in all_rows) / n_all)
        return res

    out: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt.keys()):
        id_map = by_ckpt[ckpt]
        ckpt_res = _agg(id_map)
        fam_maps: dict[str, dict[str, list[dict]]] = defaultdict(dict)
        for row_id, grp in id_map.items():
            fam = grp[0]["family"]
            fam_maps[fam][row_id] = grp
        ckpt_res["by_family"] = {fam: _agg(fam_maps[fam]) for fam in sorted(fam_maps.keys())}
        out[ckpt] = ckpt_res

    return out
