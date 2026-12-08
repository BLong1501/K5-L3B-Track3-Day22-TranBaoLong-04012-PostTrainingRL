"""Split tasks and calibrate offline group sampling."""

import json
import math
from collections import defaultdict

from rlvr.prompting import prompt_hash


def _is_valid_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_valid_finite_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr must be a str")

    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "+*()":
            tokens.append(("OP" if ch in "+*" else ch, ch))
            i += 1
            continue
        if ch == "-":
            prev_is_expr_end = bool(tokens) and tokens[-1][0] in ("NUM", ")")
            if not prev_is_expr_end and i + 1 < n and "0" <= expr[i + 1] <= "9":
                j = i + 1
                while j < n and "0" <= expr[j] <= "9":
                    j += 1
                tokens.append(("NUM", str(int(expr[i:j]))))
                i = j
            else:
                tokens.append(("OP", "-"))
                i += 1
            continue
        if "0" <= ch <= "9":
            j = i
            while j < n and "0" <= expr[j] <= "9":
                j += 1
            tokens.append(("NUM", str(int(expr[i:j]))))
            i = j
            continue
        raise ValueError(f"Invalid character in expression: {ch!r}")

    if not tokens:
        raise ValueError("Empty expression")

    pos = 0

    def _advance() -> None:
        nonlocal pos
        pos += 1

    def parse_expr() -> str:
        node = parse_term()
        while pos < len(tokens) and tokens[pos] in (("OP", "+"), ("OP", "-")):
            op = tokens[pos][1]
            _advance()
            right = parse_term()
            if op == "+":
                a, b = (node, right) if node <= right else (right, node)
                node = f"({a}+{b})"
            else:
                node = f"({node}-{right})"
        return node

    def parse_term() -> str:
        node = parse_factor()
        while pos < len(tokens) and tokens[pos] == ("OP", "*"):
            _advance()
            right = parse_factor()
            a, b = (node, right) if node <= right else (right, node)
            node = f"({a}*{b})"
        return node

    def parse_factor() -> str:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("Unexpected end of expression")
        tok_type, tok_val = tokens[pos]
        if tok_type == "NUM":
            pos += 1
            return tok_val
        if tok_type == "(":
            pos += 1
            inner = parse_expr()
            if pos >= len(tokens) or tokens[pos][0] != ")":
                raise ValueError("Missing closing parenthesis")
            pos += 1
            return inner
        raise ValueError(f"Unexpected token: {tok_val!r}")

    result = parse_expr()
    if pos != len(tokens):
        raise ValueError("Unexpected trailing tokens")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list) or not isinstance(heldout_families, (tuple, list, set)):
        raise ValueError("Invalid arguments")
    heldout_set = set()
    for fam in heldout_families:
        if not isinstance(fam, str) or not fam:
            raise ValueError("Invalid heldout family")
        heldout_set.add(fam)

    valid_splits = {"train_pool", "dev", "heldout"}
    split_priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    prepared = []

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Row must be a dict")
        row_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")

        if not isinstance(row_id, str) or not row_id:
            raise ValueError("Invalid id")
        if not isinstance(family, str) or not family:
            raise ValueError("Invalid family")
        if not isinstance(expr, str):
            raise ValueError("Invalid expr")
        if not isinstance(prompt, list) or not prompt:
            raise ValueError("Invalid prompt")
        if split not in valid_splits:
            raise ValueError(f"Invalid split: {split!r}")

        target_split = "heldout" if family in heldout_set else split
        if family not in heldout_set and target_split == "heldout":
            raise ValueError(f"Non-heldout family {family!r} cannot have split 'heldout'")

        try:
            fp = expr_fingerprint(expr)
        except TypeError as exc:
            raise ValueError("Invalid expr") from exc

        ph = prompt_hash(prompt)
        canon_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        prepared.append((row_id, split_priority[target_split], canon_json, target_split, ph, fp, row))

    prepared.sort(key=lambda x: (x[0], x[1], x[2]))

    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()
    out: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}

    for row_id, _, _, target_split, ph, fp, row in prepared:
        if row_id in seen_ids or ph in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(ph)
        seen_fps.add(fp)
        out[target_split].append(row)

    return out


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if not _is_valid_finite_num(p) or not (0.0 <= p <= 1.0):
        raise ValueError("p must be a finite number in [0, 1]")
    if not _is_valid_int(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    return float(p ** G + (1.0 - p) ** G)


def _validate_passrates(passrates: list[dict]) -> dict[str, int]:
    if not isinstance(passrates, list):
        raise ValueError("passrates must be a list")
    id_to_c: dict[str, int] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Passrate row must be a dict")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("Invalid id")
        if row_id in id_to_c:
            raise ValueError(f"Duplicate id: {row_id!r}")
        if not isinstance(family, str) or not family:
            raise ValueError("Invalid family")
        if not _is_valid_int(c) or not (0 <= c <= 8):
            raise ValueError("Invalid c")
        if "n" in row:
            n_val = row["n"]
            if not _is_valid_int(n_val) or n_val != 8:
                raise ValueError("Invalid n")
        id_to_c[row_id] = c
    return id_to_c


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_valid_int(n) or n < 0:
        raise ValueError("n must be a non-negative int")
    if not _is_valid_int(lo) or not _is_valid_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo and hi must satisfy 0 <= lo <= hi <= 8")
    if not isinstance(per_family, bool):
        raise ValueError("per_family must be bool")

    _validate_passrates(passrates)

    eligible = [row for row in passrates if lo <= row["c"] <= hi]
    eligible.sort(key=lambda r: (abs(r["c"] - 4), r["id"]))

    if len(eligible) < n:
        raise ValueError("Not enough eligible rows")
    if n == 0:
        return []
    if not per_family:
        return [r["id"] for r in eligible[:n]]

    by_family: dict[str, list[str]] = defaultdict(list)
    for r in eligible:
        by_family[r["family"]].append(r["id"])

    families = sorted(by_family.keys())
    indices = {fam: 0 for fam in families}
    selected: list[str] = []
    while len(selected) < n:
        for fam in families:
            idx = indices[fam]
            if idx < len(by_family[fam]):
                selected.append(by_family[fam][idx])
                indices[fam] = idx + 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_valid_int(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    if not isinstance(ids, list):
        raise ValueError("ids must be a list")

    id_to_c = _validate_passrates(passrates)

    seen_req: set[str] = set()
    for req_id in ids:
        if not isinstance(req_id, str) or not req_id:
            raise ValueError("Invalid id in ids")
        if req_id in seen_req:
            raise ValueError(f"Duplicate id in ids: {req_id!r}")
        if req_id not in id_to_c:
            raise ValueError(f"Missing id: {req_id!r}")
        seen_req.add(req_id)

    if not ids:
        return 0.0

    total = sum(zero_std_prob(id_to_c[req_id] / 8.0, G) for req_id in ids)
    return float(total / len(ids))
