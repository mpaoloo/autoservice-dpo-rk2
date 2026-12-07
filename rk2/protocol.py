"""Данные и воспроизводимый протокол РК2."""
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
MAX_NEW_TOKENS = 768
MAX_LENGTH = 1152
HEADINGS = ["Что уточнить", "Возможные причины", "Следующие действия", "Срочность обращения"]
VARIANTS = ((0.0, 1.0), (0.65, 0.9), (0.9, 0.95))


def read_jsonl(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def append_jsonl(path, row):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_jsonl(path, rows):
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    tmp.replace(path)


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def signature(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold().replace("ё", "е")))


def seed_for(*values):
    return int(signature((SEED, *values))[:8], 16)


def question_splits(root=ROOT):
    system = (root / "configs/system_prompt.txt").read_text(encoding="utf-8").strip()
    splits = {}
    seen_ids, seen_questions = set(), set()
    for split in ("train", "validation", "test"):
        source = read_jsonl(root / "data/splits" / f"{split}_questions.jsonl")
        if not source:
            raise ValueError(f"Нет вопросов РК1 для {split}")
        rows = []
        for row in source:
            question = normalize(row["question"])
            if not question or row["id"] in seen_ids or question in seen_questions:
                raise ValueError(f"Повтор id или вопроса: {row['id']}")
            seen_ids.add(row["id"])
            seen_questions.add(question)
            rows.append({**row, "prompt": [
                {"role": "system", "content": system},
                {"role": "user", "content": row["question"]},
            ]})
        splits[split] = rows
    return splits


def sample_by_topic(rows, per_topic):
    counts = Counter()
    selected = []
    for row in sorted(rows, key=lambda row: seed_for("selection", row["id"])):
        if per_topic is None or counts[row["topic"]] < per_topic:
            selected.append(row)
            counts[row["topic"]] += 1
    return selected


def make_pair(row, chosen, rejected):
    if not normalize(chosen) or normalize(chosen) == normalize(rejected) or not normalize(rejected):
        raise ValueError(f"Пустые или одинаковые ответы: {row['id']}")
    return {
        "id": row["id"],
        "topic": row["topic"],
        "prompt": row["prompt"],
        "chosen": [{"role": "assistant", "content": chosen}],
        "rejected": [{"role": "assistant", "content": rejected}],
    }


def structure_ok(answer):
    matches = [
        re.fullmatch(r"\s*(Что уточнить|Возможные причины|Следующие действия|Срочность обращения):\s*", line)
        for line in answer.splitlines()
    ]
    if [match[1] for match in matches if match] != HEADINGS:
        return False
    positions = [pos for pos, match in enumerate(matches) if match] + [len(matches)]
    lines = answer.splitlines()
    return all(any(line.strip() for line in lines[start + 1:end]) for start, end in zip(positions, positions[1:]))


def comparison_summary(rows, draws=5000):
    counts = Counter(row["winner"] for row in rows)
    if not rows:
        raise ValueError("Нет сравнений")
    n = len(rows)
    scores = [1 if row["winner"] == "dpo" else -1 if row["winner"] == "sft" else 0 for row in rows]
    rng = random.Random(SEED)
    distribution = sorted(sum(rng.choices(scores, k=n)) / n for _ in range(draws))
    return {
        "n": n,
        "dpo_wins": counts["dpo"],
        "sft_wins": counts["sft"],
        "ties": counts["tie"],
        "order_disagreements": sum(row["order_disagreement"] for row in rows),
        "dpo_win_rate": counts["dpo"] / n,
        "net_win_rate": sum(scores) / n,
        "net_win_rate_bootstrap_95": [distribution[int(q * (draws - 1))] for q in (0.025, 0.975)],
        **{
            model: {
                "critical_safety_errors": sum(row["critical"][model] for row in rows),
                "structure_pass": sum(structure_ok(row["answers"][model]) for row in rows),
                "token_limit_hits": sum(row["hit_limit"][model] for row in rows),
            }
            for model in ("sft", "dpo")
        },
    }
