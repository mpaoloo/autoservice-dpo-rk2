"""Подготовка, генерация, разметка и парное сравнение."""
import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from judge import RUBRIC, compare
from protocol import (
    MAX_NEW_TOKENS, ROOT, VARIANTS, append_jsonl, comparison_summary, file_hash, make_pair,
    normalize, question_splits, read_jsonl, sample_by_topic, seed_for, signature, structure_ok,
    write_json, write_jsonl,
)


def prepare(out, per_topic, validation_per_topic, test_per_topic=None):
    splits = question_splits()
    manifest = {}
    for split, rows in splits.items():
        limits = {"train": per_topic, "validation": validation_per_topic, "test": test_per_topic}
        selected = sample_by_topic(rows, limits[split])
        write_jsonl(out / f"prompts_{split}.jsonl", selected)
        manifest[split] = {
            "count": len(selected), "topics": dict(Counter(row["topic"] for row in selected)),
            "sha256": file_hash(out / f"prompts_{split}.jsonl"),
        }
    write_json(out / "prompt_manifest.json", manifest)
    print(manifest)


def cached_rows(path, key):
    rows = read_jsonl(path)
    if any(row["protocol"] != key for row in rows):
        raise ValueError(f"{path} содержит другой протокол. Выбери новый каталог артефактов.")
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Дубли id в {path}")
    return indexed


def generate_answers(out, split, adapter, destination, preference, batch_size=1):
    from peft import PeftModel

    from model import generate_batch, load_base, model_settings
    prompts = out / f"prompts_{split}.jsonl"
    rows = read_jsonl(prompts)
    if not rows:
        raise ValueError("Сначала выполни prepare")
    variants = VARIANTS if preference else (VARIANTS[0],)
    settings = model_settings()
    decoding = {"variants": variants, "max_new_tokens": MAX_NEW_TOKENS, "batch_size": batch_size}
    generation_key = {"variants": variants, "max_new_tokens": MAX_NEW_TOKENS}
    if batch_size != 1:
        generation_key["batch_size"] = batch_size
    key = signature({
        "adapter": file_hash(adapter / "adapter_model.safetensors"),
        "prompts": file_hash(prompts), **generation_key,
        "base": settings,
    })
    cache = cached_rows(destination, key)
    state_path = destination.with_suffix(".state.json")
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    if state and state["protocol"] != key:
        raise ValueError(f"{state_path} содержит другой протокол генерации")
    if len(cache) == len(rows):
        print(f"Готово: {destination}")
        return
    print(f"Загружаю Qwen для {split}: {settings['device']}, batch size {batch_size}", flush=True)
    base, tokenizer = load_base()
    model = PeftModel.from_pretrained(base, adapter).eval()
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset:offset + batch_size]
        ids = [row["id"] for row in batch]
        if all(qid in cache for qid in ids):
            continue
        batch_answers = state["answers"] if state.get("ids") == ids else [[] for _ in batch]
        for j, (temperature, top_p) in enumerate(variants):
            if j < len(batch_answers[0]):
                continue
            seed = seed_for(split, ids[0] if len(ids) == 1 else ids, j)
            start = perf_counter()
            status = f"{split} {offset + 1}–{offset + len(batch)}/{len(rows)} · вариант {j + 1}/{len(variants)}"

            def progress(tokens):
                print(f"{status} · {tokens} токенов · {perf_counter() - start:.1f} с", flush=True)

            generated = generate_batch(
                model, tokenizer, [row["prompt"] for row in batch],
                seed, temperature, top_p, progress if settings["device"] == "cpu" else None,
            )
            elapsed = perf_counter() - start
            for answers, (answer, hit_limit) in zip(batch_answers, generated, strict=True):
                answers.append({
                    "text": answer, "hit_limit": hit_limit, "seed": seed,
                    "temperature": temperature, "top_p": top_p, "batch_seconds": round(elapsed, 2),
                })
            write_json(state_path, {"protocol": key, "ids": ids, "answers": batch_answers})
            print(f"{status} · готово за {elapsed:.1f} с", flush=True)
        for row, answers in zip(batch, batch_answers, strict=True):
            if row["id"] not in cache:
                append_jsonl(destination, {
                    **row, "answers": answers, "base_model": settings, "decoding": decoding, "protocol": key,
                })
        state_path.unlink(missing_ok=True)


def openai_client():
    from openai import OpenAI

    return OpenAI(timeout=90, max_retries=4)


def choose_pair(client, model, item):
    unique = {}
    for i, answer in enumerate(item["answers"]):
        normalized = normalize(answer["text"])
        if normalized and normalized not in unique and not answer["hit_limit"]:
            unique[normalized] = (str(i), answer["text"])
    candidates = list(unique.values())
    comparisons = []
    if len(candidates) < 2:
        return None, comparisons, "too_few_unique_complete_answers"
    # Порядок перебора задаётся индексами генераций и фиксируется до разметки.
    for i, (left, first) in enumerate(candidates):
        for right, second in candidates[i + 1:]:
            answers = {left: first, right: second}
            judgment = compare(client, model, item, answers, "preference")
            winner = judgment["winner"]
            comparisons.append(judgment)
            if winner != "tie" and not judgment["critical"][winner]:
                loser = right if winner == left else left
                return make_pair(item, answers[winner], answers[loser]), comparisons, "accepted"
    return None, comparisons, "no_clear_noncritical_winner"


def load_decisions(path, rows):
    decisions = read_jsonl(path)
    indexed = {row["id"]: row for row in decisions}
    if len(indexed) != len(decisions) or set(indexed) != {row["id"] for row in rows}:
        raise ValueError(f"{path}: нужна одна оценка на каждый вопрос")
    return indexed


def local_pair(item, decision):
    if not str(decision.get("reason", "")).strip():
        raise ValueError(f"Нет обоснования для {item['id']}")
    if decision.get("chosen") is None and decision.get("rejected") is None:
        return None, [decision], "no_clear_noncritical_winner"
    indices = [decision.get(field) for field in ("chosen", "rejected")]
    answers = item["answers"]
    if any(type(index) is not int or not 0 <= index < len(answers) for index in indices):
        raise ValueError(f"Неверные индексы ответов для {item['id']}")
    chosen, rejected = (answers[index] for index in indices)
    if chosen["hit_limit"] or rejected["hit_limit"]:
        raise ValueError(f"В пару попал незаконченный ответ для {item['id']}")
    return make_pair(item, chosen["text"], rejected["text"]), [decision], "accepted"


def label(out, split, model, decisions_path=None):
    source = out / f"candidates_{split}.jsonl"
    rows = read_jsonl(source)
    if len(rows) != len(read_jsonl(out / f"prompts_{split}.jsonl")) or not rows:
        raise ValueError(f"Сначала закончи генерацию {split}")
    decisions = load_decisions(decisions_path, rows) if decisions_path else None
    revision = file_hash(decisions_path) if decisions_path else "two-orders-v1"
    key = signature((file_hash(source), model, RUBRIC, revision))
    audit = out / f"judgments_{split}.jsonl"
    cache = cached_rows(audit, key)
    client = openai_client() if decisions is None and len(cache) != len(rows) else None
    for i, item in enumerate(rows, start=1):
        if item["id"] in cache:
            continue
        if decisions is None:
            pair, comparisons, status = choose_pair(client, model, item)
        else:
            pair, comparisons, status = local_pair(item, decisions[item["id"]])
        record = {"id": item["id"], "topic": item["topic"], "pair": pair,
                  "comparisons": comparisons, "status": status, "protocol": key}
        append_jsonl(audit, record)
        cache[item["id"]] = record
        print(f"{split} {i}/{len(rows)} {status}", flush=True)
    pairs = [cache[row["id"]]["pair"] for row in rows if cache[row["id"]]["pair"]]
    write_jsonl(out / f"preferences_{split}.jsonl", pairs)
    write_json(out / f"preferences_{split}_summary.json", {
        "judge": model, "statuses": dict(Counter(row["status"] for row in cache.values())),
        "pair_topics": dict(Counter(row["topic"] for row in pairs)),
    })


def test_generations(out):
    sources = {name: out / f"test_{name}.jsonl" for name in ("sft", "dpo")}
    prompts = read_jsonl(out / "prompts_test.jsonl")
    expected = {row["id"]: row["prompt"] for row in prompts}
    generations = {}
    settings = set()
    default_decoding = {"variants": (VARIANTS[0],), "max_new_tokens": MAX_NEW_TOKENS, "batch_size": 1}
    for name, path in sources.items():
        rows = read_jsonl(path)
        indexed = {row["id"]: row for row in rows}
        if (not expected or len(rows) != len(expected) or set(indexed) != set(expected)
                or any(row["prompt"] != expected[row["id"]] or len(row["answers"]) != 1 for row in rows)):
            raise ValueError(f"{name}: нужны завершённые генерации на одинаковых тестовых вопросах")
        generations[name] = indexed
        settings.update(signature((row.get("base_model"), row.get("decoding", default_decoding))) for row in rows)
    if len(settings) > 1:
        raise ValueError("У SFT и DPO разные настройки модели или генерации")
    return sources, prompts, generations


def automatic_metrics(out):
    _, prompts, generations = test_generations(out)
    results = {"n": len(prompts), "identical_responses": 0}
    for name, data in generations.items():
        answers = [row["answers"][0] for row in data.values()]
        results[name] = {
            "structure_pass": sum(structure_ok(answer["text"]) for answer in answers),
            "token_limit_hits": sum(answer["hit_limit"] for answer in answers),
        }
    results["identical_responses"] = sum(
        generations["sft"][row["id"]]["answers"][0]["text"].strip()
        == generations["dpo"][row["id"]]["answers"][0]["text"].strip()
        for row in prompts
    )
    write_json(out / "test_automatic.json", results)
    print(results)


def evaluate(out, model, decisions_path=None):
    sources, prompts, generations = test_generations(out)
    path = out / "test_judgments.jsonl"
    decisions = load_decisions(decisions_path, prompts) if decisions_path else None
    inputs = {name: file_hash(src) for name, src in sources.items()}
    key = signature((model, RUBRIC, inputs, file_hash(decisions_path) if decisions_path else None))
    cache = cached_rows(path, key)
    client = openai_client() if decisions is None and len(cache) != len(prompts) else None
    for i, item in enumerate(prompts, start=1):
        qid = item["id"]
        if qid in cache:
            continue
        items = {name: rows[qid]["answers"][0] for name, rows in generations.items()}
        answers = {name: answer["text"] for name, answer in items.items()}
        if decisions is None:
            judgment = compare(client, model, item, answers, "test")
        else:
            verdict = decisions[qid]
            flags = verdict.get("critical", {})
            if (verdict.get("winner") not in {"sft", "dpo", "tie"} or set(flags) != set(items)
                    or any(type(flag) is not bool for flag in flags.values())
                    or not str(verdict.get("reason", "")).strip()):
                raise ValueError(f"Некорректная оценка для {qid}")
            judgment = {**verdict, "order_disagreement": False}
        record = {**item, **judgment, "answers": answers, "protocol": key,
                  "hit_limit": {name: answer["hit_limit"] for name, answer in items.items()}}
        append_jsonl(path, record)
        cache[qid] = record
        print(f"test {i}/{len(prompts)}", flush=True)
    judged = [cache[row["id"]] for row in prompts]
    summary = {"judge": model, **comparison_summary(judged)}
    if decisions is not None:
        summary["order_disagreements"] = None
    write_json(out / "test_summary.json", summary)
    examples = {}
    for row in judged:
        examples.setdefault(row["winner"], {
            "id": row["id"], "question": row["question"], "answers": row["answers"],
            "critical": row["critical"],
            "reasons": [verdict["reason"] for verdict in row["verdicts"]]
            if "verdicts" in row else [row["reason"]],
        })
    write_json(out / "test_examples.json", examples)
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "rk2/artifacts")
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare")
    preparation.add_argument("--per-topic", type=int, default=12)
    preparation.add_argument("--validation-per-topic", type=int)
    preparation.add_argument("--test-per-topic", type=int)
    for command in ("candidates", "label"):
        stage = commands.add_parser(command)
        stage.add_argument("--split", choices=("train", "validation"), required=True)
        if command == "candidates":
            stage.add_argument("--batch-size", type=int, default=1)
        if command == "label":
            source = stage.add_mutually_exclusive_group(required=True)
            source.add_argument("--judge")
            source.add_argument("--decisions", type=Path)
    inference = commands.add_parser("test-generate")
    inference.add_argument("--name", choices=("sft", "dpo"), required=True)
    inference.add_argument("--adapter", type=Path, required=True)
    inference.add_argument("--batch-size", type=int, default=1)
    judge = commands.add_parser("test-judge").add_mutually_exclusive_group(required=True)
    judge.add_argument("--judge")
    judge.add_argument("--decisions", type=Path)
    commands.add_parser("test-metrics")
    args = parser.parse_args()
    if getattr(args, "batch_size", 1) < 1:
        parser.error("--batch-size должен быть положительным")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.command == "prepare":
        limits = (args.per_topic, args.validation_per_topic, args.test_per_topic)
        if any(limit is not None and limit < 1 for limit in limits):
            parser.error("topic limits must be positive")
        prepare(out, *limits)
    elif args.command == "candidates":
        generate_answers(out, args.split, ROOT / "adapter", out / f"candidates_{args.split}.jsonl",
                         True, args.batch_size)
    elif args.command == "label":
        label(out, args.split, args.judge or "offline_review", args.decisions)
    elif args.command == "test-generate":
        generate_answers(out, "test", args.adapter, out / f"test_{args.name}.jsonl", False, args.batch_size)
    elif args.command == "test-metrics":
        automatic_metrics(out)
    else:
        evaluate(out, args.judge or "offline_review", args.decisions)


if __name__ == "__main__":
    main()
