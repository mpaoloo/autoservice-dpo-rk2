"""DPO с адаптером SFT в качестве начальной политики и reference."""
import argparse
import csv
import math
import time
from pathlib import Path

from model import load_base, model_settings
from protocol import MAX_LENGTH, ROOT, SEED, file_hash, question_splits, write_json


def plot_logs(history, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fields = sorted(set().union(*(row.keys() for row in history)))
    with (output / "training_log.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)
    panels = [
        ("DPO loss", ("loss", "eval_loss")),
        ("Rewards", ("rewards/chosen", "rewards/rejected", "eval_rewards/chosen", "eval_rewards/rejected")),
        ("Reward margin", ("rewards/margins", "eval_rewards/margins")),
        ("Preference accuracy", ("rewards/accuracies", "eval_rewards/accuracies")),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for axis, (title, names) in zip(axes.flat, panels):
        for name in names:
            points = [(row["step"], row[name]) for row in history if name in row]
            if points:
                axis.plot(*zip(*points), marker=".", label=name)
        axis.set(title=title, xlabel="Шаг оптимизатора")
        if axis.lines:
            axis.legend(fontsize=8)
    figure.savefig(output / "training_curves.png", dpi=150)
    plt.close(figure)


def run(args):
    import torch
    from datasets import load_dataset
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import set_seed
    from trl import DPOConfig, DPOTrainer

    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Укажи новый пустой каталог для этого прогона")
    paths = {split: args.data / f"preferences_{split}.jsonl" for split in ("train", "validation")}
    dataset = load_dataset(
        "json", data_files={split: str(path) for split, path in paths.items()},
        cache_dir=str(args.data / ".datasets_cache"),
    )
    splits = question_splits()
    set_seed(SEED)
    for split, examples in dataset.items():
        expected = {row["id"]: row["prompt"] for row in splits[split]}
        ids = examples["id"]
        if len(set(ids)) != len(ids) or any(row["prompt"] != expected.get(row["id"]) for row in examples):
            raise ValueError(f"Дубли или посторонние вопросы в preference {split}")

    base, tokenizer = load_base()
    settings = model_settings()
    device = settings["device"]
    cuda = device == "cuda"
    if tokenizer.eos_token_id is None:
        raise ValueError("У токенизатора РК1 не задан EOS")

    def fits(row):
        return all(
            len(tokenizer.apply_chat_template(row["prompt"] + row[field], tokenize=True)) + 1 <= MAX_LENGTH
            for field in ("chosen", "rejected")
        )

    filtered = {split: examples.filter(fits) for split, examples in dataset.items()}
    for split, examples in filtered.items():
        if len(examples) < 2:
            raise ValueError(f"В {split} меньше двух пар после фильтра длины")

    args.output.mkdir(parents=True, exist_ok=True)
    base.config.use_cache = False
    if cuda:
        base = prepare_model_for_kbit_training(
            base, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    # Считаем log-softmax в FP32 для большого словаря Qwen
    head = base.get_output_embeddings()
    head.register_forward_hook(lambda module, inputs, output: output.float())
    sft = ROOT / "adapter"
    model = PeftModel.from_pretrained(base, sft, is_trainable=True)
    model.load_adapter(sft, adapter_name="reference", is_trainable=False)
    model.set_adapter("default")
    config = DPOConfig(
        output_dir=str(args.output / "checkpoints"), beta=args.beta, learning_rate=args.lr,
        loss_type="sigmoid", num_train_epochs=2, max_steps=args.max_steps,
        model_adapter_name="default", ref_adapter_name="reference", max_length=MAX_LENGTH,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=getattr(args, "gradient_accumulation_steps", 4),
        fp16=cuda, bf16=False, use_cpu=device == "cpu", gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, optim="adamw_torch",
        use_logits_to_keep=True, max_prompt_length=None,
        precompute_ref_log_probs=device == "cpu",
        logging_steps=1, logging_nan_inf_filter=False,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_rewards/accuracies",
        greater_is_better=True, report_to="none", seed=SEED, data_seed=SEED,
    )
    trainer = DPOTrainer(
        model=model, args=config, processing_class=tokenizer,
        train_dataset=filtered["train"], eval_dataset=filtered["validation"],
    )
    if any(param.requires_grad for name, param in model.named_parameters() if ".reference." in name):
        raise RuntimeError("Reference-адаптер оказался доступен для обучения")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    trainer.train()
    elapsed = time.monotonic() - start
    validation = trainer.evaluate()
    history = trainer.state.log_history
    write_json(args.output / "training_log.json", history)
    if any(not math.isfinite(value) for row in history for value in row.values() if isinstance(value, float)):
        raise RuntimeError("В логах DPO появились NaN или Inf. Финальный адаптер не сохранён")
    trainer.model.save_pretrained(args.output / "adapter", selected_adapters=["default"], safe_serialization=True)
    tokenizer.save_pretrained(args.output / "adapter")
    write_json(args.output / "result.json", {
        "beta": args.beta, "learning_rate": args.lr, "seed": SEED, "config": config.to_dict(),
        "max_steps": args.max_steps, "validation": validation,
        "best_checkpoint": trainer.state.best_model_checkpoint, "duration_seconds": elapsed,
        "base_model": settings,
        "cuda_device": torch.cuda.get_device_name() if cuda else None,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
        "pairs": {split: {"before_length_filter": len(dataset[split]), "used": len(examples),
                         "sha256": file_hash(paths[split])} for split, examples in filtered.items()},
    })
    plot_logs(history, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--beta", type=float, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    args = parser.parse_args()
    if args.gradient_accumulation_steps < 1:
        parser.error("--gradient-accumulation-steps должен быть положительным")
    run(args)
