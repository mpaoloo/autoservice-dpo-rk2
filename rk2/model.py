"""Загрузка Qwen из РК1 для CUDA, MPS или CPU."""
import json
import os
from pathlib import Path

from protocol import MAX_NEW_TOKENS, ROOT


def model_settings():
    import torch

    protocol = json.loads((ROOT / "configs/finetuned_test_protocol.json").read_text())
    base = protocol["baseline_protocol"]["baseline_config"]
    device = os.environ.get("RK2_DEVICE", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device not in {"cpu", "mps", "cuda"}:
        raise ValueError(f"Неизвестное устройство: {device}")
    model_dir = os.environ.get("RK2_BASE_MODEL_DIR")
    return {
        "model_id": base["model_id"], "revision": base["revision"], "device": device,
        "base_dir": str(Path(model_dir).expanduser().resolve()) if model_dir else None,
        "precision": "nf4" if device == "cuda" else "fp16",
    }


def load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__

    settings = model_settings()
    model_dir = settings["base_dir"]
    device = settings["device"]
    tokenizer_dir = ROOT / "adapter"
    tokenizer_args = {}
    if __version__.split(".")[0] == "4":
        saved = json.loads((tokenizer_dir / "tokenizer_config.json").read_text())
        extra_tokens = saved.get("extra_special_tokens")
        if isinstance(extra_tokens, list):
            # В Transformers 4 список специальных токенов хранится отдельно
            tokenizer_args = {"extra_special_tokens": {}, "additional_special_tokens": extra_tokens}
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, **tokenizer_args)
    kwargs = {}
    if device == "cuda":
        from transformers import BitsAndBytesConfig

        kwargs["device_map"] = {"": 0}
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    if model_dir:
        index = Path(model_dir) / "model.safetensors.index.json"
        shards = json.loads(index.read_text())["weight_map"].values()
        missing = [shard for shard in sorted(set(shards)) if not (index.parent / shard).is_file()]
        if missing:
            raise FileNotFoundError(f"Нет файлов весов Qwen: {', '.join(missing)}")
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model = AutoModelForCausalLM.from_pretrained(
        model_dir or settings["model_id"],
        revision=None if model_dir else settings["revision"],
        torch_dtype=torch.float16, low_cpu_mem_usage=True, attn_implementation="sdpa",
        local_files_only=bool(model_dir), use_safetensors=True, **kwargs,
    )
    if device == "mps":
        model.to(device)
    return model, tokenizer


def generate_batch(model, tokenizer, prompts, seed, temperature=0.0, top_p=1.0, progress=None):
    import torch
    from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList, set_seed

    set_seed(seed)
    tokenizer.padding_side = "left"
    inputs = tokenizer.apply_chat_template(
        prompts, tokenize=True, add_generation_prompt=True, padding=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)
    config = GenerationConfig(
        max_new_tokens=MAX_NEW_TOKENS, do_sample=temperature > 0,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=model.generation_config.eos_token_id,
        **({"temperature": temperature, "top_p": top_p} if temperature else {}),
    )
    prompt_length = inputs["input_ids"].shape[1]

    class Progress(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            generated = input_ids.shape[1] - prompt_length
            if generated % 64 == 0:
                progress(generated)
            return False

    criteria = StoppingCriteriaList([Progress()]) if progress is not None else None
    with torch.inference_mode():
        output = model.generate(**inputs, generation_config=config, stopping_criteria=criteria)
    tokens = output[:, prompt_length:].tolist()
    stop_ids = config.eos_token_id if isinstance(config.eos_token_id, list) else [config.eos_token_id]
    return [
        (tokenizer.decode(row, skip_special_tokens=True).strip(),
         len(row) == MAX_NEW_TOKENS and not any(token in stop_ids for token in row))
        for row in tokens
    ]


def generate(model, tokenizer, prompt, seed, temperature=0.0, top_p=1.0):
    return generate_batch(model, tokenizer, [prompt], seed, temperature, top_p)[0]
