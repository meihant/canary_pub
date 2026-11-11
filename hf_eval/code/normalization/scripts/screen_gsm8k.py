"""Greedy GSM8K screening with flexible finals and truncated-last-number grading.

Compare exact numeric values to the gold following ####. Completed outputs use
final-answer markers or the final numeric line; truncated outputs use their last
number, including unfinished thinking, as explicitly requested for this run.
"""
from __future__ import annotations
from portable_paths import portable_text

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import statistics
import time

STRICT_POLICY = "gsm8k-strict-completed-final-exact-number-v3"
POLICY = "gsm8k-flexible-final-truncated-last-number-v4"
SUFFIX = "\nPlease put your final numerical answer on a separate line in the format: #### <answer>."
NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
MODELS = {"small": "Qwen3-0.6B", "large": "Qwen3-8B"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def read_rows(path):
    # Unicode line separators can occur inside JSON strings. JSONL uses LF only.
    return [json.loads(line) for line in Path(path).read_text().split('\n') if line.strip()]


def scalar(text):
    """Parse a single numeric answer, without partial matches or float rounding."""
    text = text.strip().replace("−", "-").replace(r"\$", "$")
    if text.endswith(".") and not text.endswith(".."):
        text = text[:-1].rstrip()
    if text.startswith(r"\(") and text.endswith(r"\)"):
        text = text[2:-2].strip()
    if text.startswith(r"\[") and text.endswith(r"\]"):
        text = text[2:-2].strip()
    if text.startswith("$") and text.endswith("$"):
        text = text.strip("$").strip()
    elif text.startswith("$"):
        text = text[1:].strip()
    if re.fullmatch(NUMBER, text):
        return str(Fraction(text.replace(",", "")))
    match = re.fullmatch(r"(" + NUMBER + r")\s*/\s*(" + NUMBER + r")", text)
    if not match:
        match = re.fullmatch(r"\\(?:dfrac|tfrac|frac)\s*\{\s*(" + NUMBER
                             + r")\s*\}\s*\{\s*(" + NUMBER + r")\s*\}", text)
    if match:
        a, b = (Fraction(s.replace(",", "")) for s in match.groups())
        return str(a / b) if b else None
    return None


def boxed_answers(text):
    values = []
    for match in re.finditer(r"\\boxed\s*\{", text):
        start = match.end()
        depth = 1
        end = start
        while end < len(text) and depth:
            depth += (text[end] == "{") - (text[end] == "}")
            end += 1
        values.append(text[start:end - 1] if depth == 0 else None)
    return values


def marked_scalar(text):
    text = text.strip().strip("*").strip()
    # Some Qwen answers render the prompt's <answer> placeholder literally.
    # Only unwrap an entire, balanced tag containing a single numeric scalar.
    if text.startswith("<answer>") and text.endswith("</answer>"):
        return scalar(text[len("<answer>"):-len("</answer>")])
    # Accept a box nested in a ####/Final answer line, but never extra prose.
    boxes = boxed_answers(text)
    if text.startswith(r"\boxed") and len(boxes) == 1 and text.endswith("}"):
        match = re.fullmatch(r"\\boxed\s*\{(.*)\}", text, re.S)
        return scalar(boxes[0]) if boxes[0] is not None and match.group(1) == boxes[0] else None
    return scalar(text)


def gold_answer(reference):
    if reference.count("####") != 1:
        raise ValueError("GSM8K reference must have exactly one #### answer")
    result = scalar(reference.split("####", 1)[1])
    if result is None:
        raise ValueError("Invalid GSM8K scalar gold")
    return result


def strict_grade(text, reference, finish_reason):
    gold = gold_answer(reference)
    result = {"status": "unknown", "prediction": None, "gold": gold, "policy": STRICT_POLICY}
    if finish_reason != "stop":
        return dict(result, reason="not_complete", finish_reason=finish_reason)
    if text.count("</think>") != 1:
        return dict(result, reason="missing_or_ambiguous_thinking_end")
    final = text.split("</think>", 1)[1]
    final = re.sub(r"<\|[^>]+\|>", "", final).strip()
    if not final or "<think>" in final:
        return dict(result, reason="missing_or_malformed_final")
    candidates = {}
    boxes = boxed_answers(final)
    if boxes:
        candidates["boxed"] = scalar(boxes[-1]) if boxes[-1] is not None else None
    # #### is also a Markdown heading. Ignore prose-only headings if there is
    # an explicit box; numeric-looking but malformed answers remain unknown.
    hashes = re.findall(r"####[ \t]*([^\n]*)", final)
    if boxes:
        hashes = [h for h in hashes if re.match(r"[ \t*]*(?:[+\-$\d.]|<answer>|\\)", h)]
    if hashes:
        candidates["hash_marker"] = marked_scalar(hashes[-1])
    labels = re.findall(
        r"^[ \t]*(?:\*\*)?(?:final (?:numeric(?:al)? )?answer|answer is)"
        r"(?:\*\*)?[ \t]*(?::|=|\bis\b)?[ \t]*(.+)$", final, re.M | re.I)
    if labels:
        labelled_value = marked_scalar(labels[-1])
        # Prose such as "Final answer: The total is $\\boxed{104}$." must not
        # invalidate a parsed box. Numeric labels still detect contradictions.
        if labelled_value is not None or not candidates:
            candidates["explicit_final"] = labelled_value
    if not candidates:
        return dict(result, reason="no_explicit_final_answer")
    if any(v is None for v in candidates.values()):
        return dict(result, reason="unparseable_explicit_final", extraction=candidates)
    if len(set(candidates.values())) != 1:
        return dict(result, reason="conflicting_final_markers", extraction=candidates)
    prediction = next(iter(candidates.values()))
    return dict(result, prediction=prediction, status="correct" if prediction == gold else "incorrect",
                reason="exact_numeric_match" if prediction == gold else "numeric_mismatch",
                extraction=list(candidates))


def numeric_values(text):
    """Numeric spans, preserving fractions as one value for completed answers."""
    text = text.replace('−', '-')
    pattern = (r"\\(?:dfrac|tfrac|frac)\s*\{\s*" + NUMBER + r"\s*\}\s*\{\s*"
               + NUMBER + r"\s*\}|" + NUMBER + r"\s*/\s*" + NUMBER + r"|" + NUMBER)
    return [scalar(m.group()) for m in re.finditer(pattern, text)]


def flexible_scalar(text):
    value = marked_scalar(text)
    if value is not None:
        return value
    # Units and prose are allowed; multiple numeric values remain ambiguous.
    values = numeric_values(text)
    return values[0] if len(values) == 1 else None


def grade(text, reference, finish_reason):
    gold = gold_answer(reference)
    result = dict(status='unknown', prediction=None, gold=gold, policy=POLICY,
                  finish_reason=finish_reason)
    text = re.sub(r'<\|[^>]+\|>', '', text).replace('−', '-')
    if finish_reason == 'length':
        numbers = re.findall(NUMBER, text)
        prediction = scalar(numbers[-1]) if numbers else None
        extraction = 'truncated_last_number'
    elif finish_reason == 'stop':
        strict = strict_grade(text, reference, finish_reason)
        if strict['status'] != 'unknown':
            return dict(strict, policy=POLICY, finish_reason=finish_reason)
        if text.count('</think>') != 1:
            return dict(result, reason='missing_or_ambiguous_thinking_end')
        final = text.split('</think>', 1)[1].strip()
        candidates = {}
        boxes = boxed_answers(final)
        if boxes:
            candidates['boxed'] = flexible_scalar(boxes[-1]) if boxes[-1] is not None else None
        hashes = re.findall(r'####[ \t]*([^\n]*)', final)
        hashes = [h for h in hashes if re.search(r'\d', h)]
        if hashes:
            candidates['hash_marker'] = flexible_scalar(hashes[-1])
        labels = re.findall(
            r'^[ \t]*(?:\*\*)?(?:final (?:numeric(?:al)? )?answer|answer is)'
            r'(?:\*\*)?[ \t]*(?::|=|\bis\b)?[ \t]*([^\n]+)', final, re.M | re.I)
        labels = [line for line in labels if re.search(r'\d', line)]
        if labels:
            candidates['explicit_final'] = flexible_scalar(labels[-1])
        if candidates:
            if any(v is None for v in candidates.values()):
                return dict(result, reason='ambiguous_final_answer', extraction=candidates)
            if len(set(candidates.values())) != 1:
                return dict(result, reason='conflicting_final_markers', extraction=candidates)
            prediction = next(iter(candidates.values()))
            extraction = list(candidates)
        else:
            lines = [line.strip() for line in final.split('\n') if re.search(r'\d', line)]
            prediction = flexible_scalar(lines[-1]) if lines else None
            extraction = 'final_numeric_line'
    else:
        return dict(result, reason='unsupported_finish_reason')
    if prediction is None:
        return dict(result, reason='no_unambiguous_numeric_answer', extraction=extraction)
    return dict(result, prediction=prediction,
                status='correct' if prediction == gold else 'incorrect',
                reason='exact_numeric_match' if prediction == gold else 'numeric_mismatch',
                extraction=extraction)


def validate_data(path, expected):
    rows = read_rows(path)
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} questions, found {len(rows)}")
    for row in rows:
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError("Invalid GSM8K question")
        gold_answer(row["answer"])
    return rows


def recover(path):
    records = {}
    if not path.exists():
        return records
    with path.open("r+b") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                stream.truncate(offset)
                break
            row = json.loads(line)
            if row["index"] in records:
                raise ValueError("Duplicate result index")
            records[row["index"]] = row
    return records


def config_for(args, rows):
    return dict(data_sha256=sha256(args.data), expected_questions=args.expected_questions,
                shard=args.shard, shards=args.shards, indices=list(range(args.shard, len(rows), args.shards)),
                phase=args.phase, model=MODELS[args.phase], policy=POLICY,
                script_sha256=sha256(__file__), thinking=True, prompt_suffix=SUFFIX,
                max_tokens=args.max_tokens, max_model_len=args.max_model_len,
                batch_size=args.batch_size, temperature=0.0, dtype="bfloat16", seed=42)


def generate(args):
    rows = validate_data(args.data, args.expected_questions)
    config = config_for(args, rows)
    model = Path(portable_text("__CANARY_MODEL_ROOT__")) / MODELS[args.phase]
    config["model_config_sha256"] = sha256(model / "config.json")
    config["tokenizer_config_sha256"] = sha256(model / "tokenizer_config.json")
    directory = args.run / f"shard-{args.shard:03d}"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{args.phase}.jsonl"
    manifest = target.with_suffix(".manifest.json")
    if manifest.exists():
        if json.loads(manifest.read_text())["config"] != config:
            raise ValueError("Resume configuration changed")
    else:
        if target.exists():
            raise ValueError("Results without a manifest")
        write_json(manifest, dict(config=config, started_unix=time.time(),
                                 job_id=os.environ.get("SLURM_JOB_ID")))
    if target.with_suffix(".done.json").exists():
        marker = json.loads(target.with_suffix(".done.json").read_text())
        if marker["sha256"] != sha256(target):
            raise ValueError("Completed output changed")
    completed = recover(target)
    if not set(completed) <= set(config["indices"]):
        raise ValueError("Unexpected result index")
    pending = [i for i in config["indices"] if i not in completed]
    started = time.monotonic()
    if pending:
        import torch
        import transformers
        import vllm
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        prompts = {}
        for i in pending:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": rows[i]["question"] + SUFFIX}],
                tokenize=False, add_generation_prompt=True, enable_thinking=True)
            tokens = tokenizer.encode(rendered, add_special_tokens=False)
            if len(tokens) + args.max_tokens > args.max_model_len:
                raise ValueError(f"Question {i} exceeds model context budget")
            prompts[i] = tokens
        sampling = dict(temperature=0., top_p=1., top_k=-1, min_p=0.,
                        repetition_penalty=1., presence_penalty=0., frequency_penalty=0.,
                        max_tokens=args.max_tokens, skip_special_tokens=False, seed=42)
        engine_config = dict(model=str(model), dtype="bfloat16", max_model_len=args.max_model_len,
                             max_num_seqs=args.batch_size, max_num_batched_tokens=8192,
                             gpu_memory_utilization=.9, enforce_eager=True,
                             enable_prefix_caching=False, enable_chunked_prefill=True, seed=42)
        write_json(directory / f"{args.phase}.runtime.json", dict(
            sampling=sampling, engine=engine_config, gpu=torch.cuda.get_device_name(),
            versions=dict(torch=torch.__version__, transformers=transformers.__version__, vllm=vllm.__version__),
            job_id=os.environ.get("SLURM_JOB_ID")))
        engine = LLM(**engine_config)
        with target.open("a") as stream:
            for start in range(0, len(pending), args.batch_size):
                batch = pending[start:start + args.batch_size]
                batch_started = time.monotonic()
                outputs = engine.generate([{"prompt_token_ids": prompts[i]} for i in batch],
                                          SamplingParams(**sampling), use_tqdm=True)
                if len(outputs) != len(batch):
                    raise ValueError("Generation coverage mismatch")
                for i, output in zip(batch, outputs):
                    if list(output.prompt_token_ids) != prompts[i]:
                        raise ValueError("Prompt mismatch")
                    completion = output.outputs[0]
                    text = tokenizer.decode(completion.token_ids, skip_special_tokens=False)
                    if len(completion.token_ids) > args.max_tokens:
                        raise ValueError("Output exceeds budget")
                    record = dict(index=i, question=rows[i]["question"], reference=rows[i]["answer"],
                                  model=MODELS[args.phase], output=text,
                                  input_tokens=len(prompts[i]), output_tokens=len(completion.token_ids),
                                  output_token_ids=list(completion.token_ids), finish_reason=completion.finish_reason,
                                  stop_reason=completion.stop_reason,
                                  grade=grade(text, rows[i]["answer"], completion.finish_reason))
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    completed[i] = record
                stream.flush()
                os.fsync(stream.fileno())
                print(json.dumps(dict(event="batch_complete", phase=args.phase, shard=args.shard,
                                      completed=len(completed), total=len(config["indices"]),
                                      seconds=time.monotonic() - batch_started,
                                      grades=dict(Counter(r["grade"]["status"] for r in completed.values())))), flush=True)
    if set(completed) != set(config["indices"]):
        raise ValueError("Incomplete generation coverage")
    write_json(target.with_suffix(".done.json"), dict(rows=len(completed), sha256=sha256(target),
               seconds_this_attempt=time.monotonic() - started,
               grades=dict(Counter(r["grade"]["status"] for r in completed.values()))))


def report(args):
    rows = validate_data(args.data, args.expected_questions)
    producer = None
    if getattr(args, "producer_script", None):
        spec = importlib.util.spec_from_file_location("gsm8k_frozen_producer", args.producer_script)
        producer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(producer)
    results = {phase: {} for phase in MODELS}
    inputs = {}
    for shard in range(args.shards):
        for phase in MODELS:
            path = args.run / f"shard-{shard:03d}" / f"{phase}.jsonl"
            config = json.loads(path.with_suffix(".manifest.json").read_text())["config"]
            expected = (producer.config_for if producer else config_for)(
                argparse.Namespace(**dict(vars(args), shard=shard, phase=phase)), rows)
            if any(config.get(k) != v for k, v in expected.items()):
                raise ValueError("Incompatible shard configuration")
            done = json.loads(path.with_suffix(".done.json").read_text())
            if sha256(path) != done["sha256"]:
                raise ValueError("Completed results changed")
            part = read_rows(path)
            if (len(part) != done["rows"] or len(part) != len(config["indices"])
                    or {r["index"] for r in part} != set(config["indices"])):
                raise ValueError("Shard coverage mismatch")
            for record in part:
                i = record["index"]
                if i in results[phase] or record["question"] != rows[i]["question"] or record["reference"] != rows[i]["answer"]:
                    raise ValueError("Result identity mismatch")
                if record["model"] != MODELS[phase] or not 0 < record["output_tokens"] <= args.max_tokens:
                    raise ValueError("Result model or length mismatch")
                original_grade = (producer.grade if producer else grade)(record["output"], rows[i]["answer"], record["finish_reason"])
                if original_grade != record["grade"]:
                    raise ValueError("Grade recomputation mismatch")
                if producer:
                    record = dict(record, grade=grade(record["output"], rows[i]["answer"], record["finish_reason"]))
                results[phase][i] = record
            inputs[str(path.relative_to(args.run))] = done["sha256"]
    if any(set(part) != set(range(len(rows))) for part in results.values()):
        raise ValueError("Incomplete whole-dataset coverage")
    retained = []
    decisions = []
    pairs = Counter()
    for i, row in enumerate(rows):
        small, large = results["small"][i], results["large"][i]
        s, l = small["grade"]["status"], large["grade"]["status"]
        selected = s == "incorrect" and l == "correct"
        pairs[(s, l)] += 1
        decisions.append(dict(index=i, retained=selected, small_grade=small["grade"], large_grade=large["grade"],
                              small_tokens=small["output_tokens"], large_tokens=large["output_tokens"],
                              small_finish_reason=small["finish_reason"], large_finish_reason=large["finish_reason"]))
        if selected:
            retained.append(dict(index=i, **row))
    report_name = getattr(args, "report_name", "filtered")
    output_dir = args.run / report_name
    output_dir.mkdir(exist_ok=True)
    artifacts = {
        "decisions.jsonl": decisions,
        "train.jsonl": retained,
        "router_train.jsonl": [dict(id=hashlib.sha256(("gsm8k:train:" + str(r["index"]) + ":" + r["question"]).encode()).hexdigest(),
             domain="math", problem=r["question"], verifier=dict(kind="exact_scalar", gold=gold_answer(r["answer"])),
             source=dict(dataset="openai/grade-school-math", split="train", index=r["index"]),
             screening_policy=POLICY) for r in retained],
    }
    for name, records in artifacts.items():
        path = output_dir / name
        temporary = path.with_suffix(".tmp")
        temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
        temporary.replace(path)
    model_stats = {}
    for phase, part in results.items():
        lengths = sorted(r["output_tokens"] for r in part.values())
        model_stats[phase] = dict(evaluated=len(part), grades=dict(Counter(r["grade"]["status"] for r in part.values())),
            finish_reasons=dict(Counter(r["finish_reason"] for r in part.values())),
            unknown_reasons=dict(Counter(r["grade"]["reason"] for r in part.values() if r["grade"]["status"] == "unknown")),
            mean_tokens=statistics.mean(lengths), median_tokens=statistics.median(lengths),
            p90_tokens=lengths[max(0, (9 * len(lengths) + 9) // 10 - 1)])
    summary = dict(complete=True, questions=len(rows), retained=len(retained), retained_fraction=len(retained) / len(rows),
                   policy=POLICY, thinking=True, temperature=0, max_output_tokens=args.max_tokens,
                   length_definition="Generated thinking plus final answer, excluding prompt; stop and length eligible",
                   models=model_stats, status_pairs=[dict(small=s, large=l, count=n) for (s, l), n in sorted(pairs.items())],
                   input_sha256=sha256(args.data), source_result_sha256=inputs,
                   artifact_sha256={name: sha256(output_dir / name) for name in artifacts},
                   grader_sha256=sha256(__file__), prompt_suffix=SUFFIX,
                   producer_grader_sha256=sha256(args.producer_script) if producer else sha256(__file__),
                   producer_policy=producer.POLICY if producer else POLICY,
                   gold_policy="Exact numeric match to GSM8K #### gold; flexible final answer; length uses last number even in thinking",
                   backend="vLLM BF16; greedy outputs need not be token-identical to the HF routing backend")
    write_json(output_dir / "manifest.json", summary)
    write_json(args.run / ("summary.json" if report_name == "filtered" else report_name + "_summary.json"), summary)
    if args.require_smoke:
        if any(not any(r["grade"]["status"] != "unknown" for r in part.values()) for part in results.values()):
            raise ValueError("Smoke generated no parseable complete answer for a model")
        write_json(args.run / "smoke_verified.json", dict(passed=True, questions=len(rows), policy=POLICY))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["generate", "report"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--phase", choices=list(MODELS))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--expected-questions", type=int, default=7473)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--require-smoke", action="store_true")
    parser.add_argument("--producer-script", type=Path, help="Audit frozen producer then regrade saved text; no generation")
    parser.add_argument("--report-name", default="filtered")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or args.expected_questions < args.shards:
        parser.error("Invalid shard configuration")
    if args.operation == "generate":
        if args.producer_script or args.report_name != "filtered":
            parser.error("Regrading options are only for report")
        if args.phase is None:
            parser.error("Generation requires --phase")
        generate(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
