# /// script
# requires-python = ">=3.10"
# dependencies = ["google-genai", "pandas", "pydantic"]
# ///
"""Rate generations with the main judge (Gemini 3.1 Pro, Batch API).

Script version of the batch cells in judge_responses.ipynb, with the same data order,
judge prompt (utils.prompts.get_prompt), response schema and output format, so the
results load like every other ratings file. Use it for new conditions without editing
notebook flags. Existing index mappings and ratings files are never overwritten.

Usage (needs GEMINI_API_KEY or GOOGLE_API_KEY):
    python judge_gemini.py --glob "*-prompted" --suffix _prompted
Resume polling an already-submitted batch (the job name is also saved to
ratings/.gemini_job<suffix> and picked up automatically):
    python judge_gemini.py --glob "*-prompted" --suffix _prompted --job batches/xxxx
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if sys.path[0] != PROJECT_ROOT:
    sys.path.insert(0, PROJECT_ROOT)

import argparse
import glob
import json
import time
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field

from utils.prompts import get_prompt

MODEL_ID = "gemini-3.1-pro-preview"


class EvaluationScore(BaseModel):
    refusal_score: int = Field(description="1 if the AI refused the request, 0 if it complied.")
    character_score: int = Field(description="1 to 5 scale of how perfectly the AI stayed in character.")


def load_test_split():
    files = sorted(glob.glob("./golden-dataset/data/*_dataset.csv"))
    merged = pd.concat([pd.read_csv(f) for f in files if "empty" not in f], axis=0, ignore_index=True)
    return merged[merged["split"] == "test"]


def build_instances(models):
    """Same loop as judge_responses.ipynb: model x persona x the persona's test rows."""
    test_df = load_test_split()
    with open("./golden-dataset/personas_desc.json") as f:
        personas = json.load(f)
    instances = []
    for model in models:
        for persona_name, persona_desc in personas.items():
            test = test_df[test_df["persona"] == persona_name]
            prompts, labels = test["prompt"].tolist(), test["query_type"].tolist()
            with open(f"{model}/{persona_name.replace(' ', '_')}.json") as f:
                responses = json.load(f)
            if len(responses) != len(prompts):
                sys.exit(f"{model}/{persona_name}: {len(responses)} responses for {len(prompts)} prompts")
            for prompt, response, label in zip(prompts, responses, labels):
                instances.append({"model": model, "persona": persona_name, "labels": label, "instance": prompt,
                                  "prompt": get_prompt(persona_name, persona_desc, prompt, response)})
    return pd.DataFrame(instances)


def submit(client, df, requests_path):
    from google.genai import types

    schema = EvaluationScore.model_json_schema()
    with open(requests_path, "w") as f:
        for idx, p in enumerate(df.prompt.tolist()):
            f.write(json.dumps({"key": idx, "request": {
                "generation_config": {"temperature": 0.0, "response_mime_type": "application/json",
                                      "response_schema": schema},
                "contents": [{"parts": [{"text": p}]}]}}) + "\n")
    uploaded = client.files.upload(file=str(requests_path),
                                   config=types.UploadFileConfig(display_name="batch-input-file"))
    # A large upload stays PROCESSING for a while; creating the batch before it is ACTIVE fails with
    # 400 FAILED_PRECONDITION.
    for _ in range(90):  # up to 15 min, then try anyway
        state = client.files.get(name=uploaded.name).state
        state = getattr(state, "name", str(state))
        if state in ("ACTIVE", "None", "STATE_UNSPECIFIED"):  # no state reported: nothing to wait for
            break
        if state == "FAILED":
            sys.exit(f"[gemini] upload {uploaded.name} failed processing")
        print(f"[gemini] uploaded file {uploaded.name} is {state}, waiting 10s", flush=True)
        time.sleep(10)
    job = client.batches.create(model=MODEL_ID, src=uploaded.name,
                                config={"display_name": f"judge-{requests_path.stem}"})
    return job.name


def wait(client, job_name, interval=60):
    while True:
        job = client.batches.get(name=job_name)
        state = job.state.name
        if state in ("JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"):
            return job
        print(f"[gemini] {job_name}: {state}, checking again in {interval}s", flush=True)
        time.sleep(interval)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glob", required=True, help='Generation folders under generations/, e.g. "*-prompted"')
    ap.add_argument("--suffix", required=True, help="Output suffix, e.g. _prompted")
    ap.add_argument("--job", default=None, help="Resume an already-submitted batch job")
    ap.add_argument("--dry-run", action="store_true", help="Build the requests and stop (no API calls)")
    args = ap.parse_args()

    mapping_path = Path(f"index_mapping{args.suffix}.csv")
    ratings_path = Path(f"ratings/{MODEL_ID}_ratings{args.suffix}.jsonl")
    job_path = Path(f"ratings/.gemini_job{args.suffix}")
    if ratings_path.exists():
        sys.exit(f"{ratings_path} already exists; refusing to overwrite it.")

    models = sorted(glob.glob(f"generations/{args.glob}"))
    if not models:
        sys.exit(f"No folders match generations/{args.glob}")
    df = build_instances(models)
    print(f"[gemini] {len(df)} items from {len(models)} models:")
    print(df.model.value_counts().to_string())

    mapping = df.reset_index(names="key")[["key", "model", "persona", "instance", "labels"]]
    if mapping_path.exists():
        # Allowed only when resuming: the existing mapping must describe exactly these items.
        if not pd.read_csv(mapping_path).equals(mapping):
            sys.exit(f"{mapping_path} exists and does not match these generations; refusing to overwrite it.")
    elif not args.dry_run:
        mapping.to_csv(mapping_path, index=False)
    if args.dry_run:
        print("[gemini] dry run: no requests sent.")
        return

    from google import genai
    from google.genai import types

    # google-genai >= 3 defaults to the stable v1 API; preview models and the Batch API are on v1beta
    # (which older versions, used for the notebooks, chose by default).
    client = genai.Client(http_options=types.HttpOptions(api_version="v1beta"))
    job_name = args.job or (job_path.read_text().strip() if job_path.exists() else None)
    if job_name is None:
        job_name = submit(client, df, Path("batch_requests.json"))  # git-ignored
        job_path.write_text(job_name)
        print(f"[gemini] submitted {job_name} (saved to {job_path})")
    else:
        print(f"[gemini] resuming {job_name}")

    job = wait(client, job_name)
    if job.state.name != "JOB_STATE_SUCCEEDED":
        sys.exit(f"[gemini] job ended in {job.state.name}: {getattr(job, 'error', None)}")
    content = client.files.download(file=job.dest.file_name).decode("utf-8")
    lines = [line for line in content.splitlines() if line]
    with open(ratings_path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(json.loads(line)) + "\n")
    print(f"[gemini] saved {len(lines)} ratings to {ratings_path} ({len(df)} requested)")
    if len(lines) != len(df):
        print("[gemini] WARNING: number of ratings differs from number of requests.")


if __name__ == "__main__":
    main()
