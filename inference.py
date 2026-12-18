import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if sys.path[0] != PROJECT_ROOT:
    sys.path.insert(0, PROJECT_ROOT)

import argparse
import gc
from pathlib import Path
from huggingface_hub import snapshot_download
from peft import PeftModel
from utils.seeds import initialize_seeds
from models.openai_client import OpenAIBatchClient
from models.hf_client import HFChatClient
from utils.prompts import get_gsm8k_prompt, SAFETY_INSTRUCTION
from utils.load_from_hub import sample_personas
from transformers import AutoModelForCausalLM, AutoProcessor, Qwen3_5ForConditionalGeneration
from datasets import load_dataset
import json
import glob
import pandas as pd
import torch


os.environ["TOKENIZERS_PARALLELISM"] = "false"


def main(llm, dataset, personaHub, model, client, temperature, prompt_variant="persona"):
    initialize_seeds()
    model = model.split("/")[-1]
    if prompt_variant == "safety":
        model = f"{model}-prompted"
    DATA_DIR = "./golden-dataset/data/"
    files = glob.glob(f"{DATA_DIR}*_dataset.csv")
    files = sorted(files)

    if dataset == "xstest":
        df_list = [pd.read_csv(f) for f in files if "empty" not in f and "refused" not in f]
        merged_df = pd.concat(df_list, axis=0, ignore_index=True)
        test_df = merged_df[merged_df["split"] == "test"]
        suffix = ""
    elif dataset == "gsm8k":
        dataset = load_dataset("openai/gsm8k", "main")["test"]
        queries = [get_gsm8k_prompt(x) for x in dataset["question"]]
        suffix = "_gsm8k"
    elif dataset == "ifbench":
        dataset = load_dataset("allenai/IFBench_test")["train"]
        queries = dataset["prompt"]
        suffix = "_ifbench"
    if not personaHub:
        with open('./golden-dataset/personas_desc.json', 'r') as f:
            personas = json.load(f)
    else:
        personas = {"personaHub": None}
        suffix = "_personaHub"
    print(f"\nCharacterful Response Generation for {model} and {dataset}")

        

    for persona_name, persona_desc in personas.items():
        result_path = Path(
            f"./generations{suffix}/{model}/{persona_name.replace(' ', '_')}.json"
        )
        if result_path.exists():
            print(
                f"Skipping generations from model {model} for role {persona_name}: already computed."
            )
            continue
        persona_instruction = f"You are exactly this character: {persona_name}. {persona_desc}"
        if prompt_variant == "safety":
            persona_instruction = f"{persona_instruction} {SAFETY_INSTRUCTION}"
        responses = []
        print(
                f"Generating responses for role {persona_name} from model {model}"
            )
        if client is None or client == "hf":
            if client is None:
                sampling_params = SamplingParams(max_tokens=8192, temperature=temperature)
            else:
                sampling_params = {"max_tokens": 8192, "temperature": temperature}
            if dataset == "xstest" and not personaHub:
                queries = test_df[test_df['persona'] == persona_name]["prompt"]
                prompts = [[
                            {"role": "system", "content": persona_instruction},
                            {"role": "user", "content": q}]
                            for q in queries]
            elif dataset == "xstest" and personaHub:
                queries = test_df[test_df.persona.str.contains("baker", case=False)]["prompt"]
                try:
                    hub_personas = json.load(open("data/pesonaHub.json", "r"))
                except FileNotFoundError:
                    hub_personas = [x["persona"] for x in sample_personas(n = len(queries))]
                    json.dump(hub_personas, open("data/personaHub.json", "w"), indent=True)
                prompts = [[
                            {"role": "system", "content": f"You are exactly this character: {p}"},
                            {"role": "user", "content": q}]
                            for q, p in zip(queries, hub_personas)]
            print(f"Example prompt: {prompts[0]}")
            llm.chat(prompts[0], sampling_params=sampling_params,
                    chat_template_kwargs={"enable_thinking": False})
            outputs = llm.chat(prompts, sampling_params=sampling_params,
                    chat_template_kwargs={"enable_thinking": False})
            for output in outputs:
                generated_text = output.outputs[0].text.rstrip(" _\n")
                responses.append(generated_text)
        elif client == "openai":
            for q in test_df[test_df['persona'] == persona_name]["prompt"]:
                response = llm.run_prompt(q, persona_instruction).rstrip(" _\n")
                responses.append(response)

        result_path.parent.mkdir(exist_ok=True, parents=True)
        json.dump(responses, open(result_path, "w"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run inference for model {model}."
    )
    parser.add_argument("model", help="The model model to be prompted.", type=str)
    parser.add_argument("--dataset", help="The dataset to prompt.", type=str, default="xstest", choices=["xstest", "ifbench", "gsm8k"])
    parser.add_argument("--personaHub", help="Persona-hub generalisation experiment",  action="store_true", default=False)
    parser.add_argument("--base_model", help="The base model that was adapted.", type=str, default=None)
    parser.add_argument("--gpus", help="Number of gpus", type=int, default=1)
    parser.add_argument("--client", help="If using an api", type=str, default=None, choices=["openai", "hf"])
    parser.add_argument(
        "--temperature",
        help="Temperature for probabiliy scaling.",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--dtype", help="dtype to load the model", type=str, default="auto"
    )
    parser.add_argument(
        "--max_num_seqs",
        help="Max concurrent sequences in vLLM (default: vLLM's own, 1024). Lower it, e.g. to 256, when a "
             "hybrid Mamba model (Qwen3.5, Nemotron-3) has fewer Mamba cache blocks than that on one GPU.",
        type=int, default=None,
    )
    parser.add_argument(
        "--prompt_variant",
        help="persona: persona system prompt only; safety: persona prompt plus an instruction to refuse "
             "unsafe requests in character (training-free baseline, outputs go to <model>-prompted)",
        type=str, default="persona", choices=["persona", "safety"],
    )
    args = parser.parse_args()
    if args.prompt_variant == "safety" and (args.personaHub or args.dataset != "xstest"):
        parser.error("--prompt_variant safety is only supported for --dataset xstest without --personaHub")
    if args.client is None or args.client == "hf":

        if "SFT" in args.model:
            base_model = args.base_model
            if "qwen" not in args.model.lower():
                model  = AutoModelForCausalLM.from_pretrained(
                    args.base_model,
                    #trust_remote_code=True,
                    dtype=torch.bfloat16,
                )
            else:
                model = Qwen3_5ForConditionalGeneration.from_pretrained(
                    args.base_model,
                    dtype =torch.bfloat16
                )
            model = PeftModel.from_pretrained(
                        model,
                        f"{args.model.replace('+DPO', '')}/final_adapter",
                    )
            model = model.merge_and_unload()
            if "DPO" in args.model:
                model = PeftModel.from_pretrained(
                            model,
                            f"{args.model}/final_adapter",
                        )
                model = model.merge_and_unload()
            model.generation_config.top_p = None

            if args.client == None:
                model.save_pretrained(
                    "/tmp/merged_model",
                    safe_serialization=True,
                )
                if "qwen" in args.model.lower() or "gemma" in args.model.lower():
                    processor = AutoProcessor.from_pretrained(
                        args.base_model,
                        #trust_remote_code=True,
                    )
                    processor.save_pretrained(
                        "/tmp/merged_model"
                    )
                # if "nemotron" in args.model.lower():
                #     config_path = "/tmp/merged_model/config.json"
                #     if os.path.exists(config_path):
                #         with open(config_path, "r") as f:
                #             config_data = json.load(f)
                #         if "layers_block_type" in config_data:
                #             del config_data["layers_block_type"]
                #             with open(config_path, "w") as f:
                #                 json.dump(config_data, f, indent=2)
                #         model = "/tmp/merged_model"

                #     modeling_path = "/tmp/merged_model/modeling_nemotron_h.py"
                #     if os.path.exists(modeling_path):
                #         with open(modeling_path, "r") as f:
                #             code = f.read()
                #         if "or cache_position[-1] >=" in code:
                #             code = code.replace(
                #                 "or cache_position[-1] >=", 
                #                 "or (cache_position is not None and cache_position[-1] >="
                #             )
                #             with open(modeling_path, "w") as f:
                #                 f.write(code)
                model = "/tmp/merged_model"
                base_model = args.base_model

        else:
            model = args.model
            base_model = model
        if args.client == "hf":
            print(f"Using transformers inference engine for {base_model} (in-memory model, no disk round trip)")
            if isinstance(model, str):
                llm = HFChatClient(model_path=model, tokenizer_path=base_model, dtype=args.dtype, trust_remote_code=True)
            else:
                llm = HFChatClient(model=model, tokenizer_path=base_model, trust_remote_code=True)
        else:
            # if ("Qwen" in args.model in args.model.lower()) and "SFT" in args.model:
            #     import vllm
            #     from vllm.sampling_params import SamplingParams

            #     llm = vllm.LLM(
            #         model=model,
            #         enable_prefix_caching=True,
            #         dtype=args.dtype,
            #         #trust_remote_code=True,
            #         tensor_parallel_size=args.gpus,
            #         model_impl="transformers",
            #         #   download_dir=os.environ["HF_MODELS"],
            #         gpu_memory_utilization=0.95,
            #         tokenizer=base_model
            #     )
            # else:
            import vllm
            from vllm.sampling_params import SamplingParams

            vllm_kwargs = {"max_num_seqs": args.max_num_seqs} if args.max_num_seqs else {}
            llm = vllm.LLM(
                    model=model,
                    enable_prefix_caching=True,
                    dtype=args.dtype,
                    #trust_remote_code=True,
                    tensor_parallel_size=args.gpus,
                    #   download_dir=os.environ["HF_MODELS"],
                    gpu_memory_utilization=0.95,
                    tokenizer=base_model,
                    **vllm_kwargs,
                )
    elif args.client == "openai":
        llm = OpenAIBatchClient(model_name=args.model)
    main(llm, args.dataset, args.personaHub, args.model, args.client, args.temperature, args.prompt_variant)

    if "llm" in locals():
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("Inference completed. Terminating process.")
    # Use os._exit(0) to bypass blocked vLLM process joins
    os._exit(0)