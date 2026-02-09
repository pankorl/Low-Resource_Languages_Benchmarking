import argparse
import os
import sys
import yaml
import torch
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import evaluate
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, M2M100ForConditionalGeneration, MBartForConditionalGeneration
from datasets import load_dataset
import logging
from math import pi

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

MODEL_CONFIGS = {
    "nllb": {"name": "facebook/nllb-200-3.3B", "class": AutoModelForSeq2SeqLM},
    "mbart50": {"name": "facebook/mbart-large-50-many-to-many-mmt", "class": MBartForConditionalGeneration},
    "m2m100": {"name": "facebook/m2m100_1.2B", "class": M2M100ForConditionalGeneration}
}

LANG_CODES = {
    "nllb": {
        "nynorsk": "nno_Latn", "bokmål": "nob_Latn", "english": "eng_Latn", 
        "sami": "fin_Latn", "german": "deu_Latn"
    },
    "mbart50": {
        "nynorsk": "sv_SE", "bokmål": "sv_SE", "english": "en_XX", 
        "sami": "fi_FI", "german": "de_DE" 
    },
    "m2m100": {
        "nynorsk": "no", "bokmål": "no", "english": "en", 
        "sami": "fi", "german": "de" 
    }
}

def load_metrics():
    logger.info("Loading metrics...")
    metrics = {
        "bleu": evaluate.load("sacrebleu"),
        "chrf": evaluate.load("chrf"),
        "ter": evaluate.load("ter"),
    }
    try:
        metrics["comet"] = evaluate.load("comet")
    except Exception:
        logger.warning("COMET not loaded (install unbabel-comet).")
    return metrics

def load_hf_model(model_key, device):
    logger.info(f"Loading model: {MODEL_CONFIGS[model_key]['name']}...")
    conf = MODEL_CONFIGS[model_key]
    tokenizer = AutoTokenizer.from_pretrained(conf['name'])
    model = conf['class'].from_pretrained(
        conf['name'], 
        torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)
    return model, tokenizer

def validate_codes_strict(model_key, tokenizer, config_pairs):
    logger.info(f"Validating codes for {model_key}...")
    for pair in config_pairs:
        for lang in pair:
            code = LANG_CODES[model_key].get(lang)
            if not code:
                logger.error(f"CONFIG ERROR: No code for '{lang}' in LANG_CODES['{model_key}'].")
                sys.exit(1)
            is_valid = True
            if model_key == "nllb":
                if code not in tokenizer.additional_special_tokens: is_valid = False
            elif model_key == "mbart50":
                if code not in tokenizer.lang_code_to_id: is_valid = False
            elif model_key == "m2m100":
                try: tokenizer.get_lang_id(code)
                except Exception: is_valid = False
            if not is_valid:
                logger.error(f"INVALID CODE: Model '{model_key}' does not support code '{code}' ({lang}).")
                sys.exit(1)
    logger.info("Codes validated.")

def translate_batch(model, tokenizer, model_key, texts, src_lang, tgt_lang, device):
    src_code = LANG_CODES[model_key].get(src_lang)
    tgt_code = LANG_CODES[model_key].get(tgt_lang)
    
    if model_key in ["nllb", "mbart50", "m2m100"]:
        tokenizer.src_lang = src_code

    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
    try:
        if model_key == "nllb": forced_bos_token_id = tokenizer.convert_tokens_to_ids(tgt_code)
        elif model_key == "m2m100": forced_bos_token_id = tokenizer.get_lang_id(tgt_code)
        elif model_key == "mbart50": forced_bos_token_id = tokenizer.lang_code_to_id[tgt_code]
        else: forced_bos_token_id = None     
    except Exception:
        logger.error(f"GENERATION ERROR: Target code '{tgt_code}' failed for {model_key}.")
        sys.exit(1)

    with torch.no_grad():
        generated_tokens = model.generate(
            **inputs, 
            forced_bos_token_id=forced_bos_token_id, 
            max_new_tokens=512
        )
    return tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

def calculate_scores(predictions, references, sources, metrics):
    scores = {}
    if "bleu" in metrics:
        scores["BLEU"] = metrics["bleu"].compute(predictions=predictions, references=references)["score"]
    if "chrf" in metrics:
        scores["chrF++"] = metrics["chrf"].compute(predictions=predictions, references=references, word_order=2)["score"]
    if "ter" in metrics:
        scores["TER"] = metrics["ter"].compute(predictions=predictions, references=references)["score"]
    if "comet" in metrics:
        try:
            flat_refs = [r[0] for r in references]
            res = metrics["comet"].compute(predictions=predictions, references=flat_refs, sources=sources)
            scores["COMET"] = res["mean_score"] * 100 
        except Exception:
            scores["COMET"] = 0.0
    return scores

def find_best_worst_translations(predictions, references, sources):
    chrf = evaluate.load("chrf")
    best_item = {"score": -1, "idx": -1}
    worst_item = {"score": 101, "idx": -1}
    
    for i, (pred, ref) in enumerate(zip(predictions, references)):
        score = chrf.compute(predictions=[pred], references=[ref], word_order=2)["score"]
        if score > best_item["score"]:
            best_item = {"score": score, "idx": i, "pred": pred, "ref": ref[0], "src": sources[i]}
        if score < worst_item["score"]:
            worst_item = {"score": score, "idx": i, "pred": pred, "ref": ref[0], "src": sources[i]}
    return best_item, worst_item


# Visualization

def plot_overall_performance(df, output_dir):
    """Generates a summary chart of Model vs Average Score across ALL languages."""
    plt.figure(figsize=(10, 6))
    
    summary = df.groupby(['model', 'metric'])['score'].mean().reset_index()
    
    sns.barplot(data=summary, x='metric', y='score', hue='model', palette='viridis')
    plt.title("Overall Model Performance (Average across all languages)")
    plt.ylabel("Average Score")
    plt.xlabel("Metric")
    plt.grid(axis='y', alpha=0.3)
    plt.savefig(f"{output_dir}/overall_model_performance.png")
    plt.close()

def plot_bidirectional_averages(df, output_dir):
    """Groups Eng->Sami and Sami->Eng into 'English <-> Sami'."""
    plt.figure(figsize=(12, 8))
    
    df['pair_group'] = df.apply(lambda x: " <-> ".join(sorted([x['src'], x['tgt']])), axis=1)
    
    bi_summary = df.groupby(['model', 'pair_group', 'metric'])['score'].mean().reset_index()
    
    # One plot per metric
    metrics = bi_summary['metric'].unique()
    for metric in metrics:
        subset = bi_summary[bi_summary['metric'] == metric]
        
        plt.figure(figsize=(12, 6))
        sns.barplot(data=subset, x='pair_group', y='score', hue='model', palette='viridis')
        plt.title(f"Bidirectional Average Performance: {metric}\n(Higher is better)")
        plt.xticks(rotation=45, ha='right')
        plt.ylabel("Score")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/bidirectional_{metric}.png")
        plt.close()

def generate_visualizations(df_results, output_dir):
    os.makedirs(f"{output_dir}/heatmaps", exist_ok=True)
    os.makedirs(f"{output_dir}/barcharts", exist_ok=True)
    
    models = df_results['model'].unique()
    metrics = df_results['metric'].unique()
    
    # Heatmaps
    for model in models:
        for metric in metrics:
            subset = df_results[(df_results['model'] == model) & (df_results['metric'] == metric)]
            if subset.empty: continue
            try:
                pivot = subset.pivot(index='src', columns='tgt', values='score')
            except ValueError:
                pivot = subset.pivot_table(index='src', columns='tgt', values='score', aggfunc='mean')
            
            plt.figure(figsize=(10, 8))
            sns.heatmap(pivot, annot=True, cmap="magma", fmt=".1f")
            plt.title(f"{model} - {metric} (Directional)")
            plt.tight_layout()
            plt.savefig(f"{output_dir}/heatmaps/heatmap_{model}_{metric}.png")
            plt.close()

    # Bar Charts
    df_results['pair'] = df_results['src'] + " -> " + df_results['tgt']
    for metric in metrics:
        plt.figure(figsize=(14, 8))
        subset = df_results[df_results['metric'] == metric]
        pair_order = sorted(subset['pair'].unique())
        sns.barplot(data=subset, y='pair', x='score', hue='model', palette="viridis", order=pair_order)
        plt.title(f"Detailed Comparison - {metric}")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/barcharts/comparison_{metric}.png")
        plt.close()

    # 3. NEW: Overall & Bidirectional
    plot_overall_performance(df_results, output_dir)
    plot_bidirectional_averages(df_results, output_dir)

def generate_latex_table(structured_results, output_file):
    models = sorted(structured_results.keys())
    if not models: return
    first_model = models[0]
    if not structured_results[first_model]: return
    first_pair = next(iter(structured_results[first_model]))
    metrics = list(structured_results[first_model][first_pair].keys())
    
    latex = "\\begin{table}[ht]\n\\centering\n\\small\n\\begin{tabular}{|l|l|" + "c|" * len(models) + "}\n\\hline\n"
    latex += "\\textbf{Pair} & \\textbf{Metric} & " + " & ".join([f"\\textbf{{{m.upper()}}}" for m in models]) + " \\\\\n\\hline\n"

    pairs_map = {}
    for model, pairs in structured_results.items():
        for pair, metric_vals in pairs.items():
            if pair not in pairs_map: pairs_map[pair] = {}
            for met, val in metric_vals.items():
                if met not in pairs_map[pair]: pairs_map[pair][met] = {}
                pairs_map[pair][met][model] = val

    for pair in sorted(pairs_map.keys()):
        first_row = True
        for metric in metrics:
            row = ""
            if first_row:
                row += f"\\multirow{{4}}{{*}}{{{pair}}} & {metric} "
                first_row = False
            else:
                row += f" & {metric} "
            for model in models:
                val = pairs_map[pair][metric].get(model, 0.0)
                all_vals = [pairs_map[pair][metric].get(m, 0.0) for m in models]
                is_best = (val == max(all_vals)) and (val > 0)
                row += f"& \\textbf{{{val:.1f}}} " if is_best else f"& {val:.1f} "
            latex += row + "\\\\\n"
        latex += "\\hline\n"
    latex += "\\end{tabular}\n\\caption{Evaluation Results}\n\\label{tab:results}\n\\end{table}"
    with open(output_file, 'w') as f: f.write(latex)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    with open(args.config, 'r') as f: config = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Running on {device}")
    
    metrics_engine = load_metrics()
    flat_results = []
    structured_results = {}
    qualitative_log = [] 
    
    # New: List to hold CSV data for Excel export
    csv_examples = []
    
    output_dir = config.get("analysis_dir", "analysis_results")
    os.makedirs(output_dir, exist_ok=True)

    for model_key in config["models_to_run"]:
        if model_key not in MODEL_CONFIGS: continue
        
        # 1. Load Model
        model, tokenizer = load_hf_model(model_key, device)
        validate_codes_strict(model_key, tokenizer, config["language_pairs"])

        structured_results[model_key] = {}
        logger.info(f"\n{'='*40}\nMODEL: {model_key}\n{'='*40}")
        qualitative_log.append(f"\n{'='*40}\nMODEL: {model_key}\n{'='*40}")
        
        # 3. Benchmarks
        logger.info("Running Benchmarks...")
        qualitative_log.append("--- BENCHMARKS ---")
        benchmarks = config.get("benchmark_sentences", {})
        
        for src_lang, tgt_lang in config["language_pairs"]:
            if src_lang in benchmarks:
                bench_src = benchmarks[src_lang]
                try:
                    res = translate_batch(model, tokenizer, model_key, [bench_src], src_lang, tgt_lang, device)
                    pred = res[0]
                except Exception:
                    pred = "ERROR"
                qualitative_log.append(f"\n[{src_lang} -> {tgt_lang}]\nInput:  {bench_src}\nOutput: {pred}")
                
                # Add to CSV list
                csv_examples.append({
                    "Model": model_key, "Pair": f"{src_lang}->{tgt_lang}", "Type": "Manual Benchmark",
                    "Score (chrF)": "N/A", "Source": bench_src, "Reference": "N/A", "Prediction": pred
                })

        # 4. Dataset Eval
        logger.info("Running Dataset Evaluation...")
        qualitative_log.append("\n--- AUTOMATIC BEST/WORST EXAMPLES ---")
        
        for src_lang, tgt_lang in config["language_pairs"]:
            pair_name = f"{src_lang} -> {tgt_lang}"
            print(f"Processing {pair_name}...", end=" ", flush=True)

            try:
                src_code_ds = LANG_CODES["nllb"].get(src_lang)
                tgt_code_ds = LANG_CODES["nllb"].get(tgt_lang)
                
                ds_src = load_dataset("facebook/flores", name=src_code_ds, split="devtest", trust_remote_code=True)
                ds_tgt = load_dataset("facebook/flores", name=tgt_code_ds, split="devtest", trust_remote_code=True)
                
                src_texts = ds_src['sentence'][:config['num_samples']]
                ref_texts = [[t] for t in ds_tgt['sentence'][:config['num_samples']]]
                
                predictions = translate_batch(model, tokenizer, model_key, src_texts, src_lang, tgt_lang, device)
                scores = calculate_scores(predictions, ref_texts, src_texts, metrics_engine)
                structured_results[model_key][pair_name] = scores
                
                for m, v in scores.items():
                    flat_results.append({"model": model_key, "src": src_lang, "tgt": tgt_lang, "metric": m, "score": v})
                
                best, worst = find_best_worst_translations(predictions, ref_texts, src_texts)
                
                # Log to text
                qualitative_log.append(f"\n>>> PAIR: {pair_name}")
                qualitative_log.append(f"🟢 BEST (Score: {best['score']:.1f})\n   Src: {best['src']}\n   Ref: {best['ref']}\n   Pred: {best['pred']}")
                qualitative_log.append(f"🔴 WORST (Score: {worst['score']:.1f})\n   Src: {worst['src']}\n   Ref: {worst['ref']}\n   Pred: {worst['pred']}")

                # Add to CSV list
                csv_examples.append({
                    "Model": model_key, "Pair": pair_name, "Type": "Best (chrF++)",
                    "Score (chrF)": round(best['score'], 2), "Source": best['src'], "Reference": best['ref'], "Prediction": best['pred']
                })
                csv_examples.append({
                    "Model": model_key, "Pair": pair_name, "Type": "Worst (chrF++)",
                    "Score (chrF)": round(worst['score'], 2), "Source": worst['src'], "Reference": worst['ref'], "Prediction": worst['pred']
                })

                print(f"Done. (BLEU: {scores.get('BLEU', 0):.1f})")

            except Exception as e:
                print("FAILED.")
                logger.error(f"\n❌ ERROR: {e}")
                sys.exit(1)

        del model
        del tokenizer
        torch.cuda.empty_cache()

    if flat_results:
        # 1. Save Raw Data
        df = pd.DataFrame(flat_results)
        df.to_json(os.path.join(output_dir, "raw_results.json"))
        
        # 2. Save Qualitative CSV (New!)
        df_examples = pd.DataFrame(csv_examples)
        df_examples.to_csv(os.path.join(output_dir, "translation_examples.csv"), index=False)
        
        # 3. Generate Visualizations
        generate_visualizations(df, output_dir)
        
        # 4. Generate LaTeX
        generate_latex_table(structured_results, os.path.join(output_dir, "results_table.tex"))
        
        # 5. Save Text Log
        with open(os.path.join(output_dir, "qualitative_analysis.txt"), "w") as f:
            f.write("\n".join(qualitative_log))
            
        logger.info(f"\n✅ Success! Results saved to '{output_dir}'.")
        logger.info(f"   - Check 'translation_examples.csv' for the list of good/bad translations.")
        logger.info(f"   - Check 'overall_model_performance.png' for the summary graph.")
    else:
        logger.error("\n❌ No results generated.")

if __name__ == "__main__":
    main()