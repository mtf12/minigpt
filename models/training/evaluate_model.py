# Final evaluation: the best model on the validation and test splits, one language at a time.
# Loss, accuracy and perplexity are measured exactly like the validation after every epoch (train_model.evaluate),
# on the articles of each language alone. Bits per character puts the two languages on one scale: an Arabic token
# covers fewer characters than an English one, so their perplexities cannot be compared directly.
# The test split is only read here, after training; nothing is chosen with it.
import json
import math
import sys

import numpy as np
import torch

import training_config as config
import encode_text
import gpt_model
import tokenizer_config
import train_model
import train_tokenizer


# Load the best model as it was trained (its own shape) and check it against the tokenizer saved next to it.
def load_best_model(device):
    checkpoint = torch.load(config.BEST_MODEL_PATH, map_location=device, weights_only=True)
    progress = checkpoint["progress"]
    shape = checkpoint.get("model_config")
    if shape and shape["context_length"] != config.CONTEXT_LENGTH:
        sys.exit(f"{config.BEST_MODEL_PATH.name} has a context of {shape['context_length']} tokens, but the windows "
                 f"are cut at {config.CONTEXT_LENGTH}. Restore gpt_config.py.")
    if train_model.tokenizer_fingerprint(config.SAVED_TOKENIZER_PATH) != progress["tokenizer"]:
        sys.exit(f"{config.SAVED_TOKENIZER_PATH} is not the tokenizer {config.BEST_MODEL_PATH.name} was trained with.")
    model = (gpt_model.GPTModel(**shape) if shape else gpt_model.GPTModel()).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, progress


# Encode the articles of a split into one token stream per language, like the training cache:
# every article is "title\n\ntext" between BOS and EOS. Also counts articles and characters.
def encode_split(path, tokenizer):
    pieces = {language: [] for language in tokenizer_config.LANGUAGES}
    counts = {language: {"articles": 0, "characters": 0} for language in tokenizer_config.LANGUAGES}
    for article, language in train_tokenizer.read_articles(path):
        pieces[language].append(np.array(encode_text.encode(tokenizer, article), dtype=np.uint16))
        counts[language]["articles"] += 1
        counts[language]["characters"] += len(article)
    return {language: {**counts[language], "ids": np.concatenate(pieces[language])} for language in pieces}


# Bits the model needs per character of text: the total loss of the stream (in nats), converted to bits and
# divided by the characters. It includes the BOS / EOS targets, which are a tiny part of the stream.
def bits_per_character(metrics):
    return metrics["loss"] * metrics["targets"] / (metrics["characters"] * math.log(2))


# Join the metrics of several streams: every one counts as much as it has targets (tokens that were predicted).
def combine(parts):
    targets = sum(p["targets"] for p in parts)
    loss = sum(p["loss"] * p["targets"] for p in parts) / targets
    both = {
        "articles": sum(p["articles"] for p in parts),
        "characters": sum(p["characters"] for p in parts),
        "tokens": sum(p["tokens"] for p in parts),
        "targets": targets,
        "loss": loss,
        "accuracy": sum(p["accuracy"] * p["targets"] for p in parts) / targets,
        "perplexity": math.exp(loss),
    }
    both["bits_per_character"] = bits_per_character(both)
    return both


# Loss, accuracy, perplexity and bits per character of every language stream, and of both together.
def evaluate_streams(model, device, streams):
    run = {"model": model, "device": device}
    results = {}
    for language, stream in streams.items():
        metrics = train_model.evaluate(run, stream["ids"])
        metrics.update(articles=stream["articles"], characters=stream["characters"],
                       tokens=len(stream["ids"]), targets=len(stream["ids"]) - 1)
        metrics["bits_per_character"] = bits_per_character(metrics)
        results[language] = metrics
    results["both"] = combine(list(results.values()))
    return results


# Print the results of one split as a table: a row per language and one for both together.
def print_results(split, results):
    print(f"\n  {split}")
    print(f"    {'':<9}{'articles':>10}{'tokens':>13}{'loss':>9}{'accuracy':>11}{'perplexity':>12}{'bits / char':>13}")
    for language in [*tokenizer_config.LANGUAGES, "both"]:
        m = results[language]
        name = tokenizer_config.LANGUAGE_NAMES.get(language, "Both")
        print(f"    {name:<9}{m['articles']:>10,}{m['tokens']:>13,}{m['loss']:>9.4f}"
              f"{m['accuracy']:>11.2%}{m['perplexity']:>12.2f}{m['bits_per_character']:>13.3f}")


# Evaluate the best model on the given splits, print the tables and save them to evaluation.json.
def run_evaluation(splits=("validation", "test")):
    print("\n### 14) Final evaluation of the best model, per language")
    device = gpt_model.select_device()
    model, progress = load_best_model(device)
    tokenizer = encode_text.load_tokenizer(config.SAVED_TOKENIZER_PATH)
    print(f"  {'model:':<10}epoch {progress['best_epoch']}, validation loss {progress['best_val_loss']:.4f} during training")
    print(f"  {'device:':<10}{device}")

    paths = {"validation": config.VAL_PATH, "test": config.TEST_PATH}
    all_results = {}
    for split in splits:
        all_results[split] = evaluate_streams(model, device, encode_split(paths[split], tokenizer))
        print_results(split, all_results[split])

    if "validation" in all_results:  # the same data as in training, so the loss must match (up to a small gap)
        now = all_results["validation"]["both"]["loss"]
        gap = abs(now - progress["best_val_loss"])
        print(f"\n  validation loss now {now:.4f} vs {progress['best_val_loss']:.4f} in training: "
              + ("matches." if gap < 0.02 else "DIFFERENT, check the tokenizer and the model before trusting these numbers."))

    config.EVALUATION_PATH.write_text(json.dumps(all_results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"  saved to: {config.EVALUATION_PATH}")  # nothing is returned, so a notebook cell shows only the tables
