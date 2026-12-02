# GPT model settings. Vocabulary and special-token ids come from the trained tokenizer.
from pathlib import Path
import sys

from tokenizers import Tokenizer

# Paths
GPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = GPT_DIR.parents[1]
TOKENIZER_DIR = PROJECT_ROOT / "models" / "tokenizer"
PREPROCESSING_DIR = PROJECT_ROOT / "models" / "preprocessing"
SPLITS_DIR = PROJECT_ROOT / "datasets" / "splits"
TOKENIZER_PATH = TOKENIZER_DIR / "artifacts" / "tokenizer.json"
VAL_PATH = SPLITS_DIR / "val.parquet"

for path in (TOKENIZER_DIR, PREPROCESSING_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import tokenizer_config

_tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
VOCAB_SIZE = _tokenizer.get_vocab_size()
PAD_ID = _tokenizer.token_to_id(tokenizer_config.PAD_TOKEN)
BOS_ID = _tokenizer.token_to_id(tokenizer_config.BOS_TOKEN)
EOS_ID = _tokenizer.token_to_id(tokenizer_config.EOS_TOKEN)
del _tokenizer

# Model size
N_LAYER = 6  # Six blocks: a small model that trains in about 3 hours on one GPU.
N_HEAD = 8  # Eight heads divide the 512-wide representation into 64 dimensions each.
D_MODEL = 512
CONTEXT_LENGTH = 256  # A short context keeps attention memory and training time small.
DROPOUT = 0.1

# Generation
SEED = 42
DEMO_BATCH_SIZE = 2  # One Arabic and one English validation article.
MAX_NEW_TOKENS = 24  # Short samples keep the untrained model demo quick.
TEMPERATURE = 0.8
TOP_K = 50
TOP_P = 0.9  # keep only the smallest set of tokens that together hold 90% of the probability
REPETITION_PENALTY = 1.15  # logits of tokens seen in the last REPETITION_WINDOW tokens are divided (or multiplied if negative) by this; 1.0 = off
REPETITION_WINDOW = 64  # only recent tokens are penalized, so common words (the, في) are not punished for the whole text
NO_REPEAT_NGRAM_SIZE = 3  # a sequence of this many tokens can never appear twice in a sample; 0 = off