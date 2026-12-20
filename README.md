The first iteration of this translation model was trained on ~130k en-es pairs downloaded from the following link, and yields modest results
    `https://www.manythings.org/anki/spa-eng.zip`

# Architecture

## Sequence format

Every training example is:

```
[<2en>] + encode(english) + [<2es>] + encode(spanish) + [<eos>]
```

At inference, the prompt is just the first part, `[<2en>] + encode(english) + [<2es>]`. The
model has learned that after `<2es>` comes Spanish, then `<eos>`. **That's the "trigger":**
it isn't anything in the architecture, just a pattern the model learned from seeing it in every
training example.

**Note**: I only used 10M lines of this dataset to avoid long training times. Once the dataset is extracted, use this command to randomly sample as many pairs as you like from the set

```
paste -d '\t' OpenSubtitles.en-es.en OpenSubtitles.en-es.es | shuf -n 3000000 > sample.tsv
```

I would recommend inspecting the sampled data and make sure that it looks OK. Most of the filtering that gets applied in the next section comes from reading the sampled translations and trying to figure out how best to remove what we don't want

# Using More Data
In the data directory there are two python scripts that can be used to generate the train, test and evaluation datasets.

- `preprocess_dataset.py`
    - This script takes data from supported sources and preprocesses it into a standard format. It currently supports data from Tatoeba and OpenSubtitles (i.e both sources listed in this file)
- `prepare_data.py`
    - This file takes one or more preprocessed dataset files, applied normalization and processing to remove artifacts which cause problems in training, and produced the train.tsv, test.tsv and val.tsv files

# Training the Tokenizer
The current implementation of the BPE tokenization algorithm is lacking several optimizations. For that reason I suggest training the tokenizer on a subset of the full processed dataset. I used 1_000_000 pairs from the dataset to generate a vocab size of 16k

## More notes on tokenization
Faster training of the tokenizer. It is very slow...
```
"Incremental BPE training: maintain pair counts + an inverted index (pair → words) + a max-heap with lazy deletion; after each merge, update only the affected words. See Re-Pair (Larsson & Moffat 2000) and subword-nmt's learn_bpe.py."
```
Once that improvement is made, implement the tokenizer in rust and use python bindings (use `PyO3` and `maturin`) so that we don't have to wait 2 hours to train the tokenizer each time.

# Training the Model
The file `train.py` is set up to execute a training run on the model. It will store checkpoints every `--eval-interval`, overwriting the previous best checkpoint if the current model's chrF score is better than the existing checkpoint. It expects to find train.tsv, val.tsv and test.tsv in a hardcoded location (./data/prepared), relative to the project root. 

```
python train.py --max-steps=10000 --eval-interval=1000 --log-interval=100 --out=checkpoints/best.pt --log=checkpoints/log.jsonl
```

Once completed, plot the training performance plots with

```
python plot_training.py checkpoints/log.jsonl --show
```

# Running the Model
The module `translate.py` contains functions necessary to run an english prompt through a mode and produce a spanish translation. `cli.py` makes this available from the command line. The first positional argument is the english prompt to translate.

```
python cli.py "Translate this sentence to spanish."
```

If the first positional argument is omitted, the program runs in interactive mode. Continue passing in english prompts and the model will produce spanish translations until the program is quit. 

## Flags
The following optional arguments are available to customize how the model is run. 
`--checkpoint`  - Select a specific training checkpoint to run the model from. The default is the latest training run over all of the training data
`--tokenizer`   - Select a specific tokenizer for this run. If omitted, the program loads the tokenizer used to train the selected checkpoint
`--device`      - Accepts `cuda` or `cpu`. The default option selects `cuda` if it is available, and falls back to `cpu` if not
`--tokens`      - Prints token counts for each translation if enabled
