The first iteration of this translation model was trained on ~130k en-es pairs downloaded from the following link, and yields modest results
    `https://www.manythings.org/anki/spa-eng.zip`
The main issues with the model trained on this data are
- All grammar is perfect. The model does a good job of translating gramatically correct english inputs into spanish translations
    - This behaviour was improved by adding random grammatical errors to the english inputs in training
    - It also does poorly for misspelled english inputs
        - Perhaps the model could improve by adding spelling noise to the inputs as well
        - I believe the reason for this poor performance is that a spelling error leads to the word being tokenized differently, and
          since the training data contains no spelling mistakes, the model has no idea that this misspelled word is actually strongly
          related to the word when spelled correctly
- The model trained on this dataset has about 18M parameters. It very quickly overfits the relatively small amount of training data

Rather than adding more heuristics like randomly introducing errors to the training data, I think the best approach is to simply train the
model on much more data which organically contains spelling and grammar errors. For the second iteration of this model I will use the following
dataset, which comes from the OpenSubtitles website (where users can submit subtitles for movies). This dataset is both
- Much larger (millions of en-es pairs)
- And likely contains natural spelling and grammar mistakes

The dataset can be downloaded from 
`https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2018/moses/en-es.txt.zip`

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

# Speeding up training
- Use length bucketing so that many of the pairs within a batch have similar length. This avoids mixing long and short pairs within a batch, and wasting a lot of time adding padding to the short pairs to match the length of the longest pair
- Compile the model with torch.compile

# Beam Search
This model implements beam search in the text generation step (forward pass). The reference and basis for this method is Google's Machine Translation System: Bridging the Gap between Human and Machine Translation.
Perhaps surprisingly, the model doesn't appear to improve it's score meaningfully evaluated against chrF when using Beam Search compared to Greedy.
It's not clear why this is the case for this model, as the paper suggests that implementing beam search gives a modest increase in
translation quality (albeit evaluated against a different metric). On an evaluation set of 2000 translation pairs, using parameters similar to those suggested in the paper (k=6, a=0.6), Beam Search gives the same output as Greedy on 1617 pairs. Scored by the model's own length-normalized log-probability (not chrF), it does better on 352 pairs, worse on 30, and ties on 1. So the search is finding outputs that the model prefers, but chrF doesn't improve (58.67 vs 58.72 for Greedy).
Evaluating the chrF score sensitivity over this same dataset with a range of alpha values suggests that larger (>1) values perform better than
smaller ones, but do not lead to a clear improvement.

One reason may be that chrF simply cannot understand valid variations on the same spanish phrase. Consider the following examples, which 
are taken from the eval dataset. Consider using a different tool for evaluation, which can understand these variations better (COMET
supposedly is a good tool for understanding this nuance)

| English | Reference | Greedy | Beam | chrF change |
|---|---|---|---|---|
| Tom hasn't seen the video yet. | Tom no ha visto el vídeo todavía. | (same as reference) | Tom aún no ha visto el vídeo. | -38 |
| Let's hurry. | Vamos de prisa. | Apurémonos. | Démonos prisa. | +27 |

`evaluation/beam_search.py` runs a sweep of the beam search parameters over a set of randomly sampled eval pairs, split into buckets of
different length english prompt tokens.

# Prefix LM
Ref: Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer sec 3.2
This paper suggests that switching to a prefix LM style model (i.e don't mask the prompt in the attention mask of the forward pass) leads to reasonable improvements
in model performance for the translation task (+1.05 to +3.20 BLEU across EnDe, EnFr and EnRo - Table 2). 




# Future Improvements
- Implement beam search for inference
    - Doesn't affect training so can be implemented on currently trained model
    - Normalize the score against sequence length, so that the search doesn't bias toward shorter translations
- Understand why training loss is much higher than val loss (2.43 vs 1.25 on last training run) -> Done, due to label_smoothing. Update this
    - Dropout on the training run should bump this up a little, but configured at 0.1 this is not likely the whole story
    - Similarly, the model is trained on data with corruption enabled. This was important for the perfect grammar used in the Tatoeba dataset, but because less important when the OpenSubtitles dataset was added, since it naturally includes grammar and spelling errors
    - The training dataset is made up of 98% OpenSubtitles samples, where the val dataset is only 77% (the rest being Tatoeba)
        - Likely the Tatoeba samples in the val dataset are easier/shorter, so the model scores better on them
    - Try running `val_loss` over the train and val datasets for only OpenSubtitles. Expect to see the same score if the train/val mix hypothesis is the correct one
- Implement gradient accumulation, so that a larger model can be trained on my local GPU
    - Current model size (50M params) is very close to using all available VRAM in training
    - Gradient accumulation allows expanding model size to ~150M parameters and still run on my 4070 12GB VRAM
