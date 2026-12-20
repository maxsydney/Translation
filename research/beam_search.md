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

