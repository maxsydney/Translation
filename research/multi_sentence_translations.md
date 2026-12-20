One issue that has become obvious during testing the model is that for English prompts containing multiple sentences, the model
often prefers to insert the `<eos>` token after the first period.

The initial hypothesis is that a large amount of the training data is made up of a single English sentence, and the model
has learned that bias in the training data, and computes a large probability of an `<eos>` following a period in the
translated output

TODO:

- Quantify the split of single vs multi-sentence spanish translations in the training dataset
