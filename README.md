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


