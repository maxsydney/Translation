One issue that has become obvious during testing the model is that for English prompts containing multiple sentences, the model
often prefers to insert the `<eos>` token after the first period.

Here is an example of the model dropping the second sentence

```
en> This is a translation app for translating between English and Spanish. It is running on a model based on the transformer architecture
es> Es una aplicación de traducción para traducir entre inglés y español.
```

And here is an example of the model doing the opposite. It translates only the second English sentence and drops the first

```
en> There are 24 hours in a day. The sky is blue
es> El cielo es azul.
```

If the multi-sentence English prompt can be translated into a single Spanish sentence, using a comma or conjunctins, it will translate
the entire prompt

```
en> Hello, good morning. We are going to be translating some english into spanish today
es> Hola, buenos días, vamos a traducir un poco de inglés en español hoy.

en> This is a sentence. And this is another sentence.
es> Esto es una oración y esta es otra oración.
```

My initial hypothesis is that a large amount of the training data is made up of a single English sentence, and the model
has learned that bias in the training data, and computes a large probability of an `<eos>` following a period in the
translated output. That would explain why the model often decides to finish the translation after the first period in 
the Spanish translation, however it doesn't explain why why it chose to translate the second English sentence and not
the first in the `There are 24 hours in a day. The sky is blue` prompt.

TODO:

- Quantify the split of single vs multi-sentence spanish translations in the training dataset
