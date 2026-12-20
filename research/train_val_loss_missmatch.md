- Understand why training loss is much higher than val loss (2.43 vs 1.25 on last training run) -> Done, due to label_smoothing. Update this
    - Dropout on the training run should bump this up a little, but configured at 0.1 this is not likely the whole story
    - Similarly, the model is trained on data with corruption enabled. This was important for the perfect grammar used in the Tatoeba dataset, but because less important when the OpenSubtitles dataset was added, since it naturally includes grammar and spelling errors
    - The training dataset is made up of 98% OpenSubtitles samples, where the val dataset is only 77% (the rest being Tatoeba)
        - Likely the Tatoeba samples in the val dataset are easier/shorter, so the model scores better on them
    - Try running `val_loss` over the train and val datasets for only OpenSubtitles. Expect to see the same score if the train/val mix hypothesis is the correct one

