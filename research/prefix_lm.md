# Prefix LM
Ref: Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer sec 3.2
This paper suggests that switching to a prefix LM style model (i.e don't mask the prompt in the attention mask of the forward pass) leads to reasonable improvements
in model performance for the translation task (+1.05 to +3.20 BLEU across EnDe, EnFr and EnRo - Table 2). 

