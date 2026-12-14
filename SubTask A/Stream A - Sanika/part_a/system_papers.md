# Four AdMIRe system papers (Subtask A, English)

Prepared from tool-generated readings of each paper, not a page-by-page read. Open each one before you cite it.
Top-1 accuracy is for the 15 Test items and the 100 Extended Evaluation items.

| Team | Approach | Test | Extended |
|---|---|---|---|
| PALI-NLP | Large language model (GPT-o1), captions refined with visual features | 0.93 | 0.83 |
| dutir914 | Voting ensemble of fine-tuned CLIP and Qwen2.5-VL | 0.93 | 0.79 |
| AlexUNLP-NB | LLM decides the sense and paraphrases, then CLIP ranks the images | 0.93 | 0.72 |
| daalft | Zero-shot pipeline with GPT-4o, Claude 3.5 Sonnet and o1-preview | 0.87 | 0.81 |

## PALI-NLP (You, Mei and Zhou), pages 1211-1216
No model training. It first works out the sense, then scores each image and checks its own ranking. The authors say zero-shot LLMs lean toward idiomatic readings and add literal examples to counter this. Removing the caption refinement lowers top-1 clearly.
**For us:** another sign that the idiomatic/literal split matters.
https://aclanthology.org/2025.semeval-1.161.pdf

## dutir914 (Wang et al.), pages 1198-1203
Combines CLIP fine-tuned on synthetic idiom images with a vision-language model. Adding one synthetic set raised the CLIP part from 0.47 to 0.93 on Test, while Extended stayed at 0.46. The authors suggest their fine-tuning data leaned toward idiomatic use.
**For us:** a high score on 15 Test items did not carry over.
https://aclanthology.org/2025.semeval-1.159/

## AlexUNLP-NB (Badran, Nawar and El-Makky), pages 546-550
A language model labels the sentence idiomatic or literal. Idioms are rewritten as plain meanings. A zero-shot CLIP-style model then ranks the images.
**For us:** their CLIP step gets the meaning as text. Ours gets no text.
https://aclanthology.org/2025.semeval-1.76/

## daalft (Alfter), pages 127-140
Classifies the sense, then ranks images (or captions in the text-only setting). On Extended, accuracy was 0.94 for literal and 0.65 for idiomatic items. The paper mentions dataset artifacts as a possible concern but does not test for them.
**For us:** reports results by sense, which our draft recommends.
https://aclanthology.org/2025.semeval-1.19/
