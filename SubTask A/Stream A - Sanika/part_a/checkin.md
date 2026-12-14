# Week 3 check-in: Student A

## Slide
**You can find the idiomatic picture without reading the sentence**
- Captions only, no sentence, no idiom: 54% (chance 20%)
- Pictures only (CLIP, no text): 54%
- Why: a person is in 84% of idiomatic images, 28% of literal ones
- On the official metric (Train): 38% top-1 against 20% random
- Top systems reach 93% on Test, so the shortcut explains only part of the task

Figures: `results/chart_idiom_image.png`, `results/example_shortcut.png`

## What to say (about a minute)
"I tried to score well without understanding anything. I hid the sentence and the idiom and only looked at the pictures or their captions. A simple word-counting model on the captions, and an off-the-shelf image model on the pictures, each found the idiomatic picture more than half the time. The main reason seems to be that idiomatic pictures usually show people. This does not mean the good models are cheating, because they score far higher than this, but we should report idiomatic and literal results separately."

## Likely questions
- **Is it cheating if idioms really are about people?** Partly the language, not only the images. The point is that a model can use it without understanding the idiom.
- **Is CLIP really blind?** It never sees the idiom or the sentence. It was pretrained on pictures with text, and our classifier learns from other compounds' labels.
- **Why 54% there but 38% here?** 54% is finding the idiomatic image. In Train only 38 of 70 sentences are idiomatic, so on literal sentences that image is the wrong answer.
- **What happened on Test?** 20%, on only 15 items. Too few to say.
- **How do you know which image is which?** Worked out from the sense label and gold order.

## Ask the professor
1. Do we frame this as "a measurable shortcut with limited effect"?
2. Is CLIP ViT-B/32 enough, or should we also try the larger ViT-L/14?
3. Is the AI help we used acceptable, and how should we disclose it?
