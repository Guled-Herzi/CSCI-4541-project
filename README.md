## Learning When to Translate

### by Guled Herzi, Yahye Abdukadir, Abdirahman Hassan, and Ishak Hussein
 
Can a translator start earlier without losing accuracy? We simulated English-to-Spanish translation one word at a time. A classifier decides whether to READ another English word or WRITE the next Spanish token using a frozen OPUS-MT translator.

We compared contextual and hybrid DistilBERT classifiers with fixed waiting schedules on 1,000 held-out OPUS-100 sentences. No selected learned policy reduced Average Lagging by 20% while staying within one BLEU point of wait-5 (40.48 BLEU, 5.37 Average Lagging).

Run the project
Follow the [Python 3.10 setup and experiment instructions](simultaneous_translation/README.md) for the unit tests, a small end-to-end run, and the 1,000-sentence training experiment. The first run downloads the dataset and pretrained models.

For the 5,000-sentence experiment, use a fresh run directory, set --train 5000, and pass --batch 32 to each cost.py stage. 

### Experimental Results

The final evaluation results are available below.

- [1,000 training sentences](simultaneous_translation/results/penalty1000/cost/test.csv)
- [5,000 training sentences](simultaneous_translation/results/penalty5000/cost/test.csv)

Model checkpoints and intermediate training files are excluded
from Git due to their size.
