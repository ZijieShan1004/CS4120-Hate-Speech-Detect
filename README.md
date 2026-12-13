# CS4120 Hate Speech Detection

Can a simple text classifier tell hate speech apart from offensive language? This repository contains our TF-IDF logistic regression experiment. It predicts one of three labels for each tweet. **Content note:** The data and some output files contain slurs and offensive language.

## Run it

Clone this repository and open a terminal in its root folder. Use 64-bit Python 3.12. The experiment runs on a CPU, and the dependencies are pinned in [requirements.txt](requirements.txt).

Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train_lr.py
.\.venv\Scripts\python.exe -m unittest -v
```

macOS or Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train_lr.py
python -m unittest -v
```

## Data and results

The [Davidson et al. dataset](https://ojs.aaai.org/index.php/ICWSM/article/view/14955) is included as [24,783 cleaned tweets](data/tweets.csv.gz). We mask URLs and user mentions and use the [fixed train, development, and test split](data/splits.csv). The included English [HurtLex](https://github.com/valeriobasile/hurtlex) lexicon (Bassignana et al., 2018) is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and is used with our identity-term list for the masking experiment. See the [Davidson dataset source](https://github.com/t-davidson/hate-speech-and-offensive-language/blob/master/data/labeled_data.csv) and [license](data/Davidson-LICENSE.txt).

We use word and character n-grams, balanced class weights, and development macro F1 to choose the regularization strength. The selected model reached **88.86% accuracy and 0.7344 macro F1** on 2,478 held-out tweets. Running the script regenerates [results/lr](results/lr), which contains the predictions, per-class scores, confusion matrix, keyword masking results, scores by annotator agreement, and runtime.
