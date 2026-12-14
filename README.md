# CS4120 Hate Speech Detection

Can a simple text classifier tell hate speech apart from offensive language? This repository contains our TF-IDF logistic regression experiment. It predicts one of three labels for each tweet. **Content note:** The data and some output files contain slurs and offensive language.

## Run it

Clone this repository and open a terminal in its root folder. Use 64-bit Python 3.12. The experiment runs on a CPU, and the dependencies are pinned in [requirements.txt](requirements.txt).

Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train_lr.py
.\.venv\Scripts\python.exe train_rules.py
.\.venv\Scripts\python.exe -m unittest -v
```

macOS or Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train_lr.py
python train_rules.py
python -m unittest -v
```

## Data and results

The [Davidson et al. dataset](https://ojs.aaai.org/index.php/ICWSM/article/view/14955) is included as [24,783 cleaned tweets](data/tweets.csv.gz). We mask URLs and user mentions and use the [fixed train, development, and test split](data/splits.csv). The included English [HurtLex](https://github.com/valeriobasile/hurtlex) lexicon (Bassignana et al., 2018) is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and is used with our identity-term list for the masking experiment. See the [Davidson dataset source](https://github.com/t-davidson/hate-speech-and-offensive-language/blob/master/data/labeled_data.csv) and [license](data/Davidson-LICENSE.txt).

We use word and character n-grams, balanced class weights, and development macro F1 to choose the regularization strength. The selected model reached **88.86% accuracy and 0.7344 macro F1** on 2,478 held-out tweets. Running the script regenerates [results/lr](results/lr), which contains the predictions, per-class scores, confusion matrix, keyword masking results, scores by annotator agreement, and runtime.

## BERT model

[train_bert.py](train_bert.py) fine-tunes bert-base-uncased on the same split and cleaned text. It needs two extra packages, PyTorch and Hugging Face Transformers, pinned in [requirements-bert.txt](requirements-bert.txt). The first run downloads the pretrained model (about 440 MB) from Hugging Face. From the repository root, with the environment active, run

```bash
python -m pip install -r requirements-bert.txt
python train_bert.py --smoke
python train_bert.py
python compare.py
```

The smoke run is a two-minute check on 512 tweets that writes only to data/local. The full run tries learning rates 2e-5 and 3e-5 for three epochs each, keeps the best by development macro F1, and writes [results/bert](results/bert). It uses an NVIDIA GPU or Apple Silicon when available. The reference run took about 35 minutes on an Apple M1 Pro, and training on a CPU alone takes several hours. Results on another GPU can differ slightly.

The selected model (learning rate 3e-5, epoch 3) reached **88.78% accuracy and 0.7573 macro F1** on the same 2,478 test tweets, with hate speech F1 of 0.459 compared with 0.392 for logistic regression. [results/comparison.csv](results/comparison.csv) compares the models side by side. On macOS, keep the virtual environment outside iCloud-synced folders such as Desktop, which can make imports very slow.
