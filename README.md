# IMDB Sentament Analysis

This is a simple example of sentiment analysis using transfer learning


## Outline

This project creates a task-specific head for a sentance transfomer. It creates a custom NN to learn the frozen embeddings generated from the sentance transformer. This is a simple example of how sentament analysis can be done on a text dataset without having to train your own embedding model - making it sutable for small datasets.

## Project

`train.py` loads the IMDB dataset, creates a test/train split and trains either SimpleNN or NN2 using binary cross entropy with loss lodgits, Adam and validation loss based early stopping. call with either `NN2` or `SimpleNN` (e.g `python3 train.py NN2`)

`test.py` allows a user to enter a movie review to see what the sentiment prediction of the model is for that review

## Setup

Standard venv setup and req installing:

```
python3 -m venv .venv
source .venv/bin/activate # (for mac)
pip3 install -r requirements.txt
```

done in `python3.12.9`, use `pyenv` to use the `.python-version` file to auto set your python version