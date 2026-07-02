# Sentiment Analysis with Spam Filtering

A two-stage pipeline for classifying movie reviews as positive or negative, where the dataset also contains spam emails carrying random labels.

## Problem

The dataset mixes real movie reviews with spam-style emails. The email samples have randomly assigned sentiment labels, so a classifier trained on the raw data ends up learning noise. Spam has to be identified and removed before sentiment classification can work properly.

## Approach

**Stage 1: Spam detection.**
No real spam labels exist in the data, so I used distant supervision: generating noisy proxy labels from a simple heuristic (whether the text starts with `"Subject:"`), then training a classifier on those proxies. The idea is that the heuristic is a highly precise but incomplete signal, and a trained classifier can generalise from it to catch other email-style content the keyword alone would miss.

Features are TF-IDF unigrams, and the classifier is logistic regression with class balancing. I also tried unsupervised k-means clustering as a simpler alternative, included in the notebook for comparison.

**Stage 2: Sentiment classification.**
A Multinomial Naive Bayes classifier, implemented from scratch (bag-of-words features, Laplace smoothing, log-probability scoring), applied only to samples that pass the spam filter.

## Repository contents

- `Task1.ipynb`: full pipeline, from data loading through to spam detection, sentiment classification, evaluation, and failure analysis.

Note: the original datasets and test-prediction outputs are not included in this repository.

## Techniques used

- TF-IDF vectorisation and logistic regression (scikit-learn)
- Multinomial Naive Bayes from scratch
- Distant supervision for weak/proxy labelling
- K-means clustering as an unsupervised comparison
- Cross-corpus evaluation on NLTK's `movie_reviews` corpus

## Notes

This was built as a learning project. AI assistance (Claude, Anthropic) was used for parts of the pipeline design discussion and code implementation; all experiments, results, and analysis were run and verified independently.
