# Machine Learning — Study Notes (sample document)

## Supervised vs unsupervised learning
Supervised learning trains on labelled examples, for example emails marked spam or not spam, and learns to predict the label for new inputs. Unsupervised learning finds structure in data without labels, for example grouping customers into segments with K-Means clustering.

## Overfitting
Overfitting happens when a model memorises the training data, including its noise, and performs poorly on new data. Signs: very high training accuracy but much lower validation accuracy. Fixes include more training data, regularisation (L1 or L2), dropout in neural networks, early stopping, and simpler models.

## Evaluation metrics
Accuracy is the share of correct predictions, but it is misleading on imbalanced data. Precision is the share of predicted positives that are truly positive. Recall is the share of actual positives the model finds. The F1 score is the harmonic mean of precision and recall.

## Embeddings and vector databases
An embedding is a list of numbers that represents the meaning of a text, image or other item; similar items get similar embeddings. A vector database such as Endee stores embeddings and finds the most similar ones quickly using approximate nearest-neighbour search, for example the HNSW graph algorithm. This powers semantic search, recommendations and Retrieval-Augmented Generation (RAG).

## Retrieval-Augmented Generation (RAG)
RAG improves an LLM's answers by first retrieving relevant passages from your own documents and then asking the model to answer using only those passages. This reduces hallucinations and lets the answer cite its sources.
