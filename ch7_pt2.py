from sentence_transformers import SentenceTransformer
import torch

model = SentenceTransformer('all-MiniLM-L6-v2')

sentences = [
    "How do I train a neural network?",
    "What is the learning rate in machine learning?",
    "Gradient descent minimizes the loss function by adjusting weights.",
    "How do I fine-tune a pretrained language model?",
    "PyTorch is a popular deep learning framework.",
    "The weather today is sunny and warm.",
    "Overfitting happens when a model memorizes training data instead of generalizing.",
    "Dropout randomly disables neurons during training to prevent overfitting.",
    "How do embeddings represent meaning as numbers?",
    "I like to eat pasta for dinner.",
    "Cosine similarity measures the angle between two vectors.",
    "Which optimizer should I use for training a neural net?",
    "Adam optimizer adapts the learning rate for each parameter automatically.",
    "The capital of France is Paris.",
    "Batch normalization helps stabilize training by normalizing layer inputs.",
    "What is the difference between BERT and GPT architectures?",
    "Transfer learning lets you reuse a pretrained model for a new task.",
    "The stock market went up significantly today.",
    "How do I evaluate whether my machine learning model is actually good?",
    "A confusion matrix shows which classes the model gets mixed up.",
]

query = "How do I train a model?"

all_embeddings = model.encode(sentences + [query], convert_to_tensor=True)
sentence_embeddings = all_embeddings[:-1]
query_embedding = all_embeddings[-1]

query_norm = query_embedding / query_embedding.norm()
sent_norms = sentence_embeddings / sentence_embeddings.norm(dim=1, keepdim=True)
scores = sent_norms @ query_norm

ranked = scores.argsort(descending=True)

print(f'query: "{query}"\n')
print("top 5 most semantically similar:")
for rank, idx in enumerate(ranked[:5]):
    print(f"  {rank+1}. [{scores[idx]:.3f}]  {sentences[idx]}")
 
print(f"\nbottom 3 (least related — confirms semantic understanding, not keyword matching):")
for idx in ranked[-3:]:
    print(f"  [{scores[idx]:.3f}]  {sentences[idx]}")
 
# ---- this IS the retrieval step of RAG ----
# your 20 sentences  = the knowledge base / document store
# the query          = a user's question
# the scores         = relevance ranking
# in a real RAG system you'd take the top 3-5 and feed them to an LLM as context.
# the only piece missing here is the vector database (stores embeddings at scale)
# and the LLM call at the end.
print("\n--- what this is ---")
print("documents: 20 sentences  |  query: user question  |  scores: relevance ranking")
print("this is exactly the retrieval step of RAG.")
print("add a vector database + an LLM call and you have a full RAG pipeline.")