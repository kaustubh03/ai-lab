from transformers import BertTokenizer, BertModel
import torch
import matplotlib.pyplot as plt

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased')
model.eval()

sentence = "The trophy didn't fit in the suitcase because it was too big"
#tokenize the sentence
inputs = tokenizer(sentence, return_tensors='pt')
tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
print("tokens:", tokens)
with torch.no_grad():
    outputs = model(**inputs)

print(f"\n{len(outputs.attentions)} layers, each shape: {outputs.attentions[0].shape}")


avg_attention = (torch.stack(list(outputs.attentions)).squeeze(1).mean(dim=(0,1)).numpy())

# ---- 4. find where "it" attends ----
it_idx       = tokens.index("it")
it_attention = avg_attention[it_idx]         # one row: attention from "it" to every token
top_idx      = it_attention.argmax()
 
print(f"\n'it' is at position {it_idx}")
print(f"'it' attends most strongly to: '{tokens[top_idx]}' (position {top_idx})")
 
print("\nattention from 'it' to each token:")
for tok, score in zip(tokens, it_attention):
    bar = "█" * int(score * 60)
    print(f"  {tok:12s}  {score:.4f}  {bar}")
 
# ---- 5. plot the full heatmap ----
fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(avg_attention, cmap="Blues")
 
ax.set_xticks(range(len(tokens)))
ax.set_yticks(range(len(tokens)))
ax.set_xticklabels(tokens, rotation=45, ha="right", fontsize=9)
ax.set_yticklabels(tokens, fontsize=9)
 
plt.colorbar(im, ax=ax, label="attention weight")
ax.set_title(
    "BERT attention heatmap (averaged across all 12 layers × 12 heads)\n"
    "row = from token,  column = to token"
)
 
# red band highlights the 'it' row so it's easy to spot
ax.axhline(it_idx - 0.5, color="red", linewidth=1.5, linestyle="--")
ax.axhline(it_idx + 0.5, color="red", linewidth=1.5, linestyle="--")
 
plt.tight_layout()
plt.savefig("ch8_attention.png", dpi=150)
plt.show()