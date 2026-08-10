import tiktoken
from transformers import AutoTokenizer


paragraph = "I am learning machine learning from forward-pass, I am an AI engineer. Machine learning models learn from data by adjusting internal parameters called weights. During training, the model makes predictions, compares them to the correct answers, and uses the difference called loss to nudge the weights in the right direction. This process repeats thousands of times until the loss is small enough"

print(f"Paragraph: len: {len(paragraph)} characters, {len(paragraph.split())} words, {len(paragraph.split('.'))} sentences")

enc_gpt4o = tiktoken.encoding_for_model("gpt-4o")
gpt4o_tokens = enc_gpt4o.encode(paragraph)
print(f"GPT-4o: {len(gpt4o_tokens)} tokens, {gpt4o_tokens}")
print(f" first 8 decoded: {[enc_gpt4o.decode([t]) for t in gpt4o_tokens[:8]]}")


bert_tok = AutoTokenizer.from_pretrained("bert-base-uncased")
bert_tokens = bert_tok.tokenize(paragraph)
print(f"BERT: {len(bert_tokens)} tokens, {bert_tokens}")
print(f"  first 8: {bert_tokens[:8]}")

gpt2_tok = AutoTokenizer.from_pretrained("gpt2")
gpt2_tokens = gpt2_tok.tokenize(paragraph)
print(f"GPT-2: {len(gpt2_tokens)} tokens, {gpt2_tokens}")
print(f"  first 8: {gpt2_tokens[:8]}") 

price_per_1k_input = 0.005

print(f"Price per 1k input tokens: ${price_per_1k_input:.3f}") 
print(f"\n--- token counts and costs for 1 paragraph ---")
print(f"GPT-4o: {len(gpt4o_tokens)} tokens, cost: ${len(gpt4o_tokens)/1000*price_per_1k_input:.5f}")
print(f"BERT: {len(bert_tokens)} tokens, cost: ${len(bert_tokens)/1000*price_per_1k_input:.5f}")
print(f"GPT-2: {len(gpt2_tokens)} tokens, cost: ${len(gpt2_tokens)/1000*price_per_1k_input:.5f}")   

print(f"\nSame text. Different tokenizer = different token count = different API cost.")
print(f"If you send this paragraph 1,000 times a day:")
print(f"  GPT-4o : ${len(gpt4o_tokens) * price_per_1k_input / 1000 * 1000:.2f}/day")
print(f"  (multiply by output tokens too for a real cost estimate)")