from transformers import AutoModel, AutoTokenizer
import torch
import torch.nn.functional as F


def mean_pooling(model_output, attention_mask):
    # Three dimensions [sentence_number, token_max_number, vector_length(feature_representation)]
    token_embeddings = model_output[0]
    # Two dimensions [sentence_number, token_max_number] matrix of 0 and 1 for each sentence
    mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * mask_expanded, 1) / torch.clamp(mask_expanded.sum(1), min=1e-9)


def herbert_model(data):
    tokenizer = AutoTokenizer.from_pretrained("allegro/herbert-klej-cased-tokenizer-v1")
    model = AutoModel.from_pretrained("allegro/herbert-klej-cased-v1")
    encoded_input = tokenizer(data, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        output = model(**encoded_input)

    embeddings = mean_pooling(output, encoded_input["attention_mask"])
    return F.normalize(embeddings, p=2, dim=1)
