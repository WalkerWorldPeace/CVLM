import torch
import random
import torch.nn.functional as F
import torch.nn as nn

def select_random_samples(batch_size, optimizable_vector, cls_num):
    indices = torch.randint(0, optimizable_vector.size(0), (batch_size,))
    style_vectors = optimizable_vector[indices]
    ids = indices % cls_num  # Assuming class IDs can be derived like this for simplicity
    return ids, style_vectors

def shuffle_text(text):
    words = text.split()
    shuffled_words = []
    for word in words:
        if len(word) > 1:
            word_list = list(word)
            middle_part = word_list[1:-1]
            random.shuffle(middle_part)
            shuffled_word = word_list[0] + ''.join(middle_part) + word_list[-1]
        else:
            shuffled_word = word
        shuffled_words.append(shuffled_word)
    return ' '.join(shuffled_words)

def contrastive_loss(positive_pair, negative_pairs, tau=0.2):
    positive_sim = F.cosine_similarity(positive_pair[0], positive_pair[1], dim=1)
    positive_sim_scaled = torch.exp(positive_sim / tau)
    negative_sims = torch.stack([F.cosine_similarity(positive_pair[0], neg, dim=1) for neg in negative_pairs])
    negative_sims_scaled = torch.exp(negative_sims / tau).sum()
    loss = - torch.log(positive_sim_scaled / (positive_sim_scaled + negative_sims_scaled))
    return loss

class Classifier(nn.Module):
    def __init__(self, num_classes, input_dim=512):
        super(Classifier, self).__init__()
        self.fc = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.fc(x)