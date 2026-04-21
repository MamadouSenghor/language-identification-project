import random


def make_short_text(text, max_words=5):
    words = str(text).split()
    return " ".join(words[:max_words])


def delete_random_character(word):
    if len(word) <= 3:
        return word
    i = random.randint(0, len(word) - 1)
    return word[:i] + word[i+1:]


def add_noise(text, noise_prob=0.3):
    words = str(text).split()
    noisy_words = []

    for word in words:
        if len(word) > 3 and random.random() < noise_prob:
            word = delete_random_character(word)
        noisy_words.append(word)

    return " ".join(noisy_words)


def make_short_and_noisy(text, max_words=5, noise_prob=0.3):
    short_text = make_short_text(text, max_words=max_words)
    return add_noise(short_text, noise_prob=noise_prob)