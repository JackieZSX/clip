from collections import Counter

import pickle

class Vocabulary:
    def __init__(self, min_freq=2):
        self.min_freq = min_freq
        self.word2idx = {'<PAD>': 0, '<UNK>': 1, '<SOS>': 2, '<EOS>': 3}
        self.idx2word = {0: '<PAD>', 1: '<UNK>', 2: '<SOS>', 3: '<EOS>'}

    def build_vocab(self, token_lists):
        """从分词列表构建词汇表"""
        word_freq = Counter()
        for tokens in token_lists:
            word_freq.update(tokens)

        idx = len(self.word2idx)
        for word, freq in word_freq.items():
            if freq >= self.min_freq and word not in self.word2idx:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                idx += 1

        return self

    def save_vocab(self, filepath):
        """保存词汇表到文件"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'word2idx': self.word2idx,
                'idx2word': self.idx2word,
            }, f)

    def load_vocab(self, filepath):
        """从文件加载词汇表"""
        with open(filepath, 'rb') as f:
            vocab_data = pickle.load(f)
            self.word2idx = vocab_data['word2idx']
            self.idx2word = vocab_data['idx2word']
        return self

    def encode(self, text):
        """将分词列表转换为索引序列"""

        indices = [self.word2idx.get(word, self.word2idx['<UNK>']) for word in text]
        return indices

    def decode(self, indices):
        tokens = []
        for idx in indices:
            if idx == self.word2idx['<PAD>']:
                break
            elif idx == self.word2idx['<SOS>']:
                continue
            elif idx == self.word2idx['<EOS>']:
                break
            else:
                tokens.append(self.idx2word.get(idx, '<UNK>'))
        return tokens

    def __len__(self):
        return len(self.word2idx)

def load_vocab(src, tgt):
    # 加载词汇表
    src_vocab, tgt_vocab = None, None
    if isinstance(src, str):
        src_vocab = Vocabulary(min_freq=1).load_vocab(src)
    elif isinstance(src, list):
        src_vocab = Vocabulary(min_freq=1).build_vocab(src)
    else:
        print("类型错误！")

    if isinstance(tgt, str):
        tgt_vocab = Vocabulary(min_freq=1).load_vocab(tgt)
    elif isinstance(tgt, list):  # 修复：这里应该是tgt_vocab而不是src_vocab
        tgt_vocab = Vocabulary(min_freq=1).build_vocab(tgt)
    else:
        print("类型错误！")
    return src_vocab, tgt_vocab