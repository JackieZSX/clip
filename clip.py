import hashlib
import os
import urllib
import warnings


from packaging import version
from typing import Union, List

import torch
from PIL import Image
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
from tqdm import tqdm
from torch.utils.data import Dataset,DataLoader
from model import build_model
from vocab import Vocabulary
import re

from torchvision.transforms import InterpolationMode
BICUBIC = InterpolationMode.BICUBIC



def _convert_image_to_rgb(image):
    return image.convert("RGB")


def _transform(n_px):
    return Compose([
        Resize(n_px, interpolation=BICUBIC),
        CenterCrop(n_px),
        _convert_image_to_rgb,
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])


def load(device: Union[str, torch.device] = "cuda" if torch.cuda.is_available() else "cpu"):

    model = build_model().to(device)

    return model, _transform(model.visual.input_resolution)

import torch.nn.functional as F




vocab = Vocabulary()
vocab = vocab.load_vocab("mnist_vocab.pkl")

def tokenize(text: Union[str, List[str]], context_length: int = 7, truncate: bool = True) -> Union[torch.IntTensor, torch.LongTensor]:


    sot_token = vocab.encode(["<SOS>"])
    eot_token = vocab.encode(["<EOS>"])
    # [SOT this is a text EOT]
    # [        ....          ]
    tokens = sot_token + vocab.encode(text.split(" ")) + eot_token

    result = torch.zeros(context_length, dtype=torch.int)
    # [ 0    0   0  0  0    0    0     0       0        0  ]
    # [ SOT this is a long EOT   0     0       0        0  ]

    if len(tokens) > context_length:
        if truncate:
            tokens = tokens[:context_length]
            tokens[-1] = eot_token
        else:
            raise RuntimeError(f"Input {text} is too long for context length {context_length}")
        # print(f"for循环里的tokens{tokens}")
    # print(tokens)
    # print(f"result before assignment{result[:len(tokens)]}")
    result[:len(tokens)] = torch.tensor(tokens)

    return result

class CustomDataset(Dataset):
    def __init__(self, image_paths, tokens, transform):
        self.image_paths = image_paths
        self.tokens = tokens
        self.transform = transform


    def __len__(self):
        assert len(self.image_paths) == len(self.tokens), "图像与文本个数不一致"
        return len(self.image_paths)

    def __getitem__(self, idx):
        text = tokenize(self.tokens[idx])
        image = Image.open(self.image_paths[idx])
        if self.transform:
            image = self.transform(image)
        else:
            image =  ToTensor()(image),
        return image, text.squeeze(0)



def create_dataloader(image_paths, tokens, transform, batch_size=32):
    dataset = CustomDataset(image_paths, tokens, transform)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return dataloader


pattern = re.compile(r'training_[0-9+]_([0-9]).jpg')


def create_train_dataloader():
    image_paths = os.listdir("./mnist_jpg")
    image_paths_clean = []
    tokens = []
    for image_path in image_paths:
        result = pattern.match(image_path)
        if result:
            image_paths_clean.append(image_path)
            tokens.append(f"this is {result.group(1)}")
    _, transform = load()
    image_paths = [os.path.join("./mnist_jpg",image_path) for image_path in image_paths_clean]
    dataloader = create_dataloader(image_paths, tokens, transform, batch_size=32)
    return dataloader

def calculate_clip_loss(image_features, text_features):

    image_features = F.normalize(image_features, dim=-1)
    text_features = F.normalize(text_features, dim=-1)


    logits = (image_features @ text_features.T)

    # 创建标签（假设图像和文本是按顺序对应的）
    batch_size = image_features.shape[0]
    labels = torch.arange(batch_size, device=image_features.device)

    # 计算图像到文本和文本到图像的损失
    loss_i = F.cross_entropy(logits, labels)
    loss_t = F.cross_entropy(logits.T, labels)

    return (loss_i + loss_t) / 2

def train_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load()

    model.train()
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    dataloader =  create_train_dataloader()


    for epoch in range(10):
        print(f"Epoch {epoch+1}/10")
        total_loss = 0.0
        for images, texts in tqdm(dataloader, desc="Training", leave=False):
            images = images.to(device)
            texts = texts.to(device)

            optimizer.zero_grad()

            image_features = model.encode_image(images)

            text_features = model.encode_text(texts)
            # print("展示下image_features")
            # print(image_features)
            # print("展示下text_features")
            # print(text_features)
            loss = calculate_clip_loss(image_features, text_features)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"Average Loss: {avg_loss:.4f}")
        torch.save(model.state_dict(), "clip_mnist.pth")
    return


def test_model(image_path):
    model, _ = load()
    model.load_state_dict(torch.load("clip_mnist.pth"))
    img = Image.open(image_path)
    img = _transform(model.visual.input_resolution)(img).unsqueeze(0)
    texts = torch.stack([tokenize(f"this is {num}") for num in range(10)], dim=0)
    with torch.no_grad():
        image_features = model.encode_image(img)
        text_features = model.encode_text(texts)
        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)

        # 计算相似度矩阵
        logits = (image_features @ text_features.T) / 0.7
        print(f"预测结果为：{logits.argmax(dim=-1).item()}")
    return logits.argmax(dim=-1).item()