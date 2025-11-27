import os
from typing import Union, List
import torch
from PIL import Image
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from model import build_model
from vocab import Vocabulary
import re
import torch.nn.functional as F
from torchvision.transforms import InterpolationMode

BICUBIC = InterpolationMode.BICUBIC


def _transform(n_px):
    return Compose([
        Resize(n_px, interpolation=BICUBIC),
        CenterCrop(n_px),
        ToTensor(),
    ])


def load(device: Union[str, torch.device] = "cuda" if torch.cuda.is_available() else "cpu"):
    model = build_model().to(device)
    return model, _transform(model.visual.input_resolution)




# 全局vocab变量
_vocab = None


def get_vocab():
    """获取或初始化词汇表"""
    global _vocab
    if _vocab is None:
        _vocab = Vocabulary()
        _vocab = _vocab.load_vocab("mnist_vocab.pkl")
    return _vocab


def tokenize(text: Union[str, List[str]], context_length: int = 7, truncate: bool = True) -> torch.LongTensor:
    vocab = get_vocab()

    sot_token = vocab.encode(["<SOS>"])
    eot_token = vocab.encode(["<EOS>"])

    tokens = sot_token + vocab.encode(text.split(" ")) + eot_token

    result = torch.zeros(context_length, dtype=torch.long)

    if len(tokens) > context_length:
        if truncate:
            tokens = tokens[:context_length]
            tokens[-1] = eot_token[0]
        else:
            raise RuntimeError(f"Input {text} is too long for context length {context_length}")

    result[:len(tokens)] = torch.tensor(tokens, dtype=torch.long)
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
            print("未指定图像转换，使用默认转换")
            image = ToTensor()(image)
        return image, text



def create_dataloader(image_paths, tokens, transform, batch_size=32, shuffle=True):
    dataset = CustomDataset(image_paths, tokens, transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=2)
    return dataloader


pattern = re.compile(r'training_[0-9]+_([0-9]).jpg')


def create_train_dataloader(data_dir="./mnist_jpg", batch_size=32):
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"数据目录不存在: {data_dir}")

    image_paths = os.listdir(data_dir)
    image_paths_clean = []
    tokens = []

    for image_path in image_paths:
        result = pattern.match(image_path)
        if result:
            image_paths_clean.append(image_path)
            tokens.append(f"this is {result.group(1)}")
    # print(image_paths_clean,tokens)
    if not image_paths_clean:
        raise ValueError(f"在目录 {data_dir} 中没有找到匹配的图像文件")

    _, transform = load()
    full_image_paths = [os.path.join(data_dir, image_path) for image_path in image_paths_clean]
    dataloader = create_dataloader(full_image_paths, tokens, transform, batch_size=batch_size)
    return dataloader


def calculate_clip_loss(image_features, text_features, critrion, f):

    logits = (image_features @ text_features.T)

    batch_size = image_features.shape[0]
    labels = torch.arange(batch_size, device=image_features.device)
    f.write(f"labels {labels.shape}\n{labels}\n")
    f.write(f"logits {logits.shape}\n{logits}\n")
    loss_i = critrion(logits, labels)
    loss_t = critrion(logits.T, labels)
    # print(f"image_features:{image_features.shape}, text_features:{text_features.shape}")
    # print(f"logits:{logits}")
    # print(f"loss_i{loss_i.item():.4f}, loss_t{loss_t.item():.4f}")
    return (loss_i + loss_t) / 2


def train_model(num_epochs=10, learning_rate=1e-4, save_dir="./"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    model, _ = load(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    critiron = torch.nn.CrossEntropyLoss()

    dataloader = create_train_dataloader()


    os.makedirs(save_dir, exist_ok=True)


    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}")
        total_loss = 0.0
        f = open(f"./epoch/{epoch}_log.txt", "w")
        for images, texts in tqdm(dataloader, desc="Training", leave=False):
            images = images.to(device)
            texts = texts.to(device)
            f.write(f"images {images.shape}\n{images}\n")
            f.write(f"texts {texts.shape}\n{texts}\n")
            optimizer.zero_grad()

            image_features, text_features= model(images, texts)
            f.write(f"image_features {image_features.shape}\n{image_features}\n")
            f.write(f"text_features {text_features.shape}\n{text_features}\n")
            loss = calculate_clip_loss(image_features, text_features,critiron,f)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            # exit(0)
        avg_loss = total_loss / len(dataloader)
        print(f"Average Loss: {avg_loss:.4f}")
        f.close()

    # 保存最终模型
    final_model_path = os.path.join(save_dir, "clip_mnist.pth")
    torch.save(model.state_dict(), final_model_path)
    print(f"最终模型已保存到: {final_model_path}")

    return model


def test_model(image_path, model_path="clip_mnist.pth"):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"测试图像不存在: {image_path}")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, transform = load(device)


    model.load_state_dict(torch.load(model_path, map_location=device))

    model.eval()


    img = Image.open(image_path)
    img = transform(img).unsqueeze(0).to(device)

    texts = torch.stack([tokenize(f"this is {num}") for num in range(10)], dim=0).to(device)

    with torch.no_grad():
        image_features, text_features=  model(img,texts)

        logits = (image_features @ text_features.T) / 0.7
        prediction = logits.argmax(dim=-1).item()
        probabilities = torch.softmax(logits, dim=-1)

        print(f"预测结果为: {prediction}")
        print("各类别概率:")
        for i, prob in enumerate(probabilities.squeeze()):
            print(f"  数字 {i}: {prob.item():.4f}")

    return prediction