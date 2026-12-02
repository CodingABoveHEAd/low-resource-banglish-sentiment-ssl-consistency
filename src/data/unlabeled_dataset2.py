from torch.utils.data import Dataset
import pandas as pd

class UnlabeledDataset(Dataset):
    def __init__(self, file):
        self.df = pd.read_csv(file)
        self.texts = self.df["sentence"].tolist()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx]  