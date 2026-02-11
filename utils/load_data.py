import numpy as np
from abc import ABC
import os
import pandas as pd
from scipy.io import wavfile

# API CONSTATNS
URO_RATE = 100e-3
data_pth = "#"


class Dataset(ABC):

    def __len__(self):
        raise NotImplementedError('Subclasses must implement this method')

    def __getitem__(self, index):
        raise NotImplementedError('Sublasses must implement this method')


class UroFlowDataset(Dataset):
    """
    Loads uroflowmetry parameters of given device

    Arguments:
            root: str, directory containing the files
            code: int, device whose data you intend to load
    """

    def __init__(self, root: str, code: int = 0):
        assert 0 <= code <= 2, f"{code} should lie between 0 and 2"
        self.code = code
        self.wav_dirs = []
        self.targets = []
        self.device_codes = {0: "um", 1: "oppo", 2: "phone"}

        for pth in os.listdir(root):
            pth = os.path.join(root, pth)
            temp = {}

            for sub_pth in os.listdir(pth):
                sub_pth = os.path.join(pth, sub_pth)

                if sub_pth.endswith(".csv"):
                    self.targets.append(sub_pth)

                else:
                    assert sub_pth.endswith(".wav"), f"Unsupported file type"

                    if "um" in sub_pth:
                        temp["um"] = sub_pth
                    elif "oppo" in sub_pth:
                        temp["oppo"] = sub_pth
                    elif "phone" in sub_pth:
                        temp["phone"] = sub_pth
                    else:
                        raise ValueError("Unsupported device type")
            self.wav_dirs.append(temp)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        smp_dir = self.wav_dirs[index][self.device_codes[self.code]]
        assert self.device_codes[self.code] in smp_dir, \
            f"{smp_dir} not a type of {self.device_codes[self.code]}"

        target = pd.read_csv(self.targets[index]).to_numpy()
        source_rate, smp_sound = wavfile.read(smp_dir)

        size = target.shape[0]
        rate = int(source_rate * URO_RATE)
        sampled = np.array([smp_sound[i*rate: (i+1)*rate]
                           for i in range(size)])

        return sampled, target


def test_uroflowDataset():
    dataset = UroFlowDataset(data_pth, 1)

    assert dataset.wav_dirs
    assert dataset.code == 1
    assert len(dataset) == len(os.listdir(data_pth))
    assert 'phone' in dataset.wav_dirs[0].keys()

    x, y = dataset[-47]
    print(x.shape, y.shape)
    print(len(dataset))


if __name__ == '__main__':
    test_uroflowDataset()
