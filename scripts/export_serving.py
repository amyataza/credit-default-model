"""Export what the API needs, so serving needs neither the raw data nor PyTorch.   python scripts/export_serving.py

- models/mlp.onnx: the validation-selected PyTorch seed, exported to ONNX (inputs: int64 category codes, float32 numbers).
- models/typical.json: the training-set typical value of each input, used for reason codes.
"""
import json

import numpy as np
import torch

from creditrisk import models as M
from creditrisk.data import ROOT
from creditrisk.explain import typical_row
from creditrisk.features import FeatureBuilder
from creditrisk.split import get_split

res = json.loads((ROOT / "results" / "validation.json").read_text())
seed = res["families"]["mlp"]["served_seed"]
ck = torch.load(ROOT / "models" / f"mlp_seed{seed}.pt")
net = M.Net(ck["cards"], ck["n_num"], ck["params"])
net.load_state_dict(ck["state"])
net.eval()
codes, nums = torch.zeros(2, len(ck["cards"]), dtype=torch.int64), torch.zeros(2, ck["n_num"])


class Wrapped(torch.nn.Module):  # sigmoid inside, so ONNX returns a probability like predict_net does
    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, c, x):
        return torch.sigmoid(self.n(c, x))


torch.onnx.export(Wrapped(net), (codes, nums), str(ROOT / "models" / "mlp.onnx"), input_names=["codes", "nums"], output_names=["p"],
                  dynamic_axes={"codes": {0: "b"}, "nums": {0: "b"}, "p": {0: "b"}}, opset_version=17, dynamo=False)
train = get_split()["train"]
(ROOT / "models" / "typical.json").write_text(json.dumps({k: float(v) for k, v in typical_row(train).items()}, indent=2))
print("exported seed", seed)
