# pip install onnx onnxruntime
import glob, json, os
import numpy as np, torch, torch.nn as nn
import onnxruntime as ort
FEATURES = 140

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "onnx")
os.makedirs(OUT, exist_ok=True)

class Net(nn.Module):
    def __init__(self, n_classes, feat=FEATURES, hid=128):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(feat * 2, hid), nn.ReLU(), nn.Dropout(0.2))
        self.gru = nn.GRU(hid, hid, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hid * 4, n_classes))
    def forward(self, x):
        d = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], dim=1)
        o, _ = self.gru(self.inp(torch.cat([x, d], dim=-1)))
        return self.head(torch.cat([o.mean(1), o.max(1)[0]], dim=-1))

for path in sorted(glob.glob(os.path.join(HERE, "weights", "campas_landmark*.pt"))):
    ck = torch.load(path, map_location="cpu")
    labels, frames = ck["labels"], ck["frames"]
    m = Net(len(labels)); m.load_state_dict(ck["state"]); m.eval()
    name = os.path.splitext(os.path.basename(path))[0]
    onnx_path = os.path.join(OUT, name + ".onnx")
    torch.onnx.export(m, torch.randn(1, frames, FEATURES), onnx_path,
                      input_names=["x"], output_names=["logits"],
                      dynamic_axes={"x": {0: "batch"}}, opset_version=17)
    json.dump({"labels": labels, "frames": frames}, open(os.path.join(OUT, name + ".json"), "w"))
    x = np.random.randn(2, frames, FEATURES).astype(np.float32)
    a = m(torch.from_numpy(x)).detach().numpy()
    b = ort.InferenceSession(onnx_path).run(None, {"x": x})[0]
    print(name, "max difference:", float(np.abs(a - b).max()))