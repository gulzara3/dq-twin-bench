#@title 4 · Models
# Three architectures with different inductive biases. None of them uses batch normalisation,
# so running the network in training mode at inference changes nothing except that dropout stays on
# (Monte Carlo dropout).
class LSTMReg(nn.Module):
    def __init__(self, n_ch, W, p=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_ch, 64, num_layers=2, batch_first=True, dropout=p)
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(64, 32), nn.ReLU(), nn.Dropout(p), nn.Linear(32, 1))
    def forward(self, x):
        return self.head(self.lstm(x)[0][:, -1]).squeeze(-1)

class CNNReg(nn.Module):
    def __init__(self, n_ch, W, p=0.2):
        super().__init__()
        def block(i, o, k):
            return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.GroupNorm(8, o), nn.ReLU(), nn.Dropout(p))
        self.conv = nn.Sequential(block(n_ch, 64, 5), block(64, 64, 5), block(64, 64, 3))
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(p), nn.Linear(32, 1))
    def forward(self, x):
        return self.head(self.conv(x.transpose(1, 2)).mean(-1)).squeeze(-1)

class TransformerReg(nn.Module):
    def __init__(self, n_ch, W, p=0.1):
        super().__init__()
        self.inp = nn.Linear(n_ch, 64)
        self.pos = nn.Parameter(torch.randn(1, W, 64) * 0.02)          # learned positional embedding
        layer = nn.TransformerEncoderLayer(64, 4, dim_feedforward=128, dropout=p, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))
    def forward(self, x):
        return self.head(self.enc(self.inp(x) + self.pos).mean(1)).squeeze(-1)

ARCH = {'LSTM': LSTMReg, 'CNN': CNNReg, 'Transformer': TransformerReg}

def make_model(arch, n_ch):
    m = ARCH[arch](n_ch, CFG['window'])
    assert not any(isinstance(x, nn.modules.batchnorm._BatchNorm) for x in m.modules())
    return m.to(DEVICE)

for a in CFG['models']:
    log(a, 'parameters:', sum(p.numel() for p in make_model(a, 14).parameters()))
