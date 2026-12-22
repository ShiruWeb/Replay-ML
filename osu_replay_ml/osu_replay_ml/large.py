"""Large recurrent note predictor with the existing pace and spinner decoders."""
from torch import nn
from .pace import PaceGRU

KIND = 'note_large_v1'


class LargeGRU(PaceGRU):
    def __init__(self):
        super().__init__()
        # Keep dropout out of the fused cuDNN RNN on Windows.
        self.gru = nn.GRU(9, 384, num_layers=3, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 192),
                                  nn.Sequential(nn.SiLU(), nn.Dropout(.12)), nn.Linear(192, 5))

    def predict(self, x):
        return self.head(self.gru(x)[0])

    def forward(self, chart):
        return self.predict(self.features(chart))
