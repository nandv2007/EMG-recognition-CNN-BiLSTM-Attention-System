import torch
import torch.nn as nn

class SilentVoiceCNN_LSTM(nn.Module):
    def __init__(self, num_classes):
        super(SilentVoiceCNN_LSTM, self).__init__()

        # CNN Block 1
        self.cnn1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # CNN Block 2
        self.cnn2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # CNN Block 3
        self.cnn3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )

        # Attention
        self.attention = nn.Linear(512, 1)

        # Output
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        # x shape: (batch, time, channels)
        x = x.unsqueeze(1)           # (batch, 1, time, channels)

        x = self.cnn1(x)             # CNN Block 1
        x = self.cnn2(x)             # CNN Block 2
        x = self.cnn3(x)             # CNN Block 3

        # Reshape for LSTM
        b, c, t, f = x.shape
        x = x.permute(0, 2, 1, 3)    # (batch, time, c, f)
        x = x.reshape(b, t, c * f)   # (batch, time, features)

        # LSTM
        x, _ = self.lstm(x)          # (batch, time, 512)

        # Attention
        attn = torch.softmax(self.attention(x), dim=1)
        x = (x * attn).sum(dim=1)    # (batch, 512)

        # Output
        x = self.dropout(x)
        x = self.fc(x)
        return x


if __name__ == "__main__":
    print("🔄 Testing CNN-LSTM model...")
    model = SilentVoiceCNN_LSTM(num_classes=50)

    # Test with dummy input
    dummy = torch.randn(4, 100, 8)   # batch=4, time=100, channels=8
    output = model(dummy)

    print(f" Input  shape : {dummy.shape}")
    print(f" Output shape : {output.shape}")
    print(f" Parameters   : {sum(p.numel() for p in model.parameters()):,}")
