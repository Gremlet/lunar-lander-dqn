from torch import nn


class QNetwork(nn.Sequential):
    """One unrestricted Q-value per discrete engine command."""

    def __init__(self):
        super().__init__(
            nn.Linear(8, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 4),
        )
