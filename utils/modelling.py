import torch

class Normalizer(torch.nn.Module):
    """
    Normalizes the input tensor to the range [0, 1]
    """
    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        pixels = pixels.float()
        pixels /= 255.0
        return pixels


def count_parameters(model):
    """
    Count the number of parameters in a model
    Parameters
    ----------
    model : torch.nn.Module
        PyTorch model
    
    Returns
    -------
    int
        Number of parameters in the model
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def open_zarr_path(zarr_path: str) -> torch.Tensor:
    return torch.tensor(np.array(zarr.open(zarr_path)))