def test_import():
    import tftrl  # noqa


def test_cuda():
    import torch
    assert torch.cuda.is_available()
