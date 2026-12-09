import torch

from voice_tts.model import MicroTTS


def _model(vocab_size: int = 30) -> MicroTTS:
    return MicroTTS(vocab_size=vocab_size, d_model=32, n_mels=40, mel_layers=2)


def test_forward_shapes():
    torch.manual_seed(0)
    model = _model()
    ids = torch.randint(2, 30, (2, 12))
    mask = torch.ones(2, 12, dtype=torch.bool)
    mel, log_dur = model(ids, mask, fps=100.0)
    assert mel.dim() == 3 and mel.shape[0] == 2 and mel.shape[1] == 40
    assert mel.shape[2] > 0
    assert log_dur.shape == (2, 12)


def test_teacher_forced_matches_decoder():
    torch.manual_seed(0)
    model = _model()
    ids = torch.randint(2, 30, (1, 8))
    mask = torch.ones(1, 8, dtype=torch.bool)
    durs = torch.full((1, 8), 0.05)
    mel, _log_dur = model.forward_teacher_forced(ids, mask, durs, fps=100.0)
    assert mel.shape[2] == 40  # 8 chars * 0.05s * 100fps = 40 frames


def test_backward_runs():
    torch.manual_seed(0)
    model = _model()
    ids = torch.randint(2, 30, (1, 6))
    mask = torch.ones(1, 6, dtype=torch.bool)
    durs = torch.full((1, 6), 0.05)
    mel, _log_dur = model.forward_teacher_forced(ids, mask, durs, fps=100.0)
    loss = mel.mean() + _log_dur.mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
