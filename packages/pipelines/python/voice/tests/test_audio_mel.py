import numpy as np
import torch

from voice_tts.audio import decode_wav, resample, save_wav, stats
from voice_tts.mel import griffin_lim, log_mel, mel_filterbank, pad_mels

SR = 16000


def test_mel_filterbank_shape_and_nonneg():
    fb = mel_filterbank(SR, 1024, 80)
    assert fb.shape == (80, 513)
    assert (fb >= 0).all()
    assert fb.sum(dim=1).gt(0).all()


def test_log_mel_shape():
    wav = torch.randn(SR)  # 1 s
    mel = log_mel(wav, SR, n_fft=1024, hop_length=256, n_mels=80)
    assert mel.shape[0] == 80
    assert mel.shape[1] > 50


def test_griffin_lim_returns_waveform():
    wav = torch.randn(SR // 2)
    mel = log_mel(wav, SR, n_fft=512, hop_length=160, n_mels=40)
    out = griffin_lim(mel, SR, n_fft=512, hop_length=160, n_mels=40, n_iter=8)
    assert out.shape[0] > 1000
    assert out.abs().max() <= 1.0


def test_pad_mels():
    a = torch.zeros(80, 10)
    b = torch.zeros(80, 20)
    out, mask = pad_mels([a, b])
    assert out.shape == (2, 80, 20)
    assert mask[0].sum() == 10 and mask[1].sum() == 20


def test_decode_resample_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    audio = (0.1 * rng.standard_normal(SR)).astype(np.float32)
    p = tmp_path / "a.wav"
    save_wav(str(p), audio, SR)
    data = p.read_bytes()
    dec, sr = decode_wav(data)
    assert sr == SR
    assert dec.shape == audio.shape
    assert np.allclose(dec, audio, atol=1e-3)


def test_resample_halves_length():
    audio = np.ones(SR, dtype=np.float32)
    out = resample(audio, SR, SR // 2)
    assert abs(len(out) - SR // 2) <= 2


def test_stats_silence():
    st = stats(np.zeros(100, dtype=np.float32), SR)
    assert st.silent and st.rms == 0.0
