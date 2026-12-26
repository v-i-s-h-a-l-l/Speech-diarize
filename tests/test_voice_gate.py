import numpy as np

import voice_gate


def test_speech_without_a_voice_is_cut_only_when_the_gate_is_on(monkeypatch):
    voice = np.zeros(700)
    voice[200:600] = 0.9                                    # RNNoise hears a voice here only
    monkeypatch.setattr(voice_gate, "voice_probs", lambda wav: voice)
    wav = np.zeros(700 * 160, np.float32)
    starts, ends = np.array([50]), np.array([650])          # one segment from the speech detector

    monkeypatch.delenv("VOICE_GATE", raising=False)
    assert voice_gate.keep_voiced(wav, starts, ends) == (starts, ends)

    monkeypatch.setenv("VOICE_GATE", "0.5")
    s, e = voice_gate.keep_voiced(wav, starts, ends)
    assert s.tolist() == [175] and e.tolist() == [625]      # 0.25 s is kept on each side of the voice
    assert len(voice_gate.keep_voiced(wav, starts[:0], ends[:0])[0]) == 0
