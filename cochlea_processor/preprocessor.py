import torch
import torchaudio
import numpy as np
from brian2 import *
from brian2hears import *
import torch.nn.functional as F


def compute_cochlea(audio_file_path,):
    waveform, sr = torchaudio.load(audio_file_path,channels_first=False)

    if sr != 16000:
        resampler = torchaudio.transforms.Resample(sr, 16000, dtype=waveform.dtype)
        waveform = resampler(waveform)
    
    sound = waveform
    sound = sound.numpy()
    sound = Sound(sound, samplerate=16000*Hz)
    cf = erbspace(20*Hz, 20*kHz, 80)
    cochlea = Gammatone(sound, cf)
    ihc = FunctionFilterbank(cochlea, lambda x: 3*clip(x, 0, Inf)**(1.0/3.0))
    ihc_output =  ihc.process()
    ihc_output = torch.from_numpy(ihc_output)
    ihc = ihc_output

    ihc_time, ihc_dim = ihc.shape
    ihc = ihc.transpose(0, 1)
    ihc_time = int(ihc_time // (16000 / 400))
    ihc = F.adaptive_avg_pool1d(ihc, ihc_time)
    ihc = ihc.transpose(0, 1)
    ihc = ihc.to(waveform.dtype)

    return ihc


