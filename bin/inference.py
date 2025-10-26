import torch
import yaml
from models.APGMOS import APGMOS
from cochlea_processor.preprocessor import compute_cochlea
import torchaudio
import warnings


def load_model(config_path, checkpoint_path):

    config = yaml.load(open(config_path, "r"), Loader=yaml.Loader)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print("device", device)

    model = APGMOS(**config)

    print("APG-MOS initialized")
    
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))

    model = model.eval().to(device)

    print("Checkpoint loaded")

    return model


def inference(audio_path, model):

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    waveform, sr = torchaudio.load(audio_path, channels_first=False)
    if sr != 16000:
        warnings.warn("sample rate is not 16000, resample to 16000")
        resampler = torchaudio.transforms.Resample(sr, 16000, dtype=waveform.dtype)
        waveform = resampler(waveform)

    waveform = waveform.squeeze(-1).unsqueeze(0)
    waveform_length = torch.tensor([waveform.shape[1]])

    cochlea = compute_cochlea(audio_path).unsqueeze(0)
    cochlea_length = torch.tensor([cochlea.shape[1]])

    cochlea = cochlea.to(device)
    waveform = waveform.to(device)
    
    cochlea_length = cochlea_length.to(device)
    waveform_length = waveform_length.to(device)

    inputs = {}
    inputs["cochlea"] = cochlea
    inputs["cochlea_lengths"] = cochlea_length
    inputs["waveform"] = waveform
    inputs["waveform_lengths"] = waveform_length

    outputs = model.mean_net_inference(inputs)

    return outputs['scores'].item()