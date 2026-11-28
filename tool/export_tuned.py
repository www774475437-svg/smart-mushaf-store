"""ONNX (int8) of the tuned model, checked against PyTorch with the phone's engine."""
import sys
import numpy as np, torch
sys.path.insert(0, 'm/code')
from quran_asr import features, model as model_mod, text, config as config_mod
import export as ex

ck = torch.load('tuned.pt', map_location='cpu', weights_only=False)
m = model_mod.build(config_mod._wrap(ck['model_config']), len(text.VOCAB))
m.load_state_dict(ck['model'])
model_mod.use_plain_attention(m).eval()
import copy
ex.export_onnx(copy.deepcopy(m), 'model.onnx')
ex.quantize('model.onnx', 'model.int8.onnx')
text.write_tokens('tokens.txt')
import librosa
w = librosa.load('t.mp3', sr=16000)[0].astype(np.float32)[: 20 * 16000]
f = features.fbank(torch.from_numpy(w))
with torch.no_grad():
    lp, ln = m(f[None], torch.tensor([f.shape[0]]))
a = text.decode(model_mod.greedy_decode(lp, ln)[0])
b = ex.sherpa_text(ex.sherpa_recognizer('model.int8.onnx', 'tokens.txt'), w)
print('pytorch:', a)
print('phone  :', b)
assert text.edit_distance(a, b) <= max(3, len(a) // 10), 'the export does not hear what PyTorch hears'
