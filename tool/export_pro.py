"""ONNX (int8) of «الفوري برو», checked against PyTorch with the phone's engine."""
import copy, os, sys
import librosa, numpy as np, torch
sys.path.insert(0, 'm/code')
from quran_asr import features, model as model_mod, text, config as config_mod
import export as ex
ck = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
m = model_mod.build(config_mod._wrap(ck['model_config']), len(ck['tokens']))
m.load_state_dict(ck['model'])
model_mod.use_plain_attention(m).eval()
ex.export_onnx(copy.deepcopy(m), 'model.onnx')
ex.quantize('model.onnx', 'model.int8.onnx')
with open('tokens.txt', 'w', encoding='utf-8', newline='\n') as f:
    f.writelines(f'{t} {i}\n' for i, t in enumerate(ck['tokens']))
w = librosa.load('t.mp3', sr=16000)[0].astype(np.float32)[: 20 * 16000]
f = features.fbank(torch.from_numpy(w))
with torch.no_grad():
    lp, ln = m(f[None], torch.tensor([f.shape[0]]))
a = ''.join(ck['tokens'][i] for i in model_mod.greedy_decode(lp, ln)[0]).replace(text.WORD, ' ').strip()
b = ex.sherpa_text(ex.sherpa_recognizer('model.int8.onnx', 'tokens.txt'), w)
print('pytorch:', a); print('phone  :', b)
print('size', os.path.getsize('model.int8.onnx'))
a, b = text.normalize(a), text.normalize(b)  # an unfinished lesson leaves vowels in doubt: only the letters must agree
assert text.edit_distance(a, b) <= max(4, len(a) // 8), 'the export does not hear what PyTorch hears'
