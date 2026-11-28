"""Turns a NeMo FastConformer (.nemo) into an ONNX file sherpa-onnx can run (CTC branch only)."""
import glob, sys
import onnx, torch
import nemo.collections.asr as nemo_asr
from onnxruntime.quantization import QuantType, quantize_dynamic

path = glob.glob(sys.argv[1] + '/**/*.nemo', recursive=True)[0]
print('model file', path)
m = nemo_asr.models.ASRModel.restore_from(path, map_location='cpu')
m.eval()
print(type(m).__name__)
hybrid = hasattr(m, 'ctc_decoder')
vocab = list(m.ctc_decoder.vocabulary) if hybrid else list(m.decoder.vocabulary)
with open('tokens.txt', 'w', encoding='utf-8') as f:
    for i, s in enumerate(vocab):
        f.write(f'{s} {i}\n')
    f.write(f'<blk> {len(vocab)}\n')
print('tokens', len(vocab) + 1, vocab[:40])
if hybrid:
    m.set_export_config({'decoder_type': 'ctc'})
with torch.no_grad():
    m.export('model.onnx')
norm = m.cfg.preprocessor.normalize
meta = {
    'vocab_size': len(vocab) + 1,
    'normalize_type': '' if norm == 'NA' else norm,
    'subsampling_factor': 8,
    'model_type': 'EncDecHybridRNNTCTCBPEModel' if hybrid else 'EncDecCTCModelBPE',
    'version': '1',
    'model_author': 'NeMo',
    'url': 'https://huggingface.co/' + sys.argv[2],
    'comment': 'Only the CTC branch is exported',
}
print(meta, 'mel bins', m.cfg.preprocessor.features)
mo = onnx.load('model.onnx')
while len(mo.metadata_props):
    mo.metadata_props.pop()
for k, v in meta.items():
    p = mo.metadata_props.add()
    p.key, p.value = k, str(v)
onnx.save(mo, 'model.onnx')
quantize_dynamic(model_input='model.onnx', model_output='model.int8.onnx', weight_type=QuantType.QUInt8, op_types_to_quantize=['MatMul'])
