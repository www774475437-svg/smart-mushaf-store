"""Weights part-way between the model as it was and the tuned one: often keeps what the lesson
taught without losing what was known. Writes tuned.pt for export_tuned.py."""
import sys, torch
a = float(sys.argv[1])
base = torch.load('m/model.pt', map_location='cpu', weights_only=False)
tuned = torch.load('tuned0.pt', map_location='cpu', weights_only=False)
bs = base['model'] if 'model' in base else base['state_dict'] if 'state_dict' in base else base
ts = tuned['model']
out, moved = {}, 0
for k, v in ts.items():
    b = bs[k]
    if v.is_floating_point():
        out[k] = (1 - a) * b + a * v
        moved += int((b != v).any())
    else:
        out[k] = v
print(f'blend {a}: {moved} of {len(ts)} tensors differ')
tuned['model'] = out
torch.save(tuned, 'tuned.pt')
