# -*- coding: utf-8 -*-
"""No model training, no Test access: verify exact copied source and shift conventions."""
from pathlib import Path
import hashlib
import json
import numpy as np
from shift_ops import translate_reflect_2d, apply_shift_chw, make_conditions

ROOT=Path(__file__).resolve().parent
protocol=json.loads((ROOT/'audit_seed42'/'protocol.json').read_text(encoding='utf-8-sig'))
for name, expected in protocol['package_hashes'].items():
    src=ROOT/'locked_source'/name
    assert src.is_file(), src
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    assert digest==expected, f'original source mismatch: {name}'
print('[PASS] All seven locked paired-training source files exactly match the historical protocol SHA-256 hashes')

c=make_conditions((1,2,4))
assert len(c)==13 and len({(x['dy'],x['dx']) for x in c})==13
assert all(x['condition']=='original' if x['offset_px']==0 else x['condition'].startswith('shift_') for x in c)
image=np.arange(14*13*13,dtype=np.float32).reshape(14,13,13)
for cond in c:
    out=apply_shift_chw(image,(12,13),cond['dy'],cond['dx'])
    assert out.shape==image.shape
    assert np.array_equal(out[:12],image[:12])
    assert np.array_equal(out[12],translate_reflect_2d(image[12],cond['dy'],cond['dx']))
    assert np.array_equal(out[13],translate_reflect_2d(image[13],cond['dy'],cond['dx']))
impulse=np.zeros((9,9),dtype=np.float32);impulse[4,4]=1
for dy,dx,expected in [(-1,0,(3,4)),(1,0,(5,4)),(0,-1,(4,3)),(0,1,(4,5))]:
    shifted=translate_reflect_2d(impulse,dy,dx)
    assert np.unravel_index(shifted.argmax(),shifted.shape)==expected
print('[PASS] 12 prescribed shifts, reflect padding, direction conventions, and 12 unmodified optical channels')
config=json.loads((ROOT/'config.json').read_text(encoding='utf-8-sig'))
assert set(config['seeds_new'])=={43,44,45,46}
assert 42 not in config['seeds_new']
print('[PASS] New independent seeds 43-46; original seed42 is not retrained')
print('[INFO] This selftest does not access H5 files, original weights or Test predictions')
