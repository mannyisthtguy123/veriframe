"""Download official ComfyUI Qwen Image Edit components. No rendering or dependency changes."""
import json
import shutil
import struct
import subprocess
from pathlib import Path

root=Path('/workspace/veriframe_data/ComfyUI')
if not (root/'main.py').is_file():
    raise SystemExit('Expected ComfyUI installation missing: '+str(root))
models=root/'models'
models.mkdir(exist_ok=True)
items=[
 ('diffusion_models','qwen_image_edit_2509_fp8_e4m3fn.safetensors',
  'https://huggingface.co/Comfy-Org/Qwen-Image-Edit_ComfyUI/resolve/main/split_files/diffusion_models/qwen_image_edit_2509_fp8_e4m3fn.safetensors'),
 ('text_encoders','qwen_2.5_vl_7b_fp8_scaled.safetensors',
  'https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors'),
 ('vae','qwen_image_vae.safetensors',
  'https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors'),
]

def validate(path):
    with path.open('rb') as f:
        prefix=f.read(8)
        if len(prefix)!=8: raise ValueError('Missing safetensors header: '+str(path))
        length=struct.unpack('<Q',prefix)[0]
        if not 2<=length<=100_000_000: raise ValueError('Invalid safetensors header: '+str(path))
        header=json.loads(f.read(length))
    tensors=[v for k,v in header.items() if k!='__metadata__']
    if not tensors: raise ValueError('No tensors in '+str(path))
    end=max(v['data_offsets'][1] for v in tensors)
    if path.stat().st_size!=8+length+end:
        raise ValueError('Incomplete safetensors file: '+str(path))

if shutil.which('curl') is None: raise SystemExit('curl is required')
missing=[(folder,name,url) for folder,name,url in items if not (models/folder/name).exists()]
if missing and shutil.disk_usage(models).free<32_000_000_000:
    raise SystemExit('Need 32 GB free for this conservative download preflight. No files deleted.')
for folder,name,url in items:
    destination=models/folder/name
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        validate(destination)
        print('Already present and structurally valid:',name,flush=True)
        continue
    partial=destination.with_suffix(destination.suffix+'.part')
    print('Downloading:',name,flush=True)
    subprocess.run(['curl','--fail','--location','--retry','5','--connect-timeout','30',
                    '--continue-at','-','--output',str(partial),url],check=True)
    validate(partial)
    partial.replace(destination)
    print('Installed:',destination,flush=True)
print('DOWNLOADS COMPLETE. No models loaded, no ComfyUI processes restarted, no generation started.',flush=True)
