import sys
from huggingface_hub import snapshot_download
from torch.hub import load_state_dict_from_url
w=sys.argv[1]
if w=='sd': print(snapshot_download('stabilityai/sd-turbo',allow_patterns=['*.json','*.txt','*.md','LICENSE*','text_encoder/model.fp16.safetensors','unet/*fp16.safetensors','vae/*fp16.safetensors']))
if w=='qwen': print(snapshot_download('mlx-community/Qwen3-8B-4bit'))
if w=='inc': load_state_dict_from_url('https://download.pytorch.org/models/inception_v3_google-0cc3c7bd.pth',progress=False); print('ok')
