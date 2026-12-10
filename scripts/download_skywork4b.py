"""Pin the official model revision before downloading."""
import json
import hashlib
import os
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

root = Path(__file__).resolve().parent
repo = 'Skywork/Skywork-Reward-V2-Qwen3-4B'
info = HfApi().model_info(repo, files_metadata=True)
revision = info.sha
(root / 'model_revision.json').write_text(json.dumps({'repo_id': repo, 'revision': revision,
    'download_endpoint': os.environ.get('HF_ENDPOINT','https://huggingface.co')}, indent=2))
snapshot_download(repo, revision=revision, local_dir=root/'model',
                  allow_patterns=['*.json', '*.safetensors', '*.jinja', '*.txt', 'README.md'], max_workers=4)
print('MODEL_DOWNLOAD_COMPLETE', revision, flush=True)
files = {}
for item in info.siblings:
    path = root/'model'/item.rfilename
    if path.is_file() and item.lfs:
        h = hashlib.sha256()
        with path.open('rb') as f:
            while block := f.read(8*1024*1024):
                h.update(block)
        assert h.hexdigest() == item.lfs.sha256, item.rfilename
        files[item.rfilename] = h.hexdigest()
(root/'model_verified_sha256.json').write_text(json.dumps(files,indent=2))
print('MODEL_CHECKSUMS_VERIFIED',flush=True)
