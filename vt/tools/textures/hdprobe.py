"""Can this Python build the HD textures? Used by the recompile builder to pick or prepare one.

  python hdprobe.py      -> HDPROBE|<device>|<missing>: the device torch would use (cuda / xpu / cpu, or none
                            without a working torch + torchvision) and the pip packages still missing

AMD GPUs show up as 'cuda' with the ROCm builds of torch. Every package is really imported: one that is
installed but broken (a torchvision built for another torch, for example) counts as missing.
"""
import importlib

# import name -> pip requirement, at the versions the packs were checked with (same pins as build_game)
NEED = {
    'torch': 'torch', 'torchvision': 'torchvision',
    'spandrel': 'spandrel==0.4.1', 'spandrel_extra_arches': 'spandrel_extra_arches==0.2.0',
    'safetensors': 'safetensors==0.8.0', 'einops': 'einops==0.8.2', 'typing_extensions': 'typing_extensions',
    'numpy': 'numpy==2.5.4', 'PIL': 'pillow==13.0.0', 'scipy': 'scipy==1.18.1', 'xxhash': 'xxhash==4.1.0',
    'cv2': 'opencv-python-headless==5.1.0.95',
}

missing = []
for mod, req in NEED.items():
    try:
        importlib.import_module(mod)
    except Exception:
        missing.append(req)
device = 'none'
if 'torch' not in missing and 'torchvision' not in missing:
    import torch
    try:
        device = ('cuda' if torch.cuda.is_available()
                  else 'xpu' if hasattr(torch, 'xpu') and torch.xpu.is_available() else 'cpu')
    except Exception:
        pass
# one marked line: anything a package prints on import cannot be mistaken for the answer
print('HDPROBE|%s|%s' % (device, ' '.join(missing)))
