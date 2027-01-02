"""Optional, explicitly selected CUDA extension for RegenieTensor."""
from importlib import import_module
import torch


def load(backend,device):
    if backend not in ('auto','torch','native'):
        raise ValueError("backend must be auto, torch or native")
    if backend=='torch':
        return None
    if torch.device(device).type!='cuda' or not torch.cuda.is_available():
        if backend=='native':
            raise RuntimeError("The native backend requires a CUDA device")
        return None
    try:
        mod=import_module('_regenie_cuda')
        if not all(hasattr(mod,fn) for fn in ('firth_batch','spa_batch')):
            raise RuntimeError('Upgrade regenie-tensor-cuda to 0.6.0 or select --backend torch.')
        return mod
    except ModuleNotFoundError as exc:
        if exc.name=='_regenie_cuda' and backend=='auto':
            return None
        raise RuntimeError('Install the native wheel or build with bash bin/build-native.sh') from exc
    except (ImportError,OSError) as exc:
        raise RuntimeError('CUDA extension failed to load. Rebuild it for this PyTorch installation or select --backend torch.') from exc
