from typing import Optional
import os
import pathlib
import hydra
import copy
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
import dill
import torch
import threading


class BaseWorkspace:
    include_keys = tuple()
    exclude_keys = tuple()

    def __init__(self, cfg: OmegaConf, output_dir: Optional[str]=None):
        self.cfg = cfg
        self._output_dir = output_dir
        self._saving_thread = None

    @property
    def output_dir(self):
        output_dir = self._output_dir
        if output_dir is None:
            output_dir = HydraConfig.get().runtime.output_dir
        return output_dir
    
    def run(self):
        """
        Create any resource shouldn't be serialized as local variables
        """
        pass

    def save_checkpoint(self, path=None, tag='latest', 
            exclude_keys=None,
            include_keys=None,
            use_thread=True):
        if path is None:
            path = pathlib.Path(self.output_dir).joinpath('checkpoints', f'{tag}.ckpt')
        else:
            path = pathlib.Path(path)
        if exclude_keys is None:
            exclude_keys = tuple(self.exclude_keys)
        if include_keys is None:
            include_keys = tuple(self.include_keys) + ('_output_dir',)

        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'cfg': self.cfg,
            'state_dicts': dict(),
            'pickles': dict()
        } 

        for key, value in self.__dict__.items():
            if hasattr(value, 'state_dict') and hasattr(value, 'load_state_dict'):
                # modules, optimizers and samplers etc
                if key not in exclude_keys:
                    if use_thread:
                        payload['state_dicts'][key] = _copy_to_cpu(value.state_dict())
                    else:
                        payload['state_dicts'][key] = value.state_dict()
            elif key in include_keys:
                payload['pickles'][key] = dill.dumps(value)

        def _write_checkpoint(target_path, data):
            with target_path.open('wb') as f:
                torch.save(data, f, pickle_module=dill)

        if use_thread:
            self.wait_for_saving_thread()
            self._saving_thread = threading.Thread(
                target=_write_checkpoint, args=(path, payload))
            self._saving_thread.start()
        else:
            _write_checkpoint(path, payload)
        return str(path.absolute())

    def wait_for_saving_thread(self):
        if self._saving_thread is not None:
            self._saving_thread.join()
            self._saving_thread = None
    
    def get_checkpoint_path(self, tag='latest'):
        return pathlib.Path(self.output_dir).joinpath('checkpoints', f'{tag}.ckpt')

    def load_payload(self, payload, exclude_keys=None, include_keys=None, **kwargs):
        if exclude_keys is None:
            exclude_keys = tuple()
        if include_keys is None:
            # Never silently overwrite _output_dir with a stale path from an old checkpoint.
            include_keys = tuple(k for k in payload['pickles'].keys() if k != '_output_dir')

        for key, value in payload['state_dicts'].items():
            if key not in exclude_keys:
                target = self.__dict__.get(key, None)
                if target is not None and hasattr(target, 'load_state_dict'):
                    if isinstance(target, torch.nn.Module):
                        target.load_state_dict(value, **kwargs)
                    else:
                        target.load_state_dict(value)
        for key in include_keys:
            if key in payload['pickles']:
                if key == '_output_dir' and self._output_dir is not None:
                    continue
                self.__dict__[key] = dill.loads(payload['pickles'][key])
    
    def load_checkpoint(self, path=None, tag='latest',
            exclude_keys=None, 
            include_keys=None, 
            map_location='cpu',
            weights_only=False,
            **kwargs):
        if path is None:
            path = self.get_checkpoint_path(tag=tag)
        else:
            path = pathlib.Path(path)
        with path.open('rb') as f:
            payload = torch.load(f, pickle_module=dill, map_location=map_location, weights_only=weights_only)
        self.load_payload(payload, 
            exclude_keys=exclude_keys, 
            include_keys=include_keys,
            **kwargs)
        return payload
    
    @classmethod
    def create_from_checkpoint(cls, path, 
            exclude_keys=None, 
            include_keys=None,
            map_location='cpu',
            weights_only=False,
            **kwargs):
        with open(path, 'rb') as f:
            payload = torch.load(f, pickle_module=dill, map_location=map_location, weights_only=weights_only)
        instance = cls(payload['cfg'])
        instance.load_payload(
            payload=payload, 
            exclude_keys=exclude_keys,
            include_keys=include_keys,
            **kwargs)
        return instance

    def save_snapshot(self, tag='latest'):
        """
        Quick loading and saving for reserach, saves full state of the workspace.

        However, loading a snapshot assumes the code stays exactly the same.
        Use save_checkpoint for long-term storage.
        """
        # Join and clear any background checkpoint thread before pickling self
        # (a threading.Thread holds an unpicklable _thread.lock).
        self.wait_for_saving_thread()
        path = pathlib.Path(self.output_dir).joinpath('snapshots', f'{tag}.pkl')
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('wb') as f:
            torch.save(self, f, pickle_module=dill)
        return str(path.absolute())
    
    @classmethod
    def create_from_snapshot(cls, path):
        with open(path, 'rb') as f:
            return torch.load(f, pickle_module=dill, map_location='cpu', weights_only=False)


def _copy_to_cpu(x):
    if isinstance(x, torch.Tensor):
        return x.detach().to('cpu')
    elif isinstance(x, dict):
        result = dict()
        for k, v in x.items():
            result[k] = _copy_to_cpu(v)
        return result
    elif isinstance(x, list):
        return [_copy_to_cpu(k) for k in x]
    else:
        return copy.deepcopy(x)
