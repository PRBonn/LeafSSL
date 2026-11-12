

from fnmatch import fnmatch
from os import makedirs
import os

from os.path import join, dirname, abspath
import yaml

import torch

# from LeafSSL.models.bioclip import BioClipModel
from LeafSSL.models.sigregmodel import SigREGModel
# from LeafSSL.models.supervised_vit_model import SupervisedViT

def override_config(cfg, override_list):
    """
    Override config values from command line.
    Supports dotted notation for nested keys (e.g., 'train.lr=0.001')
    and various value types (int, float, bool, string).
    """
    if not override_list:
        return cfg
    
    for override in override_list:
        if '=' not in override:
            raise ValueError(f"Override must be in format 'key=value', got '{override}'")
        
        key_path, value_str = override.split('=', 1)
        keys = key_path.split('.')
        
        # Parse value to appropriate type
        try:
            # Try parsing as int
            if value_str.isdigit() or (value_str.startswith('-') and value_str[1:].isdigit()):
                value = int(value_str)
            # Try parsing as float
            elif '.' in value_str:
                try:
                    value = float(value_str)
                except ValueError:
                    value = value_str
            # Try parsing as boolean
            elif value_str.lower() in ('true', 'false'):
                value = value_str.lower() == 'true'
            else:
                value = value_str
        except Exception:
            value = value_str
        
        # Navigate to the nested dict and set the value
        current = cfg
        for key in keys[:-1]:
            if key not in current:
                current[key] = {}
            current = current[key]
        
        current[keys[-1]] = value
        print(f"Override: {key_path} = {value} ({type(value).__name__})")
    
    return cfg

def get_model_from_config(exp):
    if "checkpoint_path" in exp:
        model = SigREGModel.load_from_checkpoint(exp["checkpoint_path"], strict=False)
        print(f"Loaded model from {exp['checkpoint_path']}")
    else:
        # In order to not expose the licensed dinov3 weights, we need to load pretrained lora finetuned weights from two different checkpoints specified in the config
        model = SigREGModel(exp)
        print("Load model from config")
    return model
