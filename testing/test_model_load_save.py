import argparse
from collections import OrderedDict
import json
import os
import sys
import unittest

from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from safetensors.torch import load_file

from toolkit.config_modules import ModelConfig
from toolkit.paths import KEYMAPS_ROOT
from toolkit.saving import get_ldm_state_dict_from_diffusers
from toolkit.stable_diffusion_model import StableDiffusion

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
device = torch.device('cpu')
dtype = torch.float32


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        'file_1',
        nargs='+',
        type=str,
        help='Path an LDM model',
    )
    parser.add_argument(
        '--is_xl',
        action='store_true',
        help='Is the model an XL model',
    )
    parser.add_argument(
        '--is_v2',
        action='store_true',
        help='Is the model a v2 model',
    )

    args = parser.parse_args()

    print("Loading model")
    state_dict_file_1 = load_file(args.file_1[0])
    state_dict_1_keys = list(state_dict_file_1.keys())

    print("Loading model into diffusers format")
    model_config = ModelConfig(
        name_or_path=args.file_1[0],
        is_xl=args.is_xl,
    )
    sd = StableDiffusion(
        model_config=model_config,
        device=device,
    )
    sd.load_model()

    print("Converting model back to LDM")
    version_string = '1'
    if args.is_v2:
        version_string = '2'
    if args.is_xl:
        version_string = 'sdxl'
    state_dict_file_2 = get_ldm_state_dict_from_diffusers(
        sd.state_dict(),
        version_string,
        device='cpu',
        dtype=dtype,
    )

    state_dict_2_keys = list(state_dict_file_2.keys())
    keys_not_in_state_dict_2 = [key for key in state_dict_1_keys if key not in state_dict_2_keys]
    keys_not_in_state_dict_1 = [key for key in state_dict_2_keys if key not in state_dict_1_keys]
    keys_in_both = [key for key in state_dict_1_keys if key in state_dict_2_keys]

    keys_not_in_state_dict_2.sort()
    keys_not_in_state_dict_1.sort()
    keys_in_both.sort()

    if len(keys_not_in_state_dict_2) == 0 and len(keys_not_in_state_dict_1) == 0:
        print("All keys match!")
        print("Checking values...")
        mismatch_keys = []
        loss = torch.nn.MSELoss()
        tolerance = 1e-6
        for key in tqdm(keys_in_both):
            if loss(state_dict_file_1[key], state_dict_file_2[key]) > tolerance:
                print(f"Values for key {key} don't match!")
                print(f"Loss: {loss(state_dict_file_1[key], state_dict_file_2[key])}")
                mismatch_keys.append(key)

        if len(mismatch_keys) == 0:
            print("All values match!")
        else:
            print("Some valued font match!")
            print(mismatch_keys)
            mismatched_path = os.path.join(project_root, 'config', 'mismatch.json')
            with open(mismatched_path, 'w', encoding='utf-8') as f:
                f.write(json.dumps(mismatch_keys, indent=4))
            sys.exit(0)
    else:
        print("Keys don't match!, generating info...")

    json_data = json.dumps(
        {
            "both": keys_in_both,
            "not_in_state_dict_2": keys_not_in_state_dict_2,
            "not_in_state_dict_1": keys_not_in_state_dict_1,
        },
        indent=4,
    )

    remaining_diffusers_values = OrderedDict()
    for key in keys_not_in_state_dict_1:
        remaining_diffusers_values[key] = state_dict_file_2[key]

    remaining_ldm_values = OrderedDict()
    for key in keys_not_in_state_dict_2:
        remaining_ldm_values[key] = state_dict_file_1[key]

    json_save_path = os.path.join(project_root, 'config', 'keys.json')
    state_dict_1_filename = os.path.basename(args.file_1[0])
    with open(os.path.join(project_root, 'config', f'{state_dict_1_filename}.json'), 'w', encoding='utf-8') as f:
        f.write(json.dumps(state_dict_1_keys, indent=4))

    with open(os.path.join(project_root, 'config', f'{state_dict_1_filename}_loop.json'), 'w', encoding='utf-8') as f:
        f.write(json.dumps(state_dict_2_keys, indent=4))

    with open(json_save_path, 'w', encoding='utf-8') as f:
        f.write(json_data)


class ModelLoadSaveKeymapSmokeTest(unittest.TestCase):
    def test_sdxl_keymap_exists_and_model_config_initializes(self):
        self.assertTrue(os.path.isdir(KEYMAPS_ROOT))
        self.assertTrue(os.path.isfile(os.path.join(KEYMAPS_ROOT, 'stable_diffusion_sdxl.json')))
        cfg = ModelConfig(name_or_path='dummy.safetensors', is_xl=True)
        self.assertTrue(cfg.is_xl)


if __name__ == '__main__':
    main()
