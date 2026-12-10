import argparse
import os
import sys
import tempfile
import time
import unittest

import cv2
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import CLIPImageProcessor

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from toolkit.image_utils import save_tensors, show_tensors
from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO
from toolkit.data_loader import get_dataloader_from_datasets, trigger_dataloader_setup_epoch
from toolkit.config_modules import DatasetConfig


class FakeAdapter:
    def __init__(self, clip_processor=None):
        self.clip_image_processor = clip_processor


class FakeSD:
    def __init__(self, clip_processor=None):
        self.adapter = FakeAdapter(clip_processor=clip_processor)
        self.use_raw_control_images = False
        self.vae = None
        self.unet = None
        self.te_padding_side = 'right'
        self.sample_rate = 48000

    def encode_control_in_text_embeddings(self, *args, **kwargs):
        return None

    def get_bucket_divisibility(self):
        return 32

    def get_latent_space_version(self):
        return 'sd1'

    def get_text_embedding_space_version(self):
        return 'sd1'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset_folder', type=str, default='input')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--num_frames', type=int, default=1)
    parser.add_argument('--output_path', type=str, default=None)

    args = parser.parse_args()

    if args.output_path is not None:
        args.output_path = os.path.abspath(args.output_path)
        os.makedirs(args.output_path, exist_ok=True)

    dataset_folder = args.dataset_folder
    resolution = 512
    bucket_tolerance = 64
    batch_size = 1

    clip_processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch16")

    dataset_config = DatasetConfig(
        dataset_path=dataset_folder,
        resolution=resolution,
        default_caption='default',
        buckets=True,
        bucket_tolerance=bucket_tolerance,
        shrink_video_to_frames=True,
        num_frames=args.num_frames,
    )

    dataloader: DataLoader = get_dataloader_from_datasets(
        [dataset_config],
        batch_size=batch_size,
        sd=FakeSD(clip_processor=clip_processor),
    )

    idx = 0
    for epoch in range(args.epochs):
        for batch in tqdm(dataloader):
            batch: 'DataLoaderBatchDTO'
            img_batch = batch.tensor
            big_img = img_batch
            if args.output_path is not None:
                if len(img_batch.shape) == 5:
                    save_tensors(big_img, os.path.join(args.output_path, f'{idx}.webp'), fps=16)
                else:
                    save_tensors(big_img, os.path.join(args.output_path, f'{idx}.png'))
            else:
                show_tensors(big_img)
                time.sleep(0.2)
            idx += 1
        if epoch < args.epochs - 1:
            trigger_dataloader_setup_epoch(dataloader)

    cv2.destroyAllWindows()
    print('done')


class BucketDataloaderSmokeTest(unittest.TestCase):
    def test_bucket_dataloader_loads_temp_images_offline(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            Image.new('RGB', (96, 64), (120, 40, 20)).save(os.path.join(tmpdir, 'wide.png'))
            Image.new('RGB', (64, 96), (20, 80, 140)).save(os.path.join(tmpdir, 'tall.png'))
            cfg = DatasetConfig(
                dataset_path=tmpdir,
                resolution=64,
                default_caption='test caption',
                buckets=True,
                bucket_tolerance=32,
            )
            dataloader = get_dataloader_from_datasets([cfg], batch_size=1, sd=FakeSD())
            batches = list(dataloader)
            self.assertEqual(len(batches), 2)
            for batch in batches:
                self.assertEqual(batch.tensor.shape[0], 1)
                self.assertEqual(batch.tensor.shape[1], 3)


if __name__ == '__main__':
    main()
