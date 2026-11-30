"""CPU regression checks using synthetic images; no training data required."""

import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from data.style_dataset import (
    ContrastiveStyleDataset,
    DINODataset,
    StyleImageDataset,
    build_writer_index,
)


class StyleDatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for writer in ("style1", "style2"):
            folder = self.root / writer
            folder.mkdir()
            for name, width in (("formula_a.png", 160), ("formula_b.png", 224)):
                image = Image.new("RGB", (width, 64), "white")
                ImageDraw.Draw(image).line((10, 20, width - 10, 40), fill="black", width=3)
                image.save(folder / name)

    def test_sample_storage_and_public_item(self):
        dataset = StyleImageDataset(str(self.root))
        self.assertEqual(len(dataset.samples[0]), 2)
        tensor, writer_id, name = dataset[0]
        self.assertEqual(tensor.shape[:2], (3, 64))
        self.assertEqual(writer_id, 0)
        self.assertEqual(name, "formula_a.png")

    def test_writer_and_content_indices(self):
        dataset, writers, contents = build_writer_index(str(self.root))
        self.assertEqual(len(dataset), 4)
        self.assertEqual({k: len(v) for k, v in writers.items()}, {0: 2, 1: 2})
        self.assertEqual({k: len(v) for k, v in contents.items()}, {"formula_a": 2, "formula_b": 2})

    def test_contrastive_items_and_collation(self):
        dataset = ContrastiveStyleDataset(str(self.root))
        for i in range(len(dataset)):
            item = dataset[i]
            self.assertEqual(item["anchor_writer_id"], item["positive_writer_id"])
            self.assertNotEqual(item["anchor_writer_id"], item["hard_writer_id"])
        batch = next(iter(DataLoader(dataset, batch_size=2, collate_fn=dataset.collate_fn)))
        for key in ("anchor", "positive", "negative_hard"):
            images, masks = batch[key]
            self.assertEqual(images.shape[:3], (2, 3, 64))
            self.assertEqual(tuple(masks.shape), (2, images.shape[-1]))

    def test_dino_loader_with_and_without_worker(self):
        dataset = DINODataset(str(self.root))
        for workers in (0, 1):
            with self.subTest(num_workers=workers):
                loader = DataLoader(dataset, batch_size=2, num_workers=workers,
                                    collate_fn=dataset.collate_fn)
                batches = list(loader)
                self.assertEqual(len(batches), 2)
                for crops in batches:
                    self.assertEqual(len(crops), 5)
                    for images, masks in crops:
                        self.assertEqual(images.shape[:3], (2, 3, 64))
                        self.assertEqual(tuple(masks.shape), (2, images.shape[-1]))


if __name__ == "__main__":
    unittest.main()
