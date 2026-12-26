# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

import unittest

import torch
from torch.nn import functional as F

from dinov2.models.vision_transformer import DinoVisionTransformer


class PositionalInterpolationTest(unittest.TestCase):
    def test_rectangular_patch_grid(self):
        for offset in (0.0, 0.1):
            with self.subTest(offset=offset):
                model = DinoVisionTransformer(
                    img_size=(16, 24),
                    patch_size=8,
                    embed_dim=12,
                    depth=1,
                    num_heads=3,
                    interpolate_offset=offset,
                )
                native = torch.zeros(1, 7, 12)
                self.assertIs(model.interpolate_pos_encoding(native, 16, 24), model.pos_embed)

                # The transposed grid has the same number of tokens but a different geometry.
                grid = model.pos_embed[:, 1:].reshape(1, 2, 3, 12).permute(0, 3, 1, 2)
                for rows, cols in ((3, 2), (4, 4)):
                    image = torch.zeros(1, 3, rows * 8, cols * 8)
                    tokens = model.prepare_tokens_with_masks(image)
                    args = (
                        {"scale_factor": ((rows + offset) / 2, (cols + offset) / 3)}
                        if offset
                        else {"size": (rows, cols)}
                    )
                    expected = F.interpolate(grid, mode="bicubic", **args).flatten(2).transpose(1, 2)
                    torch.testing.assert_close(tokens[:, 1:], model.patch_embed(image) + expected)
                    torch.testing.assert_close(tokens[:, :1], model.cls_token + model.pos_embed[:, :1])

    def test_square_target_with_same_token_count(self):
        model = DinoVisionTransformer(img_size=(8, 32), patch_size=8, embed_dim=12, depth=1, num_heads=3)
        image = torch.zeros(1, 3, 16, 16)
        tokens = model.prepare_tokens_with_masks(image)
        self.assertFalse(torch.equal(tokens[:, 1:], model.patch_embed(image) + model.pos_embed[:, 1:]))

    def test_square_and_rectangular_patches(self):
        for patch_size, target in ((8, (3, 2)), ((4, 8), (6, 2))):
            with self.subTest(patch_size=patch_size):
                model = DinoVisionTransformer(img_size=16, patch_size=patch_size, embed_dim=12, depth=1, num_heads=3)
                native = torch.zeros_like(model.pos_embed)
                self.assertIs(model.interpolate_pos_encoding(native, 16, 16), model.pos_embed)
                image = torch.zeros(1, 3, 24, 16)
                (features,) = model.get_intermediate_layers(image, reshape=True)
                self.assertEqual(features.shape, (1, 12, *target))
