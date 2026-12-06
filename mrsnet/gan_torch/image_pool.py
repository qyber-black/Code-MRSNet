# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

import random

import torch


class ImagePool:
  """History buffer for generated samples used to train discriminators."""

  def __init__(self, pool_size: int):
    self.pool_size = max(0, int(pool_size))
    self.num_imgs = 0
    self.images: list[torch.Tensor] = []

  def query(self, images: torch.Tensor) -> torch.Tensor:
    if self.pool_size == 0:
      return images.detach()

    return_images = []
    for image in images:
      image = image.detach().unsqueeze(0)
      if self.num_imgs < self.pool_size:
        self.num_imgs += 1
        self.images.append(image)
        return_images.append(image)
        continue

      if random.random() > 0.5:
        random_id = random.randint(0, self.pool_size - 1)
        cached = self.images[random_id].clone()
        self.images[random_id] = image
        return_images.append(cached)
      else:
        return_images.append(image)

    return torch.cat(return_images, dim=0)
