from __future__ import annotations

import random
from pathlib import Path
from typing import Callable, Optional, Tuple

from datasets import load_dataset
from PIL import Image
from torch.utils.data import Dataset


class Graph200KTripletDataset(Dataset):
    """Graph200K → TripletCLIP adaptor.

    It follows the tuple order expected by `TripletCLIP/src/openclip/data.py`::
        image (anchor / positive),
        neg_image,
        caption_ids,
        negative_caption_ids

    Arguments
    ---------
    split: str
        One of the canonical *datasets* splits (``"train"``, ``"test"`` …).
    data_dir: Optional[os.PathLike]
        Where the HF *arrow* files / cache live (or will be downloaded).
    tokenizer: Callable[[str], list[int]] | ``None``
        If provided, it **must** behave like the CLIP tokenizer shipped with ``open_clip``
        (i.e. it returns a list/array of token‑ids).  If ``None`` the raw string is
        returned (useful for debugging).
    transforms: Callable[[PIL.Image.Image], torch.Tensor] | ``None``
        Standard vision transforms to apply to **both** positive and negative images.

    Notes
    -----
    • Priority logic mirrors the requirements shared by the user:
      1. When *FillEdit* annotations exist → sample both positive & negative
         from ``FillEdit_image_*`` / ``FillEdit_meta``.
      2. Otherwise fall back to the (target, ref) pair.
    • If ``description_valid`` is *False* we prepend the coarse *item* category
      (this often restores missing noun anchors in the synthetic captions).
    """

    _FILL_EDIT_IMAGES = [f"FillEdit_image_{i}" for i in range(5)]  # keep 0‑4 only

    def __init__(
        self,
        *,
        split: Optional[str | list[str]] = ["train", "test"],
        data_dir: Optional[Path | str] = None,
        tokenizer: Optional[Callable[[str], list[int]]] = None,
        transform: Optional[Callable[[Image.Image], "torch.Tensor"]] = None,
        max_trials: int = 10,
    ) -> None:
        super().__init__()
        self.split = split
        kwargs = {"split": split} if isinstance(split, str) else {}
        self.ds = load_dataset("VisualCloze/Graph200K", cache_dir=data_dir, **kwargs)
        self.tokenizer = tokenizer or (lambda x: x)  # identity fallback
        self.transforms = transform
        self.max_trials = max_trials

    def __len__(self) -> int:
        return len(self.ds) if isinstance(self.split, str) else sum(len(self.ds[s]) for s in self.split)

    def __getitem__(self, idx: int):
        if isinstance(self.split, str):
            ds = self.ds
        else:
            # Hack to oversample 'test' split commentted out to avoid nan loss
            # ghost daunting me, sampling false negatives/positives
            # if random.random() > 0.9:
            #     split = random.choice(self.split)
            # else:
            split = self.split[0] if idx < len(self.ds[self.split[0]]) else self.split[1]
            ds = self.ds[split]
            idx = idx % len(ds)
        sample = ds[idx]

        for _ in range(self.max_trials):
            try:
                pos_img, neg_img, pos_cap, neg_cap = self._select_pair(sample)

                if self.transforms is not None:
                    pos_img = self.transforms(pos_img)
                    neg_img = self.transforms(neg_img)

                pos_ids = self.tokenizer(pos_cap)[0] if callable(self.tokenizer) else pos_cap
                neg_ids = self.tokenizer(neg_cap)[0] if callable(self.tokenizer) else neg_cap
                return pos_img, neg_img, pos_ids, neg_ids
            except (KeyError, FileNotFoundError, OSError):
                # fall back to a different random sample on IO/format issues
                sample = ds[random.randint(0, len(ds) - 1)]

        raise RuntimeError("Unable to load a valid Graph200K sample after multiple trials.")

    @staticmethod
    def _maybe_fix_caption(caption: str, *, item: str, valid: bool) -> str:
        """If *description_valid* is *False*, prepend the *item* token."""
        return caption if valid else f"{item} {caption}"

    def _select_pair(
        self, sample: dict
    ) -> Tuple[Image.Image, Image.Image, str, str]:  # (pos_img, neg_img, pos_cap, neg_cap)
        desc = sample.get("description", {})
        item_name = desc.get("item", "")
        valid_flag = desc.get("description_valid", True)

        # 1) Preferred path – use FillEdit
        has_fill = sample.get("FillEdit_image_0") is not None and len(sample.get("FillEdit_meta", {}).get("description", [])) > 0
        if has_fill:
            meta = sample["FillEdit_meta"]
            desc_list = meta["description"]
            idx_pool = list(range(min(5, len(desc_list))))
            pos_idx = random.choice(idx_pool)
            neg_idx_choices = [i for i in idx_pool if i != pos_idx]
            neg_idx = random.choice(neg_idx_choices) if neg_idx_choices else pos_idx

            pos_img = sample[self._FILL_EDIT_IMAGES[pos_idx]]
            neg_img = sample[self._FILL_EDIT_IMAGES[neg_idx]]

            # pos_caption = self._maybe_fix_caption(desc_list[pos_idx], item=item_name, valid=valid_flag)
            # neg_caption = self._maybe_fix_caption(desc_list[neg_idx], item=item_name, valid=valid_flag)
            pos_caption = desc_list[pos_idx]
            neg_caption = desc_list[neg_idx]
            return pos_img, neg_img, pos_caption, neg_caption

        # 2) Fallback – target vs. ref
        pos_img = sample["target"]
        neg_img = sample["ref"]
        pos_caption = self._maybe_fix_caption(desc.get("description_0", ""), item=item_name, valid=valid_flag)
        neg_caption = self._maybe_fix_caption(desc.get("description_1", ""), item=item_name, valid=valid_flag)
        return pos_img, neg_img, pos_caption, neg_caption
