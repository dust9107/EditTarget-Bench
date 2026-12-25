# Data card

**Open42** is a small, labeled research set for checking transfer across scene types. All 42 examples come from the training portion of the author's earlier study. The 58 evaluation labels from the earlier task are excluded. Open42 has fresh IDs and independently shuffled rows. No photo, prompt, mask, geographic coordinate or original sample ID is distributed.

## What a row means

A person selected a target category and specified a local change. The label records the **intended target**. Collateral changes elsewhere in the image do not change the label. Each pair has one label, and multiple instances can be affected. Edits use one main operation per category at two extents. Category recognition may therefore exploit edit artifacts. This is a feature-level classification study, not an evaluation of localization, instance segmentation or raw image generation.

| Field | Shape | Definition |
|---|---|---|
| `id` | N | Unique, opaque string for aligning predictions |
| `group` | N | Held-out scene type for Open42, city for the local City100 study |
| `target` | N | One of 10 intended object categories |
| `global` | N × 768 | Unit-normalized full-image feature difference |
| `multi` | N × 768 | Unit-normalized average of the three view differences |
| `semantic` | N × 195 | Square root of the normalized 3 × 65 summary, flattened |

The three feature matrices use float32 storage. Load with `numpy.load(path, allow_pickle=False)`. The archive SHA-256 is `2ae4b2b73434ab42399c7a81cd423f68f19d48e5f78d5823d124dd25d6a5f2ba`.

## Feature preparation

1. Downsample both images to 256 × 192, subtract the per-channel median from the RGB difference, and average absolute residuals across channels. Use the peak of the smoothed map to center two aligned square crops at 35% and 65% of the shorter side.
2. Encode the full frame and both crops with frozen [CLIP ViT-L/14 at 336 px](https://github.com/openai/CLIP). Normalize each embedding and subtract the original from the edited view.
3. Use [Mask2Former Swin-L on Mapillary Vistas](https://huggingface.co/facebook/mask2former-swin-large-mapillary-vistas-semantic) to obtain 65 pixel-level probabilities. Summarize the original probabilities, edited probabilities and absolute per-pixel differences with weights proportional to squared positive change above the median.
4. The public [descriptor builder](../edittarget/protocol.py) converts these paired tensors to the three feature matrices. The benchmark starts from cached descriptors. Re-encoding pixels requires source access and is outside this release.

## Custom data

Supply an NPZ following the table above. Every label must occur in training for each held-out group. Use one record per independent source and keep related versions in the same group. To construct a file from paired tensors:

```python
import numpy as np
from edittarget.protocol import descriptors

# Inputs you supply: aligned CLIP [N,3,2,768] and semantic [N,3,65] arrays.
blocks = descriptors(embedding, semantic)
np.savez_compressed("local/custom.npz", id=np.asarray(ids, dtype=str),
                    group=np.asarray(groups, dtype=str),
                    target=np.asarray(labels, dtype=str), **blocks)
```

Never give a predictor the held-out `target`, or fit a transform on the combined training and evaluation sets. Each test fold may contain fewer than ten categories.

## Sources and reuse

The author created the edits, task labels and derived descriptors. The source photographs were linked using the [SPECS metadata](https://huggingface.co/datasets/matiasqr/specs) from [Quintana et al.](https://doi.org/10.1038/s44284-025-00330-x). The underlying collection is [Global Streetscapes](https://ual.sg/project/global-streetscapes/#licence), [Hou et al., 2024](https://doi.org/10.1016/j.isprsjprs.2024.06.023), Urban Analytics Lab, National University of Singapore. Credit also goes to Mapillary, KartaView and their contributors.

Open42 contains transformed features of original and locally edited imagery and task annotations. The data are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Retain attribution, indicate changes, and share adaptations on the same terms. The archive does not include model weights or original imagery.
