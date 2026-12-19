# D1 source ensembles

| Files | Use |
|---|---|
| `source_seed42.pt` through `source_seed51.pt` | Seed-specific D1 ensembles used for S0 and fine-tuning |
| `source_fixed.pt` | Fixed ensemble for the ROI analyses. Its patient folds define the D1 training subsets for P0. |

Each checkpoint contains a five-member MGCN ensemble. Its top-level fields are documented below.

| Field | Contents |
|---|---|
| `seed` | Source-training seed |
| `feature_names` | Ordered channel-feature names |
| `members` | Five member dictionaries |

| Member field | Contents |
|---|---|
| `state` | MGCN state dictionary |
| `mean` | Training-channel feature means |
| `std` | Training-channel feature standard deviations plus 1e-10 |
| `h` | ROI prototypes |
| `af` | Normalized FC template |
| `asc` | Normalized SC template |
| `rois` | Ordered ROI identifiers |
| `train_patients` | Source-training patient identifiers |
| `val_patients` | Source-validation patient identifiers |

### Parameter names

| Checkpoint prefix | Manuscript module |
|---|---|
| `W1` | W1 |
| `W2` | W2 |
| `proj` | P |
| `classifier.0` | C1 |
| `classifier.3` | C2 |

Each member uses its own training patients to estimate the feature scaler and ROI prototypes. The same patients provide its functional connectivity template. All members share the structural connectivity template.

### Load a checkpoint

Use the package reader to restore the first ensemble member.

```python
from soz_transfer.io import load_source
from soz_transfer.models import MGCN

source = load_source("checkpoints/source_seed42.pt")
member = source["members"][0]
model = MGCN(dropout=0)
model.load_state_dict(member["state"])
model.eval()
```

To inspect the saved fields directly, load the checkpoint with PyTorch.

```python
import torch

source = torch.load(
    "checkpoints/source_fixed.pt", map_location="cpu", weights_only=True
)
```

Script 03 trains the ten seed-specific ensembles. The ROI analyses use the separate fixed ensemble in `source_fixed.pt`.
