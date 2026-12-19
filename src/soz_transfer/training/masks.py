from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize

from ..io import read_config

MODULES = {'W1': 'W1', 'W2': 'W2', 'P': 'proj', 'C1': 'classifier.0', 'C2': 'classifier.3'}


@dataclass(frozen=True)
class MaskSpec:
    id: str
    family: str
    modules: tuple[str, ...]
    rule: str
    trainable_parameters: int
    k: int = 0
    mask_seed: int = 0
    columns: tuple[int, ...] = ()
    full: bool = False


def enumerate_masks():
    specs = [MaskSpec(**dict(row, modules=tuple(row['modules'])))
             for row in read_config('update_masks.yaml')['design_rows']]
    for module, label, width, end in (('P', 'P', 32, 255), ('W1', 'FC', 64, 256)):
        for bits in range(1, end):
            cols = tuple(j for j in range(8) if bits & (1 << j))
            specs.append(MaskSpec(f'X_{label}_raw_{bits:03d}',
                                  'projection_features' if module == 'P' else 'input_features',
                                  (module,), 'feature_subset', len(cols) * width, columns=cols))
    for feature in range(8):
        specs.append(MaskSpec(f'X_FC_P_raw_single_{feature}', 'matched_features', ('W1', 'P'),
                              'feature_subset', 96, columns=(feature,)))
    return specs


def build_mask(spec, model, member_index):
    masks = {name: torch.zeros_like(p, dtype=torch.bool) for name, p in model.named_parameters()}
    for block in spec.modules:
        name = MODULES[block]
        w, b = masks[name + '.weight'], masks[name + '.bias']
        rng = np.random.default_rng(np.random.SeedSequence([spec.mask_seed, list(MODULES).index(block), member_index]))
        if spec.rule == 'all':
            w[:] = True
            b[:] = True
        elif spec.rule == 'rows':
            index = rng.permutation(len(b))[:spec.k]
            w[index] = True
            b[index] = True
        elif spec.rule in ('graph_columns', 'columns'):
            index = rng.permutation(32)[:spec.k]
            w[:, index + (8 if block == 'P' else 0)] = True
        elif spec.rule == 'feature_block':
            w[:, :8] = True
        elif spec.rule == 'graph_block':
            w[:, 8:] = True
        elif spec.rule == 'feature_subset':
            w[:, list(spec.columns)] = True
    return masks


class Delta(nn.Module):
    def __init__(self, indices):
        super().__init__()
        self.register_buffer('indices', indices.clone().long())
        self.delta = nn.Parameter(torch.zeros(len(indices)))

    def forward(self, base):
        return base.flatten().scatter_add(0, self.indices, self.delta).reshape(base.shape)


def apply_mask(model, masks):
    model.requires_grad_(False)
    model.eval()
    for name, mask in masks.items():
        indices = torch.nonzero(mask.flatten(), as_tuple=True)[0]
        if len(indices):
            module_name, field = name.rsplit('.', 1)
            parametrize.register_parametrization(model.get_submodule(module_name), field, Delta(indices))


def effective_state(model):
    return {name + '.' + field: getattr(model.get_submodule(name), field).detach().clone()
            for name in MODULES.values() for field in ('weight', 'bias')}
