"""Export ROI assignments and training settings for Tables I and II."""
import pandas as pd
import yaml
from style import ROOT, LOBE_LABELS, arguments


def roi_table(atlas):
    groups = []
    for key in ('Frontal', 'Ins/Cing', 'MTL', 'LatTemp', 'Par/Cen', 'Occ'):
        names = atlas.loc[atlas.lobe_group == key, 'name']
        left = [name[:-2] for name in names if name.endswith('_L')]
        left.sort(key=lambda name: name == 'Fusiform')
        if set(names) != {base + side for base in left for side in ('_L', '_R')}:
            raise ValueError(f'Unpaired ROI labels in {key}')
        groups.append(dict(lobe_group=LOBE_LABELS[key].replace(' / ', '/').capitalize(),
                           atlas_labels='; '.join(left), rois=len(names)))
    return pd.DataFrame(groups)


def mask_table(masks):
    random = masks.family == 'random_subsets'
    groups = [
        ('Whole modules', 'Any 1–4 of 5 modules', (masks.family == 'module_combinations') & ~masks.full),
        ('Random rows', 'W1, W2, P, C1', random & masks.id.str.contains('_rows_')),
        ('Random columns', 'P_graph, C2', random & masks.id.str.contains('_columns_')),
        ('Column blocks of P', 'P_feat or P_graph', masks.family == 'column_blocks'),
        ('Feature columns of P', 'Any 1–7 of 8', masks.family == 'projection_features'),
        ('Input columns of W1', 'Any 1–8 of 8', masks.family == 'input_features'),
        ('Matched W1 and P', 'One shared feature', masks.family == 'matched_features'),
        ('FTall', 'All 5 modules', masks.full)]
    if not masks.id.is_unique or not sum(g for _, _, g in groups).eq(1).all():
        raise ValueError('Each mask must belong to exactly one family')
    rows = [(name, rule, int(group.sum())) for name, rule, group in groups]
    rows.insert(-1, ('SF subtotal', 'Partial updates', int((~masks.full).sum())))
    return pd.DataFrame(rows, columns=['parameters', 'selection_rule', 'masks'])


def main():
    args = arguments('Table I and Table II (A–C)')
    args.output.mkdir(parents=True, exist_ok=True)
    source, grid, baseline = [yaml.safe_load((ROOT/'configs'/f'{key}.yaml').read_text())
                              for key in ('source_d1', 'finetune_grid', 'baselines')]
    if any(source[k] != baseline[k] for k in source):
        raise ValueError('Source and baseline settings differ')
    rows = [('Initialization', 'Random', 'D1 member weights'),
            ('Learning rate', source['lr'], grid['lrs']),
            ('Weight decay', source['weight_decay'], 0),
            ('Dropout', source['dropout'], 0),
            ('Epochs', f"Up to {source['max_epochs']}", grid['epochs']),
            ('Patience', source['patience'], 'None'),
            ('Selection', 'Epoch', 'Configuration'),
            ('D1 validation', 'Channel AUPRC', '—'),
            ('Target validation', 'Patient mean AUPRC', 'Patient mean AUPRC')]
    rf = baseline['RF']
    rf['max_depth'] = ['unlimited' if x is None else x for x in rf['max_depth']]
    rf['class_weight'] = 'balanced_subsample'
    tables = {'I': roi_table(pd.read_csv(args.atlas / 'roi40.csv')),
              'II_A': mask_table(pd.read_csv(args.results / 'adaptation/masks.csv')),
              'II_B': pd.DataFrame(rows, columns=['setting', 'from_scratch', 'SF_and_FTall']),
              'II_C': pd.DataFrame([rf])}
    for name, table in tables.items():
        table.to_csv(args.output / f'Table_{name}.csv', index=False)


if __name__ == '__main__':
    main()
