"""Check the manuscript exports against the included results."""
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def export(script, output):
    subprocess.run([sys.executable, str(ROOT/'figures'/script), '--output', str(output)], check=True)


def test_tables(tmp_path):
    export('tables.py', tmp_path)
    groups = pd.read_csv(tmp_path/'Table_I.csv')
    assert groups.rois.tolist() == [12, 4, 4, 8, 8, 4]
    assert 'Fusiform' in groups.atlas_labels.iloc[3]
    assert pd.read_csv(tmp_path/'Table_II_A.csv').masks.tolist() == [30, 36, 18, 2, 254, 255, 8, 603, 1]
    assert len(pd.read_csv(tmp_path/'Table_II_B.csv')) == 9
    assert pd.read_csv(tmp_path/'Table_II_C.csv').n_estimators.item() == 500


def test_supplement(tmp_path):
    export('supp_figures.py', tmp_path)
    assert {p.stem for p in tmp_path.glob('*.pdf')} == {'FigS1', 'FigS2', 'FigS3'}
    for name, terms in [('FigS1', ['ΔAUPRC', 'T0 − M0', 'P0 − T0', 'S0 − T0']),
                        ('FigS3', ['Changed D2 fits', 'Changed D3 fits', '180', '170'])]:
        svg = ET.parse(tmp_path/f'{name}.svg').getroot()
        assert svg.get('width') == '252pt'
        assert all(term in ''.join(svg.itertext()) for term in terms)
    data = pd.read_csv(ROOT/'results/adaptation/projection_blocks.csv')
    counts = data.groupby(['dataset', 'block']).relative_norm.agg(lambda v: (v > 0).sum())
    assert counts.to_dict() == {('D2', 'feature'): 170, ('D2', 'graph'): 3,
                                ('D3', 'feature'): 166, ('D3', 'graph'): 8}
