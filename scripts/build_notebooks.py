"""Build portable notebooks from the tested Python source."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cell(kind,text):
    c={'cell_type':kind,'metadata':{},'source':text.splitlines(keepends=True)}
    if kind=='code': c.update(execution_count=None,outputs=[])
    return c


def save(name,cells):
    notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
              'language_info':{'name':'python','version':'3.12.14'}},'nbformat':4,'nbformat_minor':5}
    for i,c in enumerate(cells): c['id']=f'cell-{i:02d}'
    (ROOT/'notebooks'/name).write_text(json.dumps(notebook,indent=1),encoding='utf-8')


metrics=(ROOT/'src/metrics.py').read_text().replace('from __future__ import annotations\n','')
reference=(ROOT/'src/reference_benchmark.py').read_text().replace('from __future__ import annotations\n','')
reference=reference.replace('from .metrics import evaluate_threshold, find_lowest_cost_threshold','')
reference=reference.split("if __name__ == '__main__':")[0]
setup='''import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
# If packages are missing, run: %pip install numpy pandas scikit-learn matplotlib joblib
'''
save('02_temporal_reference_benchmark.ipynb',[
    cell('markdown','# Credit Card Fraud Temporal Reference Benchmark\n\nThis standalone notebook runs the Worldline/ULB benchmark. It is separate from Kaggle Playground S6E11. The first run downloads a public CSV of approximately 151 MB from the official TensorFlow tutorial URL and verifies its checksum. No Kaggle account or private-repository access is required.\n\nThe final temporal test set is used only after the model and threshold are selected on validation. Exact protocol and limitations are printed in the result.'),
    cell('code',setup),
    cell('markdown','## Tested implementation\nThe following functions are generated from the repository modules. No training has run until the next section.'),
    cell('code',metrics+'\n\n'+reference),
    cell('markdown','## Run the benchmark\nPrespecified logistic regression and histogram gradient boosting are compared. Do not repeatedly modify settings after looking at test results.'),
    cell('code',"args = parse_args([])\nresults = run(args)\nprint('Selected on validation:', results['selected_model'])\n"),
    cell('code',"summary = pd.DataFrame({name: data['test'] for name, data in results['models'].items()}).T\nprint(summary.to_string())\nprint(json.dumps(results['models'][results['selected_model']]['test_threshold'], indent=2))\n"),
    cell('code',"from IPython.display import Image, display\ndisplay(Image(filename=str(Path(args.output_dir) / 'evaluation.png')))\n"),
    cell('markdown','## Interpretation\nROC AUC is a ranking metric, not the proportion of frauds detected. Average precision is not trapezoidal PR AUC. The 20:1 false-negative:false-positive cost ratio is illustrative. Historical European data and only two days of activity cannot establish present-day bank performance. Customer-disjoint validation cannot be checked without cardholder IDs; upstream PCA cannot be refit.\n\nSources: [TensorFlow data tutorial](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data), [original Worldline/ULB dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), [average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).')
])
# The former duplicated competition implementation is replaced with a thin source-driven entry point.
save('01_eda_and_catboost_baseline.ipynb',[
    cell('markdown','# Kaggle S6E11 Fraud Evaluation\n\nRun this notebook from a downloaded repository checkout. Supply authorized Kaggle train.csv and test.csv under data/raw. This notebook uses the corrected shared modules rather than a separate implementation. For a standalone notebook with immediately available public data, use 02_temporal_reference_benchmark.ipynb.'),
    cell('code',"from pathlib import Path\nimport sys\nroot = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\nsys.path.insert(0, str(root))\nfrom src.data import load_competition_data\nfrom src.train import parse_args, train\n"),
    cell('code',"data_dir = root / 'data' / 'raw'\ntraining, testing, sample = load_competition_data(data_dir)\nprint(training.shape, testing.shape)\nprint(training.is_fraud.value_counts())\nprint(training.isna().sum().sort_values(ascending=False).head())\n"),
    cell('markdown','## Development CV and separate holdout\nAll learned preprocessing is fitted within training partitions. Model settings are fixed before inspecting the holdout. Threshold selection uses development OOF predictions only. The final submission model is refitted on all labelled rows after holdout evaluation is frozen.'),
    cell('code',"args = parse_args(['--data-dir', str(data_dir), '--output-dir', str(root/'outputs'/'competition'), '--model', 'logistic'])\nmetrics = train(args)\n"),
    cell('markdown','To use CatBoost, install the optional dependency and choose --model catboost before running the experiment. No authenticated competition data was available in the development session, so this notebook intentionally contains no fabricated competition outputs.')
])
print('Built two notebooks.')
