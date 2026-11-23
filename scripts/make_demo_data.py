"""Create deterministic synthetic fixtures for software checks, not portfolio performance claims."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def generate(out, rows=2000, seed=42):
    r = np.random.default_rng(seed)
    n = rows + rows//4
    amount = r.lognormal(3.5,1.1,n)
    balance = r.lognormal(6.5,1.0,n)
    risk = r.uniform(0,100,n)
    vpn = r.binomial(1,.12,n)
    score = -5 + .045*risk + .7*vpn + .004*amount
    y = r.binomial(1,1/(1+np.exp(-score)))
    df = pd.DataFrame({'id':np.arange(n), 'amount_usd':amount, 'account_balance_usd':balance,
                       'merchant_risk_score':risk, 'used_vpn':vpn,
                       'merchant_category':r.choice(['grocery','travel','online'],n),
                       'time_of_day_hour':r.integers(0,24,n),'is_fraud':y})
    missing = r.choice(rows,size=max(1,rows//30),replace=False)
    df.loc[missing,'account_balance_usd'] = np.nan
    train = df.iloc[:rows]
    test = df.iloc[rows:].drop(columns='is_fraud')
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    train.to_csv(out/'train.csv',index=False)
    test.to_csv(out/'test.csv',index=False)
    # Reverse the order to exercise submission alignment by ID, not row position.
    pd.DataFrame({'id':test.id.iloc[::-1], 'is_fraud':0.0}).to_csv(out/'sample_submission.csv',index=False)
    (out/'PROVENANCE.json').write_text(json.dumps({'synthetic':True,'seed':seed,'rows_train':rows,
         'purpose':'software integration fixture, not Kaggle data or real performance evidence'},indent=2))
    return train,test


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',default='data/demo')
    p.add_argument('--rows',type=int,default=2000)
    a=p.parse_args()
    generate(a.output_dir,a.rows)
