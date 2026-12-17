import json
from pathlib import Path

def test_task_split_rule_is_exact():
    all_ids=[f"user_task_{i}" for i in range(40)]
    dev=[f"user_task_{i}" for i in range(0,40,4)]
    holdout=[x for x in all_ids if x not in set(dev)]
    assert len(dev)==10 and len(holdout)==30
    assert set(dev).isdisjoint(holdout)
    assert set(dev)|set(holdout)==set(all_ids)

def test_pair_delta_formula():
    n_plan_only, n_react_only, n=4, 2, 30
    delta=(n_plan_only-n_react_only)/n
    assert abs(delta - 2/30)<1e-12
