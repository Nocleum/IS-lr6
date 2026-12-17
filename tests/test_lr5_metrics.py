from src.lr5.metrics import pass_curves, wilson

def test_pass_k_estimators():
    curve=pass_curves({'a':[1,1,1,1,0]})
    assert curve[0]['pass^k']==.8 and curve[0]['pass@k']==.8
    assert abs(curve[1]['pass^k']-.6)<1e-9
    assert curve[1]['pass@k']==1.0
    assert curve[-1]['pass^k']==0.0

def test_wilson_reference_example():
    lo,hi=wilson(10,16)
    assert round(lo,2)==.39 and round(hi,2)==.82
