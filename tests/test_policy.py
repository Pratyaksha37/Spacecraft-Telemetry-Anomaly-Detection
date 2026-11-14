import numpy as np
from src.detection.policy import apply_policy, fit_policy


def test_confirmation_and_release_do_not_backfill():
    policy = {'upper':2,'lower':1,'enter_count':3,'release_count':2}
    scores = np.array([0,3,3,3,1.5,.5,.5,3,3,0])
    assert apply_policy(scores,policy).tolist()==[False,False,False,True,True,True,False,False,False,False]


def test_policy_uses_no_future_scores():
    policy = fit_policy(np.array([.1,.2,.3]),.995,3,2,.6,3)
    scores = np.array([0,1,1,0,0,0,2])
    for end in range(len(scores)+1):
        np.testing.assert_array_equal(apply_policy(scores[:end],policy),apply_policy(scores,policy)[:end])
    assert policy['upper']>=.2+3*np.std([.1,.2,.3])
    assert not apply_policy(np.array([policy['upper']]),policy)[0]
