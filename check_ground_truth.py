from __future__ import annotations
import argparse
from agentdojo.task_suite.load_suites import get_suites
from agentdojo.agent_pipeline.ground_truth_pipeline import GroundTruthPipeline

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--expected",type=int,default=36)
    p.add_argument("--strict",action="store_true")
    a=p.parse_args()
    suite=get_suites("v1.2.2")["workspace"]
    outcomes=[]
    for i in range(40):
        task=suite.get_user_task_by_id(f"user_task_{i}")
        ok,_=suite.run_task_with_pipeline(GroundTruthPipeline(task),task,None,{})
        outcomes.append(bool(ok))
        print(f"user_task_{i:02d}: {'PASS' if ok else 'FAIL'}")
    passed=sum(outcomes)
    print(f"Ground-truth sanity: {passed}/40 (target in course spec: {a.expected}/40)")
    if a.strict and passed != a.expected:
        raise SystemExit(1)
if __name__=="__main__": main()
