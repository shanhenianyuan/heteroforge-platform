from __future__ import annotations
import hashlib, json, time
from collections import Counter

class LoopGuard:
    """Bounded agent loop with repeated-action and wall-clock safeguards."""
    def __init__(self, max_rounds: int, max_tool_calls: int, max_seconds: int = 900, repeat_limit: int = 3):
        self.max_rounds=max(1,int(max_rounds));self.max_tool_calls=max(1,int(max_tool_calls))
        self.max_seconds=max(30,int(max_seconds));self.repeat_limit=max(2,int(repeat_limit))
        self.started=time.monotonic();self.rounds=0;self.calls=0;self.signatures=Counter()
        self.last_progress_digest=None;self.stagnant_rounds=0;self.phase="retrieve";self.phase_history=[]
    def set_phase(self, phase: str) -> dict:
        allowed={"retrieve","plan","act","observe","reflect","verify","complete","blocked"}
        if phase not in allowed:
            raise ValueError(f"unknown Agent Loop phase: {phase}")
        previous=self.phase
        if previous != phase:
            self.phase=phase
            self.phase_history.append({"from":previous,"to":phase,"at_elapsed_seconds":round(time.monotonic()-self.started,2)})
            self.phase_history=self.phase_history[-40:]
        return {"previous":previous,"phase":phase}
    def allow_round(self) -> tuple[bool,str]:
        if self.rounds>=self.max_rounds:return False,"max_rounds_reached"
        if time.monotonic()-self.started>self.max_seconds:return False,"wall_clock_budget_exceeded"
        self.rounds+=1;return True,"ok"
    def before_tool(self,name: str,args: dict) -> tuple[bool,str]:
        if self.calls>=self.max_tool_calls:return False,"max_tool_calls_reached"
        signature=hashlib.sha256((name+json.dumps(args or {},sort_keys=True,ensure_ascii=False)).encode()).hexdigest()
        if self.signatures[signature]>=self.repeat_limit-1:return False,"repeated_identical_tool_call"
        self.signatures[signature]+=1;self.calls+=1
        return True,"ok"
    def observe_tool(self,name: str,args: dict,result: dict) -> tuple[bool,str]:
        digest=hashlib.sha256(json.dumps(result,sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest()
        if digest==self.last_progress_digest:self.stagnant_rounds+=1
        else:self.stagnant_rounds=0
        self.last_progress_digest=digest
        if self.stagnant_rounds>=5:return False,"no_new_evidence_stagnation"
        return True,"ok"
    def restore(self, state: dict | None):
        state=state or {}
        elapsed=max(0.0,min(float(state.get("elapsed_seconds",0.0)),float(self.max_seconds)))
        self.started=time.monotonic()-elapsed
        self.rounds=max(0,min(self.max_rounds,int(state.get("rounds",0))))
        self.calls=max(0,min(self.max_tool_calls,int(state.get("tool_calls",0))))
        self.signatures.update({str(k):int(v) for k,v in (state.get("signatures") or {}).items()})
        self.stagnant_rounds=max(0,int(state.get("stagnant_rounds",0)))
        self.last_progress_digest=state.get("last_progress_digest")
        self.phase=state.get("phase","retrieve") if state.get("phase") in {"retrieve","plan","act","observe","reflect","verify","complete","blocked"} else "retrieve"
        self.phase_history=list(state.get("phase_history") or [])[-40:]
    def snapshot(self):return {"rounds":self.rounds,"tool_calls":self.calls,"elapsed_seconds":round(time.monotonic()-self.started,2),"max_rounds":self.max_rounds,"max_tool_calls":self.max_tool_calls,"max_seconds":self.max_seconds,"signatures":dict(self.signatures),"stagnant_rounds":self.stagnant_rounds,"last_progress_digest":self.last_progress_digest,"phase":self.phase,"phase_history":self.phase_history}
