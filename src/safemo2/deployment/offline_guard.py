"""Offline state machine. Outputs are proposals, NEVER motor commands.

All limits are explicit caller inputs. No hardware defaults, SDK, DDS or network.
FAULT emits no target; this is NOT a physical emergency stop or balance policy.
A missing tick cannot be handled by this class without an independent watchdog.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class GuardResult:
    state: str
    target: object
    reason: str

class OfflineGuard:
    def __init__(self, *, lower, upper, velocity_limit, action_limit,
                 target_rate, scale, offset, timeout_s, startup_s, shutdown_s):
        values=[np.asarray(x,dtype=float).copy() for x in
                [lower,upper,velocity_limit,action_limit,target_rate,scale,offset]]
        n=values[0].size
        if n==0 or any(x.shape!=(n,) or not np.isfinite(x).all() for x in values):
            raise ValueError('Every parameter must be a finite joint-ordered vector')
        self.lower,self.upper,self.vlim,self.alim,self.rate,self.scale,self.offset=values
        if not (np.all(self.lower<self.upper) and all(np.all(x>0) for x in [self.vlim,self.alim,self.rate]) and np.all(self.scale!=0)):
            raise ValueError('Invalid limits/scaling')
        if any(not np.isfinite(x) or x<=0 for x in [timeout_s,startup_s,shutdown_s]):raise ValueError('Durations must be explicit and positive')
        if np.any(self.rate>self.vlim):raise ValueError('Target slew rate exceeds the declared velocity limit')
        self.timeout=timeout_s;self.startup=startup_s;self.shutdown=shutdown_s;self.n=n
        self.state='DISARMED';self.events=[];self.last_tick=None;self.last_obs=None;self.last_seq=None;self.last=None
    def _vector(self,x):
        a=np.asarray(x,dtype=float)
        if a.shape!=(self.n,) or not np.isfinite(a).all():raise ValueError('Invalid vector')
        return a
    def _inside(self,q):return bool(np.all((q>=self.lower)&(q<=self.upper)))
    def _result(self,reason,target=None):
        self.events.append({'state':self.state,'reason':reason,'time':self.last_tick})
        return GuardResult(self.state,None if target is None else target.copy(),reason)
    def _fault(self,reason):self.state='FAULT';return self._result(reason)
    def emergency_stop(self):return self._fault('software_stop_only_no_physical_estop')
    def arm(self,*,now,position,observation_time,sequence):
        if self.state!='DISARMED':return self._fault('explicit_new_session_required')
        try:q=self._vector(position)
        except (ValueError,TypeError):return self._fault('invalid_initial_pose')
        if not all(np.isfinite(t) for t in [now,observation_time]) or not 0<=now-observation_time<=self.timeout or not isinstance(sequence,int):return self._fault('invalid_initial_clock')
        if not self._inside(q):return self._fault('initial_position_limit')
        self.state='STARTING';self.started=now;self.initial=q.copy();self.last=q.copy();self.last_tick=now;self.last_obs=observation_time;self.last_seq=sequence
        return self._result('offline_session_armed',q)
    def watchdog(self,now):
        if self.state not in ['STARTING','RUNNING','STOPPING']:return self._result('inactive')
        if not np.isfinite(now) or now<self.last_tick or now-self.last_tick>self.timeout or now-self.last_obs>self.timeout:return self._fault('communication_or_loop_timeout')
        return self._result('watchdog_ok')
    def request_shutdown(self,*,now,approved_target):
        if self.state not in ['STARTING','RUNNING']:return self._fault('invalid_shutdown_state')
        if self.watchdog(now).state=='FAULT':return self._result('shutdown_clock_invalid')
        try:q=self._vector(approved_target)
        except (TypeError,ValueError):return self._fault('no_valid_shutdown_target')
        if not self._inside(q):return self._fault('shutdown_position_limit')
        self.state='STOPPING';self.stop_started=now;self.stop_initial=self.last.copy();self.stop_target=q.copy()
        return self._result('offline_shutdown_requested')
    def tick(self,*,now,observation_time,sequence,position,velocity,action):
        if self.state not in ['STARTING','RUNNING','STOPPING']:return self._result('not_active')
        try:q,v,u=[self._vector(x) for x in [position,velocity,action]]
        except (ValueError,TypeError):return self._fault('invalid_observation_or_action')
        if not all(np.isfinite(t) for t in [now,observation_time]) or not isinstance(sequence,int):return self._fault('invalid_clock')
        if now<=self.last_tick or now-self.last_tick>self.timeout:return self._fault('control_timing')
        if sequence<=self.last_seq or observation_time<=self.last_obs or not 0<=now-observation_time<=self.timeout:return self._fault('stale_or_future_observation')
        if not self._inside(q):return self._fault('observed_position_limit')
        if np.any(abs(v)>self.vlim):return self._fault('observed_velocity_limit')
        if np.any(abs(u)>self.alim):return self._fault('action_magnitude')
        desired=self.offset+self.scale*u
        if not self._inside(desired):return self._fault('requested_position_limit')
        if self.state=='STARTING':
            blend=min((now-self.started)/self.startup,1.);desired=self.initial+blend*(desired-self.initial)
            if blend==1:self.state='RUNNING'
        elif self.state=='STOPPING':
            blend=min((now-self.stop_started)/self.shutdown,1.);desired=self.stop_initial+blend*(self.stop_target-self.stop_initial)
        dt=now-self.last_tick;target=self.last+np.clip(desired-self.last,-self.rate*dt,self.rate*dt)
        if not self._inside(target):return self._fault('internal_limit_failure')
        self.last=target.copy();self.last_tick=now;self.last_obs=observation_time;self.last_seq=sequence
        if self.state=='STOPPING' and blend==1 and np.allclose(target,self.stop_target,rtol=0,atol=1e-12):self.state='STOPPED'
        return self._result('offline_proposal_only',target)
