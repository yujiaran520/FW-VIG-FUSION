"""Bounded read-only runtime trajectories; no reference data or accuracy scoring."""
from collections import deque
import math
import numpy as np


class TrajectoryOverlay:
    def __init__(self,origin_s,map_origin,geotransform,limit=12000):
        self.origin_s=origin_s;self.map_origin=np.asarray(map_origin,dtype=float)
        gt=geotransform;self.map_corner=np.array([gt[0],gt[3]])
        self.pixel_inverse=np.linalg.inv(np.array([[gt[1],gt[2]],[gt[4],gt[5]]]))
        self.history={key:deque(maxlen=limit) for key in ('raw','fused')}
        self.arrivals={key:deque(maxlen=1000) for key in ('raw','fused','ukf_input','body')}
        self.counts={key:0 for key in self.arrivals}
        self.fit=None;self.alignment='waiting';self.clock=None;self.last_clock=None
        self.attempts=self.fixes=0;self.compute=deque(maxlen=100);self.end_to_end=deque(maxlen=100)

    def reset(self):
        for q in (*self.history.values(),*self.arrivals.values()):q.clear()
        self.fit=None;self.alignment='waiting'
        self.counts={key:0 for key in self.arrivals}
        self.attempts=self.fixes=0;self.compute.clear();self.end_to_end.clear()

    def set_clock(self,epoch):
        if self.last_clock is not None and epoch<self.last_clock-1.:self.reset()
        self.clock=self.last_clock=epoch

    def alignment_event(self,event):
        state=event.get('state','waiting')
        if state=='reset':self.reset()
        self.alignment=state
        if state=='locked' and self.fit is None:
            values=[event.get(k) for k in ('yaw_deg','tx','ty','stamp')]
            if all(v is not None and math.isfinite(v) for v in values):
                angle=math.radians(values[0]);self.fit=(np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]]),
                    np.array(values[1:3]),values[3])
            else:self.alignment='waiting'

    def odom(self,key,epoch,x,y,receipt_monotonic):
        if key not in self.arrivals or not np.isfinite([epoch,x,y]).all():return
        self.counts[key]+=1;self.arrivals[key].append((receipt_monotonic,epoch))
        if key not in self.history:return
        history=self.history[key]
        if history and epoch<history[-1][0]:
            if history[-1][0]-epoch<1.:return
            self.reset();history=self.history[key]
        if history and epoch==history[-1][0]:
            history[-1]=(epoch,x,y) # Latest posterior at this epoch, not another reference sample.
            return
        history.append((epoch,x,y))

    def diagnostic(self,details,receipt_clock=None):
        self.attempts+=1;self.fixes+=details.get('result')=='accepted_ground_point'
        value=details.get('processing_ms')
        if value is not None and math.isfinite(value):self.compute.append(value)
        stamp=details.get('stamp')
        if stamp is not None and receipt_clock is not None:
            lag=receipt_clock-stamp
            if math.isfinite(lag):self.end_to_end.append(lag*1000.)

    def snapshot(self,wall_now,max_points=1200):
        clock=self.clock
        rows={k:np.asarray([r for r in q if clock is not None and r[0]<=clock],dtype=float).reshape(-1,3) for k,q in self.history.items()}
        if self.fit is not None:
            rows['raw']=rows['raw'].copy();rows['raw'][:,1:]=rows['raw'][:,1:]@self.fit[0].T+self.fit[1]
        else:rows['raw']=np.empty((0,3)) # Never overlay an unanchored VINS world as map coordinates.
        def pixels(a):
            if len(a)>max_points:a=a[np.linspace(0,len(a)-1,max_points,dtype=int)]
            if not len(a):return []
            xy=(a[:,1:]+self.map_origin-self.map_corner)@self.pixel_inverse.T-.5
            return np.column_stack([a[:,0],xy]).tolist()
        rates={}
        for key,q in self.arrivals.items():
            recent=[r for r in q if wall_now-10.<=r[0]<=wall_now]
            duration=recent[-1][0]-recent[0][0] if len(recent)>1 else 0.
            rates[key]=dict(messages_hz=(len(recent)-1)/duration if duration>0 else None,
                unique_state_hz=(len({r[1] for r in recent})-1)/duration if duration>0 else None)
        return dict(clock_s=clock,bag_s=clock-self.origin_s if clock is not None else None,
            alignment=self.alignment,tracks=dict(vins=pixels(rows['raw']),fused=pixels(rows['fused'])),
            counts=dict(self.counts),rates=rates,attempts=self.attempts,fixes=self.fixes,
            compute_p95_ms=float(np.percentile(self.compute,95)) if self.compute else None,
            end_to_end_p95_ms=float(np.percentile(self.end_to_end,95)) if self.end_to_end else None)
