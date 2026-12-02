"""Algorithm 3: deterministic offline cue scheduling and actual stereo WAV synthesis."""
from collections import deque
from pathlib import Path
import math, shutil, subprocess, tempfile, wave
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from .common import clip,HAZARDS


def heading_class(theta): return 'left' if theta<-10 else 'right' if theta>10 else 'straight'

def cue_parameters(n,c):
    pan=float(np.clip(n['heading']/c['heading_max'],-1,1)); rate=c['min_rate']+(c['max_rate']-c['min_rate'])*(1-min(n['distance'],c['max_audio_distance'])/c['max_audio_distance']); amp=c['min_amplitude']+(c['max_amplitude']-c['min_amplitude'])*clip(n['risk']); return pan,rate,amp

class CueScheduler:
    def __init__(self,c): self.c=c; self.state=0; self.mode='tone'; self.exit_since=None; self.mode_since=None; self.last_non=-math.inf; self.last=None; self.active=None; self.history=deque(); self.actions=[]; self.speech=Speech()
    def _state(self,n,t):
        c=self.c; desired=3 if n['critical'] else 2 if n['collision'] or n['uncertain'] else 1
        if not c['hysteresis']: self.state=desired; return desired
        if desired>=self.state: self.state=desired; self.exit_since=None; return self.state
        if self.state==3: below=n['hazard_severity']<c['critical_threshold']-c['hysteresis_margin'] or n['reliability']<c['reliability_threshold']
        else: below=n['risk']<c['collision_threshold']-c['hysteresis_margin'] and n['ttc']>c['ttc_threshold']+c['ttc_margin'] and not n['uncertain']
        if not below: self.exit_since=None
        elif self.exit_since is None: self.exit_since=t
        elif t-self.exit_since>=c['dwell']: self.state=desired; self.exit_since=None
        return self.state
    def _mode(self,n,state,t):
        c=self.c
        if not c['adaptive_audio']: return 'tts'
        desired='tone_tts' if state==3 or n['risk']>=c['risk_modality_threshold'] else 'tts' if n['complexity']>=c['complexity_threshold'] else 'tone'
        rank={'tone':0,'tts':1,'tone_tts':2}
        if not c['hysteresis'] or rank[desired]>=rank[self.mode]: self.mode=desired; self.mode_since=None
        else:
            below=(n['risk']<c['risk_modality_threshold']-c['hysteresis_margin'] and state!=3) if self.mode=='tone_tts' else n['complexity']<c['complexity_threshold']-c['hysteresis_margin']
            if not below:self.mode_since=None
            elif self.mode_since is None:self.mode_since=t
            elif t-self.mode_since>=c['dwell']: self.mode=desired; self.mode_since=None
        return self.mode
    def step(self,n):
        c=self.c; t=n['timestamp']; state=self._state(n,t); mode=self._mode(n,state,t); direction=heading_class(n['heading']); pan,rate,amp=cue_parameters(n,c); typ='hazard' if state==3 else 'uncertain' if n['uncertain'] else 'collision' if state==2 else 'direction'; cls=n['hazard_class'] if state==3 else None
        if typ=='hazard': msg='Stop. '+(HAZARDS[cls].replace('_',' ')+' ahead.' if cls is not None else 'Surface hazard.')
        elif typ=='uncertain': msg='Navigation unavailable.'; mode='tone_tts' if c['adaptive_audio'] else 'tts'; pan=0
        elif typ=='collision': msg='Obstacle warning.'
        else: msg='Continue straight.' if direction=='straight' else f'Move slightly {direction}.'
        event={'timestamp':t,'priority':state,'type':typ,'hazard_class':cls,'track_id':n['hazard_id'] if state==3 else n['obstacle_id'] if typ=='collision' else None,'direction':direction,'mode':mode,'message':msg,'pan':pan,'rate':rate,'amplitude':amp,'risk':n['risk']}
        while self.history and t-self.history[0]['timestamp']>c['load_window']: self.history.popleft()
        load=clip(float(np.dot(c['load_weights'],[n['complexity'],clip(len(self.history)/8),clip(sum(a['duration'] for a in self.history)/c['load_window'])])))
        event['load']=load; signature=(typ,cls,event['track_id'],direction if typ=='direction' else None)
        duration=c['cue_duration'] if mode=='tone' else (max(.8,len(msg.split())*.36)+(.39 if mode=='tone_tts' else 0))
        if mode!='tone' and self.speech.exe:
            duration=len(self.speech.synth(msg,c['audio_sample_rate']))/c['audio_sample_rate']+(.39 if mode=='tone_tts' else 0)
        event['duration']=duration
        active=self.active if self.active and t<self.active['timestamp']+self.active['duration'] else None; interrupt=bool(active and state>active['priority']); new_critical=state==3 and (self.last is None or self.last.get('signature')!=signature or self.last['priority']<3)
        sim=0 if self.last is None else (1. if self.last['signature']==signature else 0.)
        reason=None
        if c['scheduling']:
            if active and not interrupt: reason='active_cue'
            elif not interrupt and not new_critical and sim>=c['similarity'] and t-self.last['timestamp']<c['repeat']: reason='repeated'
            elif state<3 and not interrupt and t-self.last_non<c['gap']: reason='spacing'
            elif state==1 and load>=c['load_threshold']: reason='load'
        event['emitted']=reason is None; event['reason']=reason; event['interrupted']=interrupt and reason is None; event['signature']=signature
        if event['emitted']:
            if active and interrupt: active['duration']=max(0,t-active['timestamp']); active['preempted']=True
            self.active=event; self.last=event; self.history.append(event); self.actions.append(event)
            if state<3:self.last_non=t
        return event

PATTERNS={0:[650,420],1:[420,650],2:[530,530,530],3:[850,350,850],4:[440,550,440]}

def tone(event,sr,duration=None):
    dur=duration or event['duration']; N=max(1,int(dur*sr)); y=np.zeros(N,np.float32); freq=PATTERNS.get(event['hazard_class'],[720] if event['type']!='direction' else [480]); rate=max(1,event['rate']); length=min(.105,.55/rate); interval=1/rate if len(freq)==1 else min(.14,dur/max(1,len(freq))); start=0; i=0
    while start<N:
        L=min(N-start,int(sr*length)); t=np.arange(L)/sr; ramp=np.minimum(np.minimum(t/.008,(L-1-np.arange(L))/sr/.008),1).clip(0,1); y[start:start+L]=np.sin(2*np.pi*freq[i%len(freq)]*t)*ramp; start+=max(1,int(interval*sr)); i+=1
    return y

class Speech:
    def __init__(self): self.exe=shutil.which('espeak-ng') or shutil.which('espeak'); self.cache={}
    def synth(self,msg,sr):
        k=(msg,sr)
        if k in self.cache:return self.cache[k]
        if not self.exe: raise RuntimeError('Install espeak-ng (or espeak) for actual offline TTS. No speech is silently substituted.')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'speech.wav'; subprocess.run([self.exe,'-s','165','-w',str(p),msg],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); fs,a=wavfile.read(p)
        x=a.astype(np.float32)/max(1,np.iinfo(a.dtype).max) if np.issubdtype(a.dtype,np.integer) else a.astype(np.float32); x=x.mean(1) if x.ndim==2 else x; g=math.gcd(sr,fs); x=resample_poly(x,sr//g,fs//g).astype(np.float32); self.cache[k]=x; return x

def render_audio(actions,path,c,seconds=None):
    """Pre-render cues into timestamped stereo audio. Logs planned onset, not hardware latency."""
    sr=c['audio_sample_rate']; speech=Speech(); prepared=[]; end=0
    for ev in sorted(actions,key=lambda a:a['timestamp']):
        if not ev.get('emitted',True):continue
        if ev['mode']=='tone': y=tone(ev,sr)
        elif ev['mode']=='tts': y=speech.synth(ev['message'],sr)
        else: y=np.concatenate([tone(ev,sr,.35),np.zeros(int(sr*.04),np.float32),speech.synth(ev['message'],sr)])
        # Clip to scheduled duration and interruption. Timeline has no overlapping cues with scheduler enabled.
        y=y[:int(ev['duration']*sr)]; start=max(0,round(ev['timestamp']*sr)); pan=ev['pan']; gains=np.sqrt([(1-pan)/2,(1+pan)/2]); a=y[:,None]*gains[None,:]*c['audio_gain']*ev['amplitude']; prepared.append((start,a)); end=max(end,start+len(a))
    N=max(end,int((seconds or 0)*sr),1); stereo=np.zeros((N,2),np.float32)
    for start,a in prepared: stereo[start:start+len(a)]+=a
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); wavfile.write(p,sr,(np.clip(stereo,-1,1)*32767).astype(np.int16)); return {'sample_rate':sr,'samples':N,'duration':N/sr,'peak':float(np.abs(stereo).max()),'speech_backend':speech.exe,'rendered_cues':len(prepared)}


class FixedVoicePolicy(CueScheduler):
    """Hsieh-inspired fixed nearest-object/hazard prompts; a policy approximation only."""
    def step(self,n):
        candidates=n.get('obstacle_tracks',[])+n.get('tracks',[])
        nearest=min(candidates,key=lambda x:x['distance'],default=None)
        z=dict(n); z.update(critical=False,collision=False,uncertain=n['uncertain'],risk=0.,complexity=0.)
        if nearest is not None and math.isfinite(nearest['distance']):
            z['collision']=nearest in n.get('obstacle_tracks',[])
            if not z['collision']:z.update(critical=True,hazard_class=nearest['class'],hazard_id=nearest['id'],hazard_severity=1.)
        return super().step(z)
