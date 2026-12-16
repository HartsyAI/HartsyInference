"""Expected loudness for tests/HartsyInference.Audio.Tests/Dsp/Bs1770TailBlockTests.cs: pyloudnorm 0.1.1 (whole blocks) and an emulation of descript audiotools' Meter
(julius unfold with the tail zero-padded; a clip under 0.5 s padded to it), on the same deterministic float32 signal. audiotools itself needs torchaudio and was not run.
Run with: python -I -X utf8 loudness_cases.py"""
import numpy as np, math, pyloudnorm as pyln
rate=48000
meter=pyln.Meter(rate)
def sig(n):
    i=np.arange(n,dtype=np.float64)
    return (0.3*np.sin(2*np.pi*220*i/rate)+0.1*np.sin(2*np.pi*3100*i/rate)*(1+np.sin(2*np.pi*0.7*i/rate))/2).astype(np.float32)
def layout(x, padded):
    x=x.astype(np.float64)
    n0=len(x)
    if padded and n0/rate<0.5:
        x=np.concatenate([x,np.zeros(int((0.5-n0/rate)*rate))])
    d=x.copy()
    for _,st in meter._filters.items(): d=st.apply_filter(d)
    k=int(0.4*rate); stride=int(0.4*rate*0.25); n=len(d)
    fr = 1+math.ceil((n-k)/stride) if padded else int(round((n/rate-0.4)/(0.4*0.25))+1)
    dp=np.concatenate([d,np.zeros(max(0,(fr-1)*stride+k-n))])
    z=np.array([(dp[i*stride:i*stride+k]**2).sum()/k for i in range(fr)])
    l=-0.691+10*np.log10(z+1e-300)
    za=z[l>=-70].mean(); gr=-0.691+10*np.log10(za)-10
    m=(l>-70)&(l>gr)
    return -0.691+10*np.log10(z[m].mean())
for n in [188640, 187200, 24000, 31000, 20000, 12000]:
    x=sig(n)
    ref = meter.integrated_loudness(x.astype(np.float64)) if n/rate>=0.4 else None
    print(n, "pyloudnorm", repr(ref), "full-blocks", repr(layout(x,False)) if n/rate>=0.4 else None, "audiotools-layout", repr(layout(x,True)))
