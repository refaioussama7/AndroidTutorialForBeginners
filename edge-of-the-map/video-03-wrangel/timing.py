# Estimate start/end of each narration line from pauses in the voiceover.
import json,subprocess
def sil(f):
    out=subprocess.run(["ffmpeg","-i",f,"-af","silencedetect=noise=-35dB:d=0.25","-f","null","-"],capture_output=True,text=True).stderr
    s=[];cur=None
    for l in out.splitlines():
        if "silence_start" in l: cur=float(l.split("silence_start:")[1])
        if "silence_end" in l and cur is not None: s.append((cur,float(l.split("silence_end:")[1].split("|")[0]))); cur=None
    return s
def dur(f): return float(subprocess.run(["ffprobe","-v","error","-show_entries","format=duration","-of","csv=p=0",f],capture_output=True,text=True).stdout)
res=[];offset=0
for part,mp3 in (("part1.txt","vo1.mp3"),("part2.txt","vo2.mp3")):
    lines=[l.strip() for l in open(part) if l.strip()]
    D=dur(mp3); S=sil(mp3)
    speech_start=S[0][1] if S and S[0][0]<0.05 else 0.0
    speech_end=S[-1][0] if S and S[-1][1]>D-0.1 else D
    w=[len(l)+12 for l in lines]; tot=sum(w)  # +12 approximates the pause after each line
    t=speech_start; prev=speech_start; used=set()
    for i,l in enumerate(lines):
        est=speech_start+(speech_end-speech_start)*sum(w[:i+1])/tot
        if i==len(lines)-1: end=speech_end
        else:
            cands=[(abs((a+b)/2-est),j,a,b) for j,(a,b) in enumerate(S) if j not in used and a>prev+0.6 and abs((a+b)/2-est)<3.0]
            if cands:
                c=min(cands); used.add(c[1]); end=c[2]
            else: end=est
        res.append({"text":l,"start":round(offset+prev,2),"end":round(offset+end,2)})
        nxt=[b for (a,b) in S if abs(a-end)<0.01]
        prev=nxt[0] if nxt else end
    offset+=D+1.0
json.dump(res,open("timing.json","w"),indent=1)
for i,r in enumerate(res): print(i,r["start"],r["end"],r["text"][:60])
