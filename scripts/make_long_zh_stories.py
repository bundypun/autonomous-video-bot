"""Make ~105s Mandarin Chinese story videos, one per photo (no cloud, no GPU).

Reuses existing un-watermarked Wan2.2 clip_raw.mp4 frames with Ken Burns motion.
Narration: local Piper zh_CN-huayan-medium (offline). Original music bed.
No lip-sync, synthetic voice, no real-person cloning.
"""
from __future__ import annotations

import json, math, struct, subprocess, wave
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/video_tasks"
PIPER = ROOT / ".venv/bin/piper"
ZH_VOICE = ROOT / "backends/piper-voices/zh_CN-huayan-medium.onnx"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

TITLE_SEC = 4.0
BEAT_SEC = 6.5
END_SEC = 5.0
# 1 title + 14 beats + 1 end = 4 + 91 + 5 = 100s, add 5s outro beat = 105s
N_BEATS = 15
TOTAL = TITLE_SEC + N_BEATS * BEAT_SEC + END_SEC  # 106.5
PITCH = 0.94

def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)

def dur(p: Path) -> float:
    r = run(["ffprobe","-v","error","-show_entries","format=duration","-of","default=nw=1:nk=1",str(p)])
    try: return float(r.stdout.strip())
    except Exception: return 0.0

def tts(text: str, wav: Path) -> bool:
    p = subprocess.run([str(PIPER), "-m", str(ZH_VOICE), "-f", str(wav)], input=text.encode(), capture_output=True)
    return p.returncode == 0 and dur(wav) > 0.3

def fit(src: Path, dst: Path, target: float) -> bool:
    d = dur(src)
    if d <= 0: return False
    parts = []
    if abs(PITCH - 1.0) > 0.02:
        parts.append(f"asetrate=22050*{PITCH},aresample=22050,atempo={1/PITCH:.5f}")
    if d > target:
        parts.append(f"atempo={min(1.5, d/target):.5f}")
    parts += ["apad","loudnorm=I=-16:TP=-2:LRA=11",
              "afade=t=in:st=0:d=0.05", f"afade=t=out:st={max(0.1,target-0.12):.3f}:d=0.12"]
    p = run(["ffmpeg","-v","error","-y","-i",str(src),"-af",",".join(parts),
             "-ar","44100","-ac","1","-t",f"{target:.3f}",str(dst)])
    return p.returncode == 0 and dst.exists()

def wrap(text: str, width: int = 16) -> str:
    if len(text) <= width: return text
    lines, cur = [], ""
    for ch in text:
        if len(cur) >= width and ch not in "，。！？、；：”’）】》":
            lines.append(cur); cur = ""
        cur += ch
    if cur: lines.append(cur)
    return "\n".join(lines[:3])

def drawtext(tag: Path, fs: int, y: str, color="white", box=True) -> str:
    b = ":box=1:boxcolor=black@0.50:boxborderw=14" if box else ""
    return (f"drawtext=fontfile={FONT}:textfile='{tag}':fontcolor={color}:"
            f"fontsize={fs}:line_spacing=10{b}:x=(w-tw)/2:y={y}")

def extract_frame(clip: Path, t: float, out: Path) -> bool:
    p = run(["ffmpeg","-v","error","-y","-ss",f"{t:.3f}","-i",str(clip),"-frames:v","1",str(out)])
    return p.returncode == 0 and out.exists()

def make_music(path: Path, seconds: float) -> bool:
    sr=44100; n=int(sr*seconds); t=np.arange(n)/sr; mix=np.zeros(n)
    beat=60.0/84.0; bar=4*beat
    chords=[[220.0,261.63,329.63],[174.61,220.0,261.63],[146.83,174.61,220.0],[196.0,246.94,293.66]]
    for b in range(int(math.ceil(seconds/bar))):
        st,en=b*bar,min(seconds,(b+1)*bar); i0,i1=int(st*sr),int(en*sr)
        if i1<=i0: continue
        tt=t[i0:i1]-st; env=np.clip(np.minimum(tt/1.0,(en-st-tt)/1.2),0,1)
        for f in chords[b%4]:
            for det in (-0.002,0.0,0.002): mix[i0:i1]+=0.09*env*np.sin(2*np.pi*f*(1+det)*tt+b*0.5)
        mix[i0:i1]+=0.14*env*np.sin(2*np.pi*(chords[b%4][0]/2)*tt)
        for k in range(4):
            ks=st+k*beat; ki,kl=int(ks*sr),int(0.25*sr)
            if ki+kl>n: kl=n-ki
            kt=np.arange(kl)/sr
            mix[ki:ki+kl]+=0.25*np.exp(-kt/0.08)*np.sin(2*np.pi*55*kt)
    rng=np.random.default_rng(21)
    for k in range(int(seconds/beat)):
        i,L=int((k*beat+beat/2)*sr),int(0.03*sr)
        if i+L<n: mix[i:i+L]+=0.012*rng.standard_normal(L)*np.exp(-np.arange(L)/(0.01*sr))
    mix/=max(1e-9,np.max(np.abs(mix)))*1.15
    data=np.stack([mix*0.97,mix],axis=1)
    with wave.open(str(path),"wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(data,-1,1)*32767).astype("<i2").tobytes())
    return path.exists()

def load_story(photo: str) -> dict:
    return json.loads((OUT/photo/"story.json").read_text(encoding="utf-8"))

def build_script(photo: str) -> dict:
    s = load_story(photo)
    title = s.get("title_suggestion") or f"{photo} 的故事"
    # Use Chinese-friendly titles
    titles = {
        "photo_01":"晨报里的一天",
        "photo_02":"黎明前的第一条消息",
        "photo_03":"菜市场里的守护者",
        "photo_04":"同一条街的黄昏",
        "photo_05":"公园里的未解之问",
        "photo_06":"六点钟的家",
        "photo_07":"午夜的最后截稿",
    }
    title = titles.get(photo, title)
    summary = s.get("summary","")
    setting = s.get("setting",{})
    loc = setting.get("location","这座城市")
    time_ = setting.get("time","这一天")
    tone = s.get("tone","")
    events = s.get("key_events") or []
    chars = s.get("characters") or []
    conflict = s.get("conflict") or ""
    uncertainties = s.get("uncertainties") or []

    # Build 15 narration beats (~6.5s each) = ~97s narration + cards = ~106s
    beats = []
    beats.append(f"在{loc}，{time_}，一个普通的故事悄悄开始。")
    beats.append(f"这是一则关于{title}的故事，来自一张真实的照片。")
    # summary split into chunks
    # make readable Chinese lines from summary/events
    if photo=="photo_01":
        beats += [
            "清晨的报纸摊开，头版写着“新闻快报”四个字。",
            "第一条消息，说的是回收与环保，提醒人们减少浪费。",
            "第二条消息，讲的是城市改善公共交通的新计划。",
            "第三条消息，记录了一群邻居在公园里一起清理垃圾。",
            "这些看似平常的新闻，其实都是普通人的生活。",
            "有人关心一条公交线路，有人关心脚下的公园。",
            "一座城市的温度，就藏在这些小事里。",
            "报纸会被折起，但做事的人还在继续。",
            "新的早晨来了，新的故事也会被写下来。",
            "也许改变世界的，不是大事件，而是每天的一点行动。",
            "当人们愿意停下来互相帮助，社区就有了光。",
            "这张旧报纸，记下的正是这份平凡的善意。",
            "故事没有结束，它还在每个人的生活里继续。"
        ]
    elif photo=="photo_02":
        beats += [
            "天还没亮，手机屏幕已经亮了起来。",
            "一位年轻记者，在社交平台发出了第一条更新。",
            "她反复确认每一个字，只想把事实说清楚。",
            "消息发出后，评论和转发开始一点点出现。",
            "有人在通勤路上看到，有人在早餐桌前读到。",
            "一条小小的动态，慢慢连起了整座城市。",
            "新闻不只是标题，它关系着每个人的生活。",
            "在喧闹的信息里，真实和耐心显得格外珍贵。",
            "她没有停下，又开始追下一条线索。",
            "屏幕背后，是一个人对这座城的责任。",
            "当第一缕阳光照进窗户，城市已经醒来。",
            "而那条消息，还在继续被人看见、被人记住。",
            "这就是今天的开始，一条消息，一个早晨。"
        ]
    elif photo=="photo_03":
        beats += [
            "市场刚开门，声音和人潮就涌了进来。",
            "穿着蓝色马甲的她，穿过摊位和叫卖声。",
            "有人问路，有人抱怨价格，她都耐心地听。",
            "她认识这里的摊主，也记得邻居的难处。",
            "一声问候，一个回答，让人心里踏实一点。",
            "她不是在表演英雄，只是在认真做身边的事。",
            "市场很吵，但她总能把问题一件件理清。",
            "小小的帮助，落在别人身上，就是很大的安心。",
            "有人笑着离开，有人点头道谢。",
            "她继续往前走，蓝色马甲在人群里很显眼。",
            "城市的善意，常常就穿着这样普通的衣服。",
            "等市场慢慢安静，她的脚步还没有停。",
            "这一天的忙碌，值得被看见。"
        ]
    elif photo=="photo_04":
        beats += [
            "黄昏的街道，路灯一盏一盏亮起来。",
            "一个男人提着袋子，沿着熟悉的路慢慢走。",
            "这条街他走过很多次，店招牌都认得。",
            "袋子不大，却装着一天的奔波和惦记。",
            "路人擦肩而过，没人知道他在想什么。",
            "也许是家里的晚饭，也许是明天的安排。",
            "他没有说话，只是稳稳地往前走。",
            "城市很大，但每个人都在守自己的小生活。",
            "脚步声混进街头的噪音里，很轻，也很真实。",
            "同一条路，见过他无数个平凡的傍晚。",
            "所谓生活，不过是把日子一步步走完。",
            "他拎着袋子转过街角，像把一天带回家。",
            "这平凡的一幕，就是很多人的真实。"
        ]
    elif photo=="photo_05":
        beats += [
            "早餐桌前，一条头条让人停下了手里的筷子。",
            "报纸上写着公园里发生的一起意外事件。",
            "人们议论着，猜测着，却没人知道完整答案。",
            "公园的警戒线外，记者和路人远远看着。",
            "每个人都想知道，昨天这里到底发生了什么。",
            "一条新闻背后，可能是一个家庭的难过。",
            "也可能只是误会，需要时间慢慢澄清。",
            "在真相到来之前，保持冷静比传言更重要。",
            "记者记录现场，等待官方的下一步消息。",
            "城市照常运转，但这件事留在了人们心里。",
            "我们习惯追问答案，却也要学会尊重事实。",
            "等风声过去，公园还会恢复安静。",
            "但这条头条提醒我们，生活从来不只是平静。"
        ]
    elif photo=="photo_06":
        beats += [
            "傍晚六点，一盏灯把小屋照得暖暖的。",
            "爸爸坐在沙发上，给女儿读一本故事书。",
            "妈妈在厨房里忙着晚饭，香味慢慢散开。",
            "儿子趴在地上玩玩具车，嘴里哼着歌。",
            "奶奶坐在窗边织毛衣，针线一上一下。",
            "没有人说什么特别的话，却都很安心。",
            "这就是家，平凡，但刚刚好。",
            "窗外的城市很吵，屋里的时间很慢。",
            "一个故事，一顿饭，把一天的累都收起来。",
            "孩子的笑声，让房间变得更亮。",
            "长大以后，人们最想念的常常是这样的晚上。",
            "灯光落在每个人脸上，像一层温柔的颜色。",
            "这一刻，整个世界都装在这间小屋里。"
        ]
    elif photo=="photo_07":
        beats += [
            "午夜十二点，办公室里只剩一盏台灯。",
            "一位老编辑还坐在桌前，看着最后一版。",
            "屏幕上的字很小，但他一个个认真检查。",
            "标题要不要改，照片要不要换，他反复想着。",
            "他知道，明天很多人会读到这份报纸。",
            "所以每一个细节，都不能轻易放过。",
            "窗外的街道已经安静，城市睡着了。",
            "但新闻的工作，还没有结束。",
            "他喝了一口热茶，继续修改最后一行。",
            "做了这么多年，他依然相信文字的分量。",
            "一份好报纸，不只是快，还要真实。",
            "他终于按下保存，长长地松了一口气。",
            "明天的头版，在这一刻安静地定稿了。"
        ]
    else:
        # generic fallback
        base = [summary[i:i+28] for i in range(0, min(len(summary), 280), 28)]
        while len(beats) < 15:
            beats.append(base[len(beats)-2] if len(beats)-2 < len(base) else "故事还在继续，生活也在继续。")

    beats = beats[:N_BEATS]
    return {"title": title, "beats": beats, "summary": summary, "tone": tone}


def render_card(photo: str, kind: str, textdir: Path, bg: Path, vo: Path | None,
                dst: Path, index: int, title: str, seconds: float) -> bool:
    if kind == "title":
        tf = textdir/"title.txt"; sf = textdir/"sub.txt"; nf=textdir/"num.txt"
        tf.write_text(title, encoding="utf-8")
        sf.write_text("来自“Video tasks”照片的故事 · 合成旁白", encoding="utf-8")
        nf.write_text(f"{index} / 7", encoding="utf-8")
        filters = [
            drawtext(tf, 46, "h*0.39"),
            "drawbox=x=(w-100)/2:y=h*0.465:w=100:h=4:color=0xC8A45C@0.9:t=fill",
            drawtext(sf, 24, "h*0.51", "0xD4DCE4"),
            f"drawtext=fontfile={FONT}:textfile='{nf}':fontcolor=white@0.55:fontsize=20:x=40:y=46",
        ]
        brightness = -0.32
    else:
        cf=textdir/"closing.txt"; bf=textdir/"brand.txt"
        cf.write_text("每个故事，都值得被看见。", encoding="utf-8")
        bf.write_text("一座城，一个早晨", encoding="utf-8")
        filters=[
            drawtext(cf, 42, "h*0.42"),
            "drawbox=x=(w-100)/2:y=h*0.495:w=100:h=4:color=0xC8A45C@0.9:t=fill",
            drawtext(bf, 24, "h*0.54", "0xD4DCE4", box=False),
        ]
        brightness = -0.40
    vf = f"scale=704:1280,boxblur=20:2,eq=brightness={brightness}:saturation=0.8," + ",".join(filters)
    cmd=["ffmpeg","-v","error","-y","-loop","1","-framerate","24","-t",f"{seconds:.3f}","-i",str(bg)]
    if vo and vo.exists():
        cmd += ["-i",str(vo),"-map","0:v","-map","1:a","-af","apad"]
    else:
        cmd += ["-f","lavfi","-t",f"{seconds:.3f}","-i","anullsrc=r=44100:cl=mono","-map","0:v","-map","1:a"]
    cmd += ["-vf",vf,"-t",f"{seconds:.3f}","-c:v","libx264","-preset","medium","-crf","20",
            "-pix_fmt","yuv420p","-r","24","-c:a","aac","-b:a","128k","-ar","44100","-ac","1",str(dst)]
    p=run(cmd); return p.returncode==0 and dst.exists()

def render_beat(photo: str, clip: Path, text: str, vo: Path, dst: Path, capfile: Path,
                direction: str, grade: str, chapter: str, i: int, n: int) -> bool:
    capfile.write_text(wrap(text), encoding="utf-8")
    chapfile = capfile.with_name(capfile.stem + "_ch.txt")
    chapfile.write_text(chapter, encoding="utf-8")
    # Ken Burns: zoom in/out + slight pan
    if direction == "in":
        z = "1.0+0.0012*on"; x = "iw/2-(iw/zoom/2)"; y = "ih/2-(ih/zoom/2)-20+0.15*on"
    elif direction == "out":
        z = "1.18-0.0012*on"; x = "iw/2-(iw/zoom/2)"; y = "ih/2-(ih/zoom/2)+20-0.15*on"
    elif direction == "left":
        z = "1.08"; x = "iw/2-(iw/zoom/2)-30+0.5*on"; y = "ih/2-(ih/zoom/2)"
    else:
        z = "1.08"; x = "iw/2-(iw/zoom/2)+30-0.5*on"; y = "ih/2-(ih/zoom/2)"
    prog = f"{i+1}/{n}"
    progfile = capfile.with_name(capfile.stem + "_p.txt")
    progfile.write_text(prog, encoding="utf-8")
    vf = (f"setpts={BEAT_SEC/3.375:.6f}*PTS,fps=24,scale=1056:1920:flags=lanczos,"
          f"zoompan=z='{z}':x='{x}':y='{y}':d=1:s=704x1280:fps=24,"
          f"{grade},unsharp=5:5:0.45:5:5:0,"
          + drawtext(capfile, 30, "h*0.74") + ","
          + f"drawtext=fontfile={FONT}:textfile='{chapfile}':fontcolor=0xE8D3A0:fontsize=22:"
            "box=1:boxcolor=black@0.35:boxborderw=10:x=36:y=44,"
          + f"drawtext=fontfile={FONT}:textfile='{progfile}':fontcolor=white@0.60:fontsize=20:"
            "x=w-tw-36:y=46")
    p = run(["ffmpeg","-v","error","-y","-i",str(clip),"-i",str(vo),
             "-vf",vf,"-map","0:v","-map","1:a","-af","apad","-t",f"{BEAT_SEC:.3f}",
             "-c:v","libx264","-preset","medium","-crf","20","-pix_fmt","yuv420p","-r","24",
             "-c:a","aac","-b:a","128k","-ar","44100","-ac","1",str(dst)])
    return p.returncode==0 and dst.exists() and abs(dur(dst)-BEAT_SEC) < 0.2


GRADES = {
 "photo_01":"eq=contrast=1.07:saturation=1.28:gamma=1.10:brightness=0.012",
 "photo_02":"eq=contrast=1.07:saturation=1.27:gamma=1.10:brightness=0.010",
 "photo_03":"eq=contrast=1.06:saturation=1.32:gamma=1.11:brightness=0.016",
 "photo_04":"eq=contrast=1.08:saturation=1.24:gamma=1.09:brightness=0.010",
 "photo_05":"eq=contrast=1.09:saturation=1.20:gamma=1.08:brightness=0.008",
 "photo_06":"eq=contrast=1.05:saturation=1.30:gamma=1.12:brightness=0.016",
 "photo_07":"eq=contrast=1.05:saturation=1.32:gamma=1.30:brightness=0.012",
}
CHAPTERS = ["开始","细节","现场","声音","人物","转折","回想","日常","等待","发现","理解","继续","尾声","余韵","结束"]

def build(photo: str, index: int, music: Path) -> Path | None:
    d = OUT/photo/"long_zh"
    (d/"text").mkdir(parents=True, exist_ok=True)
    script = build_script(photo)
    clip = OUT/photo/"clip_raw.mp4"
    bg1 = d/"bg1.png"; bg2 = d/"bg2.png"
    if not extract_frame(clip, 1.0, bg1) or not extract_frame(clip, 2.7, bg2):
        return None
    td = d/"text"
    segs=[]
    # title card
    t=d/"00_title.mp4"
    if not render_card(photo,"title",td,bg1,None,t,index,script["title"],TITLE_SEC): return None
    segs.append(t)
    # beats
    for i in range(N_BEATS):
        text = script["beats"][i]
        raw=d/f"vo_{i+1:02d}.wav"
        if not tts(text,raw):
            print("tts fail",photo,i,text,flush=True); return None
        vo=d/f"vo_{i+1:02d}_fit.wav"
        if not fit(raw,vo,BEAT_SEC-0.35):
            print("fit fail",photo,i,flush=True); return None
        seg=d/f"{i+1:02d}_beat.mp4"
        direction=("in","left","out","right")[i%4]
        cap=td/f"cap_{i+1:02d}.txt"
        if not render_beat(photo,clip,text,vo,seg,cap,direction,GRADES[photo],CHAPTERS[i],i,N_BEATS):
            print("beat fail",photo,i,flush=True); return None
        segs.append(seg)
    # end card with closing VO
    raw=d/"vo_end.wav"
    if not tts("每个故事，都有一张脸。关注，看下一集。",raw): return None
    vo=d/"vo_end_fit.wav"
    if not fit(raw,vo,END_SEC-0.7): return None
    e=d/"99_end.mp4"
    if not render_card(photo,"end",td,bg2,vo,e,index,script["title"],END_SEC): return None
    segs.append(e)
    lst=d/"concat.txt"
    lst.write_text("".join(f"file '{s}'\n" for s in segs), encoding="utf-8")
    base=d/"base.mp4"
    p=run(["ffmpeg","-v","error","-y","-f","concat","-safe","0","-i",str(lst),"-c","copy",str(base)])
    if p.returncode!=0: return None
    final = OUT/photo/"long_zh.mp4"
    vf=("vignette=PI/8,noise=alls=2:allf=t+u,"
        f"fade=t=in:st=0:d=0.6,fade=t=out:st={TOTAL-0.8:.2f}:d=0.8,format=yuv420p")
    af=("[1:a]volume=0.15,afade=t=in:st=0:d=1.5,"
        f"afade=t=out:st={TOTAL-3:.2f}:d=3[mus];"
        "[0:a][mus]amix=inputs=2:duration=first:normalize=0[a]")
    p=run(["ffmpeg","-v","error","-y","-i",str(base),"-i",str(music),
           "-filter_complex",f"[0:v]{vf}[v];{af}","-map","[v]","-map","[a]",
           "-t",f"{TOTAL:.3f}","-c:v","libx264","-preset","medium","-crf","20",
           "-pix_fmt","yuv420p","-r","24","-c:a","aac","-b:a","160k","-ar","44100","-ac","1",str(final)])
    if p.returncode!=0 or not final.exists(): return None
    return final

def main() -> int:
    music=OUT/"long_zh_music.wav"
    if not music.exists(): make_music(music,TOTAL+1)
    manifest={"film":"中文长片（每张照片一个故事）","language":"普通话","engine":"piper zh_CN-huayan-medium",
              "format":f"704x1280 24fps {TOTAL:.1f}s","cloud_used":False,"lip_sync":False,
              "synthetic_voice":True,"watermark":False,"photos":{}}
    ok=True
    for i in range(1,8):
        photo=f"photo_{i:02d}"
        script=build_script(photo)
        f=build(photo,i,music)
        manifest["photos"][photo]={"title":script["title"],"lines":script["beats"]+["每个故事，都有一张脸。关注，看下一集。"],
                                   "output":str(f) if f else None,"duration":round(dur(f),2) if f else None,"ok":f is not None}
        ok = ok and f is not None
        print(photo,"->",f,round(dur(f),2) if f else None,flush=True)
    manifest["ok"]=ok
    (OUT/"long_zh_summary.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return 0 if ok else 1

if __name__=="__main__":
    raise SystemExit(main())
