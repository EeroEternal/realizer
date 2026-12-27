"""Build an anonymous local viewing bundle and tally independent human preferences."""

import argparse
import json
import re
import shutil
import statistics
from collections import defaultdict
from pathlib import Path

GROUPS = ("A_default", "B_fixed_rule", "C_llm_autonomous")
HOLDOUT = {"harbor_ferry", "alley_umbrella"}


def trials(key):
    groups = defaultdict(dict)
    seen = set()
    for row in json.loads(key.read_text()):
        clip = row["blind_id"]
        if not re.fullmatch(r"BLIND_[0-9]+", clip) or clip in seen:
            raise ValueError("invalid or duplicate blind id")
        seen.add(clip)
        trial = groups[row["scene_id"], row["seed"]]
        if row["group"] in trial:
            raise ValueError("duplicate strategy")
        trial[row["group"]] = clip
    if not groups or any(set(t) != set(GROUPS) for t in groups.values()):
        raise ValueError("incomplete comparison")
    return groups


def build(key, source, out):
    groups = trials(key)
    rows = [sorted(t.values()) for t in groups.values()]
    out.mkdir(parents=True, exist_ok=False)
    for row in rows:
        for clip in row:
            name = clip + ".mp4"
            shutil.copyfile(source / name, out / name)
    (out / "index.html").write_text(
        PAGE.replace("__TRIALS__", json.dumps(rows)), encoding="utf-8"
    )


def summarize(key, files):
    groups = trials(key)
    clips = {c for t in groups.values() for c in t.values()}
    people = set()
    data = defaultdict(list)
    for file in files:
        submission = json.loads(file.read_text())
        reviewer = submission["reviewer"]
        scores = submission["scores"]
        if (
            not isinstance(reviewer, str)
            or not reviewer.strip()
            or reviewer.strip().casefold() in people
        ):
            raise ValueError("missing or repeated reviewer")
        people.add(reviewer.strip().casefold())
        if set(scores) != clips or any(
            type(v) != int or not 1 <= v <= 5 for v in scores.values()
        ):
            raise ValueError("expected one 1-5 rating per clip")
        for (scene, _), trial in groups.items():
            data["holdout" if scene in HOLDOUT else "main"].append(
                [scores[trial[g]] for g in GROUPS]
            )
    result = {"reviewers": len(people)}
    for split, rows in data.items():
        delta = [c - b for a, b, c in rows]
        result[split] = {
            "pairs": len(rows),
            "means": dict(zip(GROUPS, map(statistics.mean, zip(*rows)))),
            "C_over_B": sum(d > 0 for d in delta),
            "ties": delta.count(0),
            "B_over_C": sum(d < 0 for d in delta),
        }
    return result


PAGE = """<!doctype html><html lang="zh"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Realizer · 镜头盲评</title>
<style>
body{background:#101318;color:#eee;font:16px system-ui;margin:5vw auto;width:94%}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr));gap:16px}
article{background:#1c222b;border-radius:14px;padding:12px}video{width:100%;aspect-ratio:16/9;background:black}
button,input,select{font:inherit;color:inherit;background:#252e39;border:1px solid #506580;padding:10px;border-radius:8px;margin:6px}
button{cursor:pointer}button:disabled{opacity:.45}p{color:#bbc7d8}#save{background:#1755ab}
</style><h1>镜头盲评 <span id="count"></span></h1>
<p>请观察动作节奏、人物一致性和画面闪烁，分别给出整体评分。1 分最差，5 分最好，可同分。视频静音播放，进度保留在本机。每人使用不同代号。</p>
<label>评审代号<input id="person" maxlength="50"></label><button id="start">开始或继续</button>
<section hidden><main></main><button id="prev">上一组</button><button id="play">从头一起播放</button><button id="next">下一组</button><button id="save">导出评分</button><span id="done"></span></section>
<script>
const rows=__TRIALS__, $=s=>document.querySelector(s)
let state,key
function shuffle(a){a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(Math.random()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
function persist(){
 try{localStorage.setItem(key,JSON.stringify(state))}catch{alert('无法保存进度，请在关闭前导出评分')}
 const n=Object.keys(state.scores).length
 $('#done').textContent=n+' / '+rows.length*3+' 已评分'
 $('#save').disabled=n!==rows.length*3
}
function render(){
 const i=state.i
 $('#count').textContent=(i+1)+' / '+rows.length
 $('#prev').disabled=i===0
 $('#next').disabled=i===rows.length-1
 $('main').replaceChildren()
 for(const id of state.order[i]){
 const card=document.createElement('article')
 card.innerHTML='<video controls muted playsinline preload="auto"></video><label>整体评分<select><option value="">待评</option>'+[1,2,3,4,5].map(v=>'<option>'+v+'</option>').join('')+'</select></label>'
 card.querySelector('video').src=id+'.mp4'
 const sel=card.querySelector('select')
 sel.value=state.scores[id]||''
 sel.onchange=()=>{if(sel.value)state.scores[id]=Number(sel.value);else delete state.scores[id];persist()}
 $('main').append(card)
 }
 persist()
}
$('#start').onclick=()=>{
 const reviewer=$('#person').value.trim()
 if(!reviewer)return alert('请输入代号')
 key=location.pathname+JSON.stringify(rows)+reviewer
 state=null
 try{state=JSON.parse(localStorage.getItem(key))}catch{}
 state=state||{reviewer,order:shuffle(rows).map(shuffle),i:0,scores:{}}
 $('section').hidden=false
 render()
}
$('#prev').onclick=()=>{state.i--;render()}
$('#next').onclick=()=>{state.i++;render()}
$('#play').onclick=()=>{for(const video of document.querySelectorAll('video')){video.currentTime=0;video.play()}}
$('#save').onclick=()=>{
 const a=document.createElement('a')
 a.download='ratings-'+state.reviewer+'.json'
 a.href=URL.createObjectURL(new Blob([JSON.stringify({reviewer:state.reviewer,scores:state.scores})],{type:'application/json'}))
 a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)
}
</script></html>"""


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="cmd", required=True)
    view = commands.add_parser("build")
    for arg in ("key", "source", "out"):
        view.add_argument(arg, type=Path)
    tally = commands.add_parser("summarize")
    tally.add_argument("key", type=Path)
    tally.add_argument("files", type=Path, nargs="+")
    args = cli.parse_args()
    if args.cmd == "build":
        build(args.key, args.source, args.out)
    else:
        print(json.dumps(summarize(args.key, args.files), indent=2))


if __name__ == "__main__":
    main()
