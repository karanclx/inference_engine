"""Offline interactive view, with no prompts, generated tokens or external assets."""

import json


def render(report, summary):
    meta = {k: report[k] for k in ("device", "dtype", "layers", "every", "skip")}
    meta["workloads"] = {}
    for phase in summary:
        rows = [s for s in report["samples"] if s["phase"] == phase]
        fields = {}
        for key in ("batch", "width", "max_context_before", "kv_reserved_bytes", "allocated_bytes"):
            values = [s[key] for s in rows if s.get(key) is not None]
            if values:
                fields[key] = [min(values), max(values)]
        meta["workloads"][phase] = fields
    data = json.dumps([meta, summary], allow_nan=False).replace("<", "\\u003c")
    return TEMPLATE.replace("__CAPTURE__", data)


TEMPLATE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Layer profile</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:36px 5%;max-width:1160px;color:#182f40;
font:15px/1.5 system-ui;background:#f6f8fa}h1{letter-spacing:-1px;margin:4px 0;font-size:34px}
h2{font-size:18px;margin:0 0 12px}small,p{color:#456073}header,nav,.stats,.legend,.row{display:flex;
align-items:center;gap:12px}header{justify-content:space-between}nav,header,.legend,.stats{flex-wrap:wrap}
section,select,.stats div{background:white;border:1px solid #dbe3e8;border-radius:10px;padding:18px}
section,.stats{margin:20px 0}select{font:inherit;padding:7px;color:inherit}b{display:block;font-size:22px}
.stats div{flex:1;min-width:132px}.row{margin:5px 0;font-variant-numeric:tabular-nums}
.track{display:flex;background:#edf2f6;height:17px;flex:1;border-radius:3px;overflow:hidden}
.label{width:65px}.value{width:80px;text-align:right}.legend{font-size:13px;margin:16px 0}
i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:5px}
#parts .label{width:120px}#bars .row:hover{background:#eef5ff}code{color:#126258}
</style>
<header><div><small>NATIVE INFERENCE / PERFORMANCE</small><h1>Layer profile</h1>
<div id="meta"></div></div><nav><select aria-label="Phase" id="phase"></select>
<select aria-label="Clock" id="clock"></select></nav></header>
<main id="body"><p id="work"></p><div class="stats" id="stats"></div>
<section><h2>Time by operation</h2><div id="parts"></div></section>
<section><h2>Transformer blocks</h2><div id="legend" class="legend"></div><div id="bars"></div></section>
<p>Bars show mean milliseconds per sampled forward. Hover over a segment for its duration.
The head includes final normalization. Attention includes output projection and fused KV reads.
Device intervals may include gaps waiting for host work. Host and device clocks overlap.
Small samples give unreliable tail estimates.</p></main>
<script>
const [meta,summary]=__CAPTURE__, el=id=>document.getElementById(id);
const colors={setup:'#596a82',input_norm:'#99700a',qkv_rope:'#2865bb',kv_update:'#cf6447',
attention:'#007f78',residual_norm:'#bf8c32',mlp_residual:'#6850ac',gate_up:'#7751a6',swiglu:'#b04881',
gate_swiglu:'#8455b8',down_residual:'#4a478e',output_head:'#34566b',
cache_commit:'#a54e70',transfer_wait:'#6c7e51'};
const name=k=>k.replaceAll('_',' '),sum=d=>Object.values(d).reduce((a,b)=>a+b,0);
el('meta').textContent=[meta.device,meta.dtype,meta.layers+' layers','stride '+meta.every,'skip '+meta.skip].join(' · ');
const phase=el('phase'), clock=el('clock');
for(const k of Object.keys(summary))phase.add(new Option(k,k));
function bar(label,d,max){
 const segments=Object.entries(d).map(([k,v])=>`<span title="${name(k)} · ${v.toFixed(4)} ms"
 style="width:${100*v/(max||1)}%;background:${colors[k]}"></span>`).join('');
 return `<div class="row"><span class="label">${label}</span><div class="track">${segments}</div>
 <span class="value">${sum(d).toFixed(3)}</span></div>`;
}
function draw(){
 const d=summary[phase.value][clock.value], w=meta.workloads[phase.value];
 const range=(key,unit=1)=>[...new Set(w[key].map(v=>unit===1?v:(v/unit).toFixed(1)))].join('–');
 const context=['Batch '+range('batch'),'Input width '+range('width'),'Longest prior context '+range('max_context_before')];
 if(w.kv_reserved_bytes)context.push('KV reserved '+range('kv_reserved_bytes',1048576)+' MiB');
 if(w.allocated_bytes)context.push('Device allocation at step end '+range('allocated_bytes',1048576)+' MiB');
 el('work').textContent=context.join(' · ');
 el('stats').innerHTML=[['Samples',d.count],['Mean · ms',d.mean.toFixed(2)],
 ['Median · ms',d.median.toFixed(2)],['p95 · ms',d.p95.toFixed(2)]].map(([k,v])=>
 `<div><small>${k}</small><b>${v}</b></div>`).join('');
 const parts=Object.entries(d.components).sort((a,b)=>b[1]-a[1]);
 el('parts').innerHTML=parts.map(([k,v])=>bar(name(k),{[k]:v},parts[0][1])).join('');
 const keys=new Set(d.layers.flatMap(o=>Object.keys(o)));
 el('legend').innerHTML=[...keys].map(k=>`<span><i style="background:${colors[k]}"></i>${name(k)}</span>`).join('');
 const max=Math.max(...d.layers.map(sum));
 el('bars').innerHTML=d.layers.map((o,i)=>bar('L'+i,o,max)).join('');
}
if(phase.length){
 for(const k of Object.keys(summary[phase.value]).reverse())clock.add(new Option(k==='host_ms'?'Host':'Device',k));
 phase.onchange=clock.onchange=draw;draw();
}else{el('body').textContent='No sampled forwards. Check the skip count and workload.'}
</script></html>"""
