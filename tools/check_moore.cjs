'use strict';
// Moore (2002) Tables 4.1 and 4.2. ID, measured basal diameter (cm),
// side-to-side frequency (Hz). 1-36 has no reported measurement.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
for(const path of ['src/snow/tree-modes.js','labs/weather3d/rain-pines.js'])
  vm.runInThisContext(fs.readFileSync(__dirname+'/../'+path,'utf8'));
const data=[
['1-2',4,1.711],['1-3',3.3,1.816],['1-14',3.2,.757],['1-16',2.8,.943],
['1-20',2.6,2.302],['1-21',2.5,.563],['1-26',2.6,.580],['1-31',3.1,.666],
['1-34',2.5,.580],['1-41',2.8,.798],
['2-11',2.6,1.126],['2-21',4.4,.662],['2-35',2.7,.497],['2-42',4.4,.563],
['2-43',3,.480],['2-49',3.7,.580],['2-51',4,.596],['2-63',3.2,.646],
['2-66',3.7,.745],['2-67',2.8,.729],['2-68',3,.613]];
const shoots=rainPines(true,true).shoots;
const selected=shoots.filter(s=>s.beam);
const model=treeModes(pineRoots,shoots,true);
// Cutting the dynamic coupling at the attachment emulates the laboratory clamp.
for(const t of model.trees)for(const c of t.children)c.a=0;
const q=new Float32Array(400),air=new Float32Array(400);
for(const b of selected)q[b.id*4]=.01;
const times=selected.map(()=>[]);
for(let n=0;n<450;n++){
  const prev=q.slice();
  model.step(q,air);
  selected.forEach((b,i)=>{
    const j=b.id*4;
    if(prev[j]>0&&q[j]<=0)times[i].push((n+prev[j]/(prev[j]-q[j]))/30);
  });
}
const rows=data.map(([id,d,obs])=>{
  const i=selected.reduce((k,b,j)=>Math.abs(200*b.radius-d)<Math.abs(200*selected[k].radius-d)?j:k,0);
  const b=selected[i],t=times[i];
  assert(t.length>=3);
  const sim=2/(t[2]-t[0]);
  return {id,d,obs,branch:b.id,modelD:b.radius*200,length:b.length,sim,error:sim-obs};
});
const mean=values=>values.reduce((a,b)=>a+b,0)/values.length;
for(const key of ['1','2','']){
  const subset=rows.filter(r=>r.id.startsWith(key));
  console.log(key||'combined',subset.length,new Set(subset.map(r=>r.branch)).size,
    mean(subset.map(r=>r.obs)),mean(subset.map(r=>r.sim)),mean(subset.map(r=>Math.abs(r.error))),
    Math.sqrt(mean(subset.map(r=>r.error*r.error))));
}
if(process.argv[2])fs.writeFileSync(process.argv[2],JSON.stringify(rows,null,2));
