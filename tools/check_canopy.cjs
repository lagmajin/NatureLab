'use strict';
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
vm.runInThisContext(fs.readFileSync(__dirname+'/../src/snow/canopy.js','utf8'));
const shoot={start:[0,2,0],end:[2,2,0],radius:.05,id:1,tree:0,y:2,f:0,g:1};
function trial(tempC,wetness,speed,load){
  let seed=73,kg=0;
  const random=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296);
  const c=createCanopySnow([shoot],0,{tempC,wetness});
  const step=i=>c.update(1/30,i/30,new Float32Array(8),(x,y,z,w)=>w.splice(0,3,speed,0,0),
    (pos,m)=>kg+=m,random);
  if(load)c.limbs[0].kg=load;
  else{
    step(0);
    for(let j=0;j<10000;j++)c.intercept({x:.5,y:-1.9,z:0,kg:.00016},.5,2.1,0,random);
  }
  for(let i=1;i<=600;i++)step(i);
  const b=c.budget();
  assert(Math.abs(b.branchKg+kg-(load||b.captured))<1e-9);
  console.log({tempC,wetness,speed,captured:b.captured,shed:kg,sag:c.limbs[0].sag});
  return {...b,sag:c.limbs[0].sag};
}
const ref=trial(0,1,.8,4);
assert(ref.sag>=.75&&ref.sag<=.80&&ref.shed===0);
const dry=trial(-6,0,0),warm=trial(0,0,0),wet=trial(0,.8,0);
assert(dry.captured<warm.captured&&warm.captured<wet.captured);
assert(trial(-3,.1,6).shed>0);
assert(trial(2,.8,0).shed>0);
