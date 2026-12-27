'use strict';
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
for(const name of ['canopy','flight','transport'])
  vm.runInThisContext(fs.readFileSync(__dirname+'/../src/snow/'+name+'.js','utf8'));
// Spatz and Theckes (2013) Fig 3. Approx. direct observations only, not diamonds.
// https://yakari.polytechnique.fr/Django-pub/documents/spatz2013rp-1pp.pdf#page=3
const obs=[[.945,.909],[.960,.769],[1.010,.724],[1.310,.719],[1.360,.701],[1.470,.649]];
const branch=L=>({start:[0,2,2],end:[L,2,2],radius:.05,id:1,tree:0,y:2,f:0,g:1});
const pose=new Float32Array(8),calm=(x,y,z,w)=>w.fill(0);
function measured(L,hz){
  const canopy=createCanopySnow([branch(L)],0),b=canopy.limbs[0];
  b.sag=.01;
  const times=[];
  for(let n=0;n<5*hz;n++){
    const a=b.sag;
    canopy.update(1/hz,n/hz,pose,calm,()=>{},()=>.5);
    if(a>0&&b.sag<=0)times.push((n+a/(a-b.sag))/hz);
  }
  assert(times.length>2);
  return (times.length-1)/(times.at(-1)-times[0]);
}
for(const hz of [30,240]){
  const rows=obs.map(([L,ref])=>({L,ref,sim:measured(L,hz)}));
  console.log(hz,rows.map(r=>r.sim.toFixed(3)),'MAE',rows.reduce((a,r)=>a+Math.abs(r.sim-r.ref),0)/rows.length);
}
for(const tempC of [-2,0,1.5]){
  const canopy=createCanopySnow([branch(1.5)],.45,{tempC,wetness:.7});
  const m=snowTransport({terrain:new Float32Array(1024),width:32,height:32,dx:.125,x0:-2,z0:0,count:0,canopy});
  for(let i=0;i<300;i++){
    m.step(1/30,i/30,calm,pose);
    const b=m.budget();
    assert(Math.abs(b.residualKg)<1e-8&&Math.abs(b.phaseResidualKg)<1e-11);
    assert(Math.abs(b.initialBranchKg+b.captured-b.branchKg-b.melted-b.shed)<1e-10);
  }
  const b=m.budget();
  assert(tempC>0?b.drips>0&&b.waterKg>0:b.melted===0);
}
