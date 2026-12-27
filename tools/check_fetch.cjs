'use strict';
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
for(const path of ['flight','transport','drift-probe'])
  vm.runInThisContext(fs.readFileSync(__dirname+'/../src/snow/'+path+'.js','utf8'));
// Same 16 m sampling window in all tests. Side = -1 feeds positive winds.
function run(speed,fetch,rebound,mixing,side=-1,wetness=0){
  const cfg={width:128,height:12,x0:0,z0:0,dx:.125,count:0,wetness,powder:true,
    rebound,mixing,terrain:new Float32Array(128*12)};
  const model=snowFetch(cfg,fetch,side),probe=driftProbe(cfg);
  function wind(x,y,z,v){
    v[0]=-side*speed*Math.log(Math.max(1,(y-.085)/.002))/Math.log(.5/.002);v[1]=v[2]=0;
  }
  for(let i=-180;i<240;i++){
    model.step(1/30,i/30,wind);
    if(i>=0)probe.sample(model);
    const b=model.budget();
    assert(Math.abs(b.residualKg)<1e-6);
    if(fetch)assert(b.transferError===0&&Math.abs(b.forestResidualKg)<1e-6&&Math.abs(b.fetchResidualKg)<1e-6);
  }
  const {profile,residual}=probe.report(),b=model.budget();
  if(!rebound)assert.equal(b.bounces,0);
  if(!fetch||speed===0)assert.equal(b.incoming,0);
  if(speed>=10&&fetch)assert(b.incoming>0);
  if(speed>=10&&rebound)assert(b.bounces>0);
  console.log([speed,fetch,+rebound,+mixing,side,wetness,profile[0].gM3,profile[4].gM3,profile[4].range2m,b.incoming,b.bounces,residual].join(','));
}
for(const speed of [6,10,14]){
  run(speed,0,false,false);
  run(speed,48,false,false);
  run(speed,48,true,false);
  run(speed,48,true,true);
}
run(0,48,true,true);
run(10,48,true,true,1,.7);
