'use strict';
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
for(const path of ['flight','transport','drift-probe'])
  vm.runInThisContext(fs.readFileSync(__dirname+'/../src/snow/'+path+'.js','utf8'));
// Sensitivity to finite fetch, not a reconstruction of the Antarctic storm.
// Speeds prescribed at 0.5 m. Log profile and no resolved vertical velocity.
for(const length of [16,64])for(const speed of [6,10,14]){
  const cfg={width:8*length,height:12,x0:0,z0:0,dx:.125,count:0,wetness:0,terrain:new Float32Array(8*length*12)};
  const m=snowTransport(cfg),probe=driftProbe(cfg);
  function wind(x,y,z,v){
    v[0]=speed*Math.log(Math.max(1,(y-.085)/.002))/Math.log(.5/.002);v[1]=v[2]=0;
  }
  for(let i=-180;i<240;i++){
    m.step(1/30,i/30,wind);
    if(i>=0)probe.sample(m);
  }
  const {profile,residual}=probe.report();
  assert(residual<1e-6);
  console.log(length,speed,profile[0].gM3,profile[4].gM3,profile[4].range2m,residual);
}
