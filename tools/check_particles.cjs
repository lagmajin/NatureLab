const assert=require('node:assert/strict');
const vm=require('node:vm');
const fs=require('node:fs');
vm.runInThisContext(fs.readFileSync(__dirname+'/../src/snow/flight.js','utf8'));
vm.runInThisContext(fs.readFileSync(__dirname+'/../src/studio/particles.js','utf8'));
const still={x:0,y:0,z:0,vx:0,vy:0,vz:0};
advanceParticle(still,.01,0,8,0,0,0,0,5,false);
assert(still.vy>.097 && still.vy<.099);
advanceParticle(still,30,0,8,0,0,0,0,5,false);
assert(Math.abs(still.vy-8)<1e-10);
function crosswind(fall){
  const p={x:0,y:0,z:0,vx:0,vy:fall,vz:0};
  advanceParticle(p,.1,0,fall,3,0,0,0,5,false);
  return p.vx;
}
assert(crosswind(1)>crosswind(8));
for(const snow of [false,true]){
  const get=(id,time,wind)=>simulateParticle(id,-.47,time,1.2,snow?.8:6,wind,1,.6,1.3,4,snow);
  const times=[2,.02,.25,.251,1,4,3,3.555,0];
  for(const [i,time] of times.entries()){
    const current=get(0,time,2);
    assert.deepEqual(current,get(i+1,time,2));
    get(0,time,-1);
    assert.deepEqual(current,get(0,time,2));
    assert(Object.values(current).every(Number.isFinite));
  }
}
console.log('Gravity, terminal speed, wind response, seek and invalidation passed');

// At equal nominal fall speed, projected area changes vertical drag.
function tilted(pitch){
  const p={x:0,y:0,z:0,vx:0,vy:1,vz:0,pitch,spin:0,flatness:.9};
  stepSnowflake(p,1/120,0,1,0,0,0,0);
  return p;
}
assert(tilted(.8).vy>tilted(0).vy);
assert(tilted(.8).vx>0 && tilted(-.8).vx<0);
const light=tilted(0);
stepSnowflake(light,1/120,0,1,0,3,0,0);
assert(light.vx>0 && light.vx<3 && light.spin>0);
console.log('Snow tilt, lateral drift and gust lag passed');
