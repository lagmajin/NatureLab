'use strict';
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
for(const name of ['flight','transport'])
  vm.runInThisContext(fs.readFileSync(__dirname+'/../src/snow/'+name+'.js','utf8'));

// A linear field must be recovered exactly away from MAC grid edges.
const data=new Float32Array(4*4*4*4);
for(let i=0;i<64;i++){
  data[4*i]=i%4;data[4*i+1]=(i>>2)%4;data[4*i+2]=i>>4;
}
const v=[];
snowWindSampler({dims:[4,4,4],spacing:[1,1,1],origin:[0,0,0]},data)(1.2,1.7,2.25,v);
assert.deepEqual(v,[1.2,1.7,2.25]);
function trial(speed,count=0,baseDepth=.08){
  const model=snowTransport({terrain:new Float32Array(64*32),width:64,height:32,
    dx:.125,x0:-4,z0:0,top:3,count,baseDepth});
  for(let k=0;k<240;k++){
    model.step(1/30,k/30,(x,y,z,w)=>{
      w[0]=k<90&&x<0?speed:0;w[1]=0;w[2]=0;
    });
    assert(Math.abs(model.budget().residualKg)<1e-7);
  }
  return model.budget();
}
assert.equal(trial(2).lift,0);
assert.equal(trial(9,0,0).lift,0);
assert(trial(0,300).settled>0);
const gust=trial(8);
assert.deepEqual(gust,trial(8));
assert(gust.lift>0&&gust.returned>0&&gust.gainMM>0&&gust.lossMM<0&&gust.lossMM>=-80);
console.log(gust);
