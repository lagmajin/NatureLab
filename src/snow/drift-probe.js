'use strict';
// Height over local snowpack. Include only surface-origin grains.
// Accumulate extinction first, never average ranges or replace clear air by zero.
function driftProbe({width,height,dx,x0,z0}){
  const bounds=[[0,.1],[.1,.2],[.2,.3],[.4,.6],[.9,1.1],[1.4,1.6],[1.9,2.1]];
  const bins=bounds.map(([lo,hi])=>({lo,hi,kg:0,cross:0,frames:0}));
  let count=0,residual=0;
  function sample(model){
    count++;
    for(const p of model.particles){
      if(!p.grain)continue;
      const cell=Math.floor((p.x-x0)/dx)+width*Math.floor((p.z-z0)/dx);
      const z=-p.y-model.ground(cell);
      for(const b of bins)if(z>=b.lo&&z<b.hi){
        b.kg+=p.kg;b.cross+=3*p.kg/(917*p.grain);
        if(b.last!==count){b.frames++;b.last=count;}
        break;
      }
    }
    residual=Math.max(residual,Math.abs(model.budget().residualKg));
  }
  function report(){
    return {count,residual,profile:bins.map(b=>{
      const volume=width*height*dx*dx*(b.hi-b.lo)*count;
      const beta=b.cross/volume;
      return {height:(b.lo+b.hi)/2,gM3:b.kg*1000/volume,beta,
        range2m:beta?-Math.log(.02)/beta:null,occupied:b.frames};
    })};
  }
  return {sample,report};
}
