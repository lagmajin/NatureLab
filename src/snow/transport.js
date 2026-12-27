'use strict';

// Staggered velocity samples inside the MAC grid, with clamped edges.
function snowWindSampler({dims,spacing,origin},data){
  const [nx,ny,nz]=dims;
  const clamp=(x,n)=>Math.max(0,Math.min(n-1.00001,x));
  function face(x,y,z,k){
    x=clamp(x,nx);y=clamp(y,ny);z=clamp(z,nz);
    const i=x|0,j=y|0,l=z|0,a=4*(i+nx*(j+ny*l))+k,b=4*nx,c=b*ny;
    x-=i;y-=j;z-=l;
    const row=r=>data[r]+x*(data[r+4]-data[r]);
    return (1-z)*((1-y)*row(a)+y*row(a+b))+z*((1-y)*row(a+c)+y*row(a+b+c));
  }
  return (x,y,z,v)=>{
    x=(x-origin[0])/spacing[0];y=(y-origin[1])/spacing[1];z=(z-origin[2])/spacing[2];
    v[0]=face(x,y-.5,z-.5,0);v[1]=face(x-.5,y,z-.5,1);v[2]=face(x-.5,y-.5,z,2);
  };
}

// Surface mass in kg. A parcel represents a group of flakes. Positive
// world Y is up, whereas stepSnowflake uses positive Y down.
function snowTransport({terrain,width,height,dx,x0,z0,top=9,seed=721,count=17000,
  density=115,baseDepth=.085,threshold=.23,roughness=.002,erosion=.22,parcelKg=.00016,
  powder=true,wetness=0,canopy=null,rebound=false,mixing=false,chunkKg=.0002,exportGrain=null,blocked=()=>false}){
  const rand=()=>((seed=Math.imul(1664525,seed)+1013904223>>>0)/4294967296);
  const start=threshold+(powder ? .33*wetness:0);
  const area=dx*dx,pack=Float64Array.from(terrain,()=>baseDepth*density*area);
  const particles=[],v=[0,0,0],sizeX=width*dx,sizeZ=height*dx;
  const drops=[],liquid=new Float64Array(pack.length);
  let incoming=0,bounces=0,reboundKg=0,exported=0;
  function admit(p){
    if(!p.grain||p.x<x0||p.x>=x0+sizeX||p.z<z0||p.z>=z0+sizeZ)return false;
    particles.push(p);input+=p.kg;incoming+=p.kg;return true;
  }
  let liquidOut=0,fineLift=0;
  let input=0,out=0,lift=0,settled=0,returned=0,peak=0,activity=0;
  const ground=i=>terrain[i]+pack[i]/(density*area);
  function spawn(x,y,z,kg,drift){
    const d=rand(),fall=drift?.28+.42*d:.46+.84*d;
    particles.push({x,y:-y,z,vx:0,vy:drift?-(.45+1.5*rand()):fall,vz:0,phase:rand()*6.283,
      fall,radius:drift?.001+.0018*d:.0013+.004*d*d,kg,drift});
  }
  function feed(initial){
    const x=x0+rand()*sizeX,z=z0+rand()*sizeZ;
    spawn(x,initial?.25+rand()*(top-.25):top,z,parcelKg,false);
    if(!initial)input+=parcelKg;
  }
  for(let i=0;i<count;i++)feed(true);
  const initial=pack.length*baseDepth*density*area+count*parcelKg+(canopy?.initial||0);
  function step(dt,t,wind,pose){
    canopy?.update(dt,t,pose,wind,([x,y,z],kg,vx,vz)=>{
      spawn(x,y-.056,z,kg,true);
      const p=particles[particles.length-1];
      p.vx=vx+rand()-.5;p.vz=vz+rand()-.5;p.vy=.18+rand();
      p.freeUntil=t+.19;p.radius=.003+.006*rand();p.fall=.6+rand()*.85;
    },rand,([x,y,z],kg,vx,vz)=>{
      drops.push({x,y:-y,z,vx,vy:0,vz,kg,liquid:true,radius:Math.cbrt(3*kg/(4000*Math.PI))});
    });
    for(let j=drops.length-1;j>=0;j--){
      const p=drops[j];
      wind(p.x,-p.y,p.z,v);
      const sx=v[0]-p.vx,sy=-v[1]-p.vy,sz=v[2]-p.vz;
      const drag=.375*1.225*.6*Math.hypot(sx,sy,sz)*dt/(1000*p.radius);
      const f=drag/(1+drag);
      p.vx+=f*sx;p.vy+=f*sy+9.81*dt;p.vz+=f*sz;
      p.x+=p.vx*dt;p.y+=p.vy*dt;p.z+=p.vz*dt;
      const x=Math.floor((p.x-x0)/dx),z=Math.floor((p.z-z0)/dx),i=x+width*z;
      if(x<0||z<0||x>=width||z>=height||-p.y>top+.1)liquidOut+=p.kg;
      else if(-p.y<=ground(i))liquid[i]+=p.kg;
      else continue;
      drops.splice(j,1);
    }
    let airborne=0;
    for(let j=particles.length-1;j>=0;j--){
      const p=particles[j];
      wind(p.x,-p.y,p.z,v);
      const oldX=p.x,oldZ=p.z,oldY=-p.y;
      if(p.grain){
        // Relative slip relaxation. Decaying correlated vertical turbulence
        // represents unresolved eddies. Gravity sets terminal slip.
        const oldCell=Math.floor((oldX-x0)/dx)+width*Math.floor((oldZ-z0)/dx);
        const alt=Math.max(.01,oldY-ground(oldCell));
        const u=.4*Math.hypot(v[0],v[2])/Math.log(.5/roughness);
        // Correlated fluctuations: sigma^2 T ~ kappa u* z, plus gradient drift.
        const layer=Math.min(2,alt+.045);
        const T=mixing?Math.min(.7,.4*layer/(1.18**2*Math.max(.03,u))):.095;
        const decay=Math.exp(-dt/T);
        const drift=mixing&&layer<2&&T<.7 ? .4*u:0;
        p.eddy=decay*p.eddy+Math.sqrt(1-decay*decay)*u*1.18*(rand()-.5)*Math.sqrt(12);
        const tau=p.fall/9.81,g=-Math.expm1(-dt/tau);
        const x=v[0],y=p.fall-v[1]-p.eddy-drift,z=v[2];
        p.x+=x*dt-(x-p.vx)*tau*g;p.y+=y*dt-(y-p.vy)*tau*g;p.z+=z*dt-(z-p.vz)*tau*g;
        p.vx+=(x-p.vx)*g;p.vy+=(y-p.vy)*g;p.vz+=(z-p.vz)*g;
      }else stepSnowflake(p,dt,t,p.fall,p.phase,v[0],-v[1],v[2]);
      if(blocked(p.x,-p.y,p.z)){p.x=oldX;p.z=oldZ;p.vx*=-.18;p.vz*=-.18;}
      const x=Math.floor((p.x-x0)/dx),z=Math.floor((p.z-z0)/dx);
      const i=x+width*z;
      if(x<0||x>=width||z<0||z>=height||-p.y>top+.1){
        out+=p.kg;
        if(p.grain&&exportGrain&&exportGrain(p))exported+=p.kg;
        // Replenish the upwind boundary with a fresh cohort.
        if(!p.drift){
          input+=p.kg;
          const sx=x<0?x0+sizeX-.001:x>=width?x0+.001:x0+rand()*sizeX;
          const sz=z<0?z0+sizeZ-.001:z>=height?z0+.001:z0+rand()*sizeZ;
          spawn(sx,.26+rand()*(top-.26),sz,p.kg,false);
        }
      }else if(canopy&&t>=(p.freeUntil??-Infinity)&&canopy.intercept(p,oldX,oldY,oldZ,rand)){
        if(!p.drift)feed(false);
      }else if(-p.y<=ground(i)){
        if(rebound&&p.grain&&p.vy>0){
          const speed=Math.hypot(p.vx,p.vy,p.vz);
          // Redirect part of the incident energy without duplicating mass.
          if(speed>.65&&rand()<(1-.82*wetness)*.78*(-Math.expm1(-speed/2))){
            const retain=(.34+.34*rand())*(1-.4*wetness);
            const angle=.16+.45*rand(),horizontal=Math.hypot(p.vx,p.vz);
            const gain=speed*retain*Math.cos(angle)/Math.max(1e-6,horizontal);
            p.vx*=gain;p.vz*=gain;p.vy=-speed*retain*Math.sin(angle);
            p.y=-ground(i)-p.radius;p.eddy*=.3;
            bounces++;reboundKg+=p.kg;airborne++;continue;
          }
        }
        pack[i]+=p.kg;settled+=p.kg;
        if(p.drift)returned+=p.kg;else feed(false);
      }else{if(p.drift)airborne++;continue;}
      const last=particles.pop();if(j<particles.length)particles[j]=last;
    }
    // Log profile at 0.5 m is an effective shear proxy in a canopy.
    const shear=.4/Math.log(.5/roughness),chunk=powder ? chunkKg:.0016;
    for(let i=0;i<pack.length;i++){
      const x=x0+(i%width+.5)*dx,z=z0+(Math.floor(i/width)+.5)*dx;
      wind(x,ground(i)+.5,z,v);
      const u=shear*Math.sqrt(v[0]*v[0]+v[2]*v[2]);
      if(u<=start||!pack[i]||blocked(x,ground(i),z))continue;
      const target=erosion*(u*u-start*start)*dt*area;
      const n=Math.floor(target/chunk+rand());
      for(let k=0;k<n&&pack[i]>0;k++){
        const kg=Math.min(chunk,pack[i]);
        pack[i]-=kg;lift+=kg;
        spawn(x+(rand()-.5)*dx,ground(i)+.014,z+(rand()-.5)*dx,kg,true);
        const p=particles[particles.length-1];p.vx=v[0]*.48;p.vz=v[2]*.48;
        if(powder){
          // Ice-equivalent diameter and terminal speed via Schiller-Naumann.
          const fine=rand()<Math.min(.42,.32*(u-start)/u)*(1-.8*wetness);
          const D=(fine?65+85*rand():180+200*rand())*1e-6;
          const stokes=917*9.81*D*D/(18*1.8e-5);
          let speed=stokes;
          for(let it=0;it<8;it++)speed=stokes/(1+.15*(1.225*D*speed/1.8e-5)**.687);
          p.grain=D;p.radius=.5*D;p.eddy=0;p.fall=speed;
          p.vy=-(.45+.65*rand())*Math.min(1.65,.6+u);
          if(fine)fineLift+=kg;
        }
      }
    }
    activity=airborne;peak=Math.max(peak,activity);
  }
  function budget(){
    const air=particles.reduce((s,p)=>s+p.kg,0),groundKg=pack.reduce((s,m)=>s+m,0);
    let gain=0,loss=0;
    for(const m of pack){const d=m/(area*density)-baseDepth;gain=Math.max(gain,d);loss=Math.min(loss,d);}
    const branch=canopy?.budget()||{branchKg:0};
    const dropKg=drops.reduce((s,p)=>s+p.kg,0),waterKg=liquid.reduce((s,m)=>s+m,0);
    const wet=(branch.filmKg||0)+dropKg+waterKg+liquidOut;

    const highKg=particles.reduce((s,p)=>s+(p.drift&&p.freeUntil===undefined&&-p.y>ground(Math.floor((p.x-x0)/dx)+width*Math.floor((p.z-z0)/dx))+.25?p.kg:0),0);
    return {...branch,incoming,exported,bounces,reboundKg,fineLift,highKg,saltationThreshold:start,dropKg,waterKg,liquidOut,phaseResidualKg:(branch.melted||0)-wet,initial,input,out,air,groundKg,lift,settled,returned,peak,activity,gainMM:gain*1000,lossMM:loss*1000,
      residualKg:initial+input-out-air-groundKg-branch.branchKg-wet};
  }
  return {particles,drops,liquid,admit,step,budget,ground,get activity(){return activity;}};
}

// Open upstream strip; the high resolution measurement domain stays unchanged.
function snowFetch(config,fetch=48,side=1){
  const forest=snowTransport(config);
  if(config.powder===false||fetch<=0)return forest;
  const {x0,z0,width,height,dx,baseDepth=.085,roughness=.002}=config;
  const edge=x0+(side>0?width*dx:0),span=height*dx;
  const cell=4*dx,nx=Math.round(fetch/cell),nz=height/4;
  if(!nx)return forest;
  if(!Number.isInteger(nz))throw Error('fetch grid must tile the inlet');
  const samples=Array.from({length:nz},()=>[0,0,0]);
  const strip=snowTransport({...config,count:0,canopy:null,blocked:()=>false,
    terrain:new Float64Array(nx*nz),width:nx,height:nz,dx:cell,
    x0:side>0?edge:edge-nx*cell,seed:19727,chunkKg:.0008,
    exportGrain(p){
      if((p.x-edge)*side>=0||p.z<z0||p.z>=z0+span||-p.y>(config.top??9)+.1)return false;
      const i=Math.floor((p.x-x0)/dx)+width*Math.floor((p.z-z0)/dx);
      p.y-=forest.ground(i)-baseDepth;
      return forest.admit(p);
    }});
  function upstream(x,y,z,v){
    const speed=samples[Math.min(nz-1,Math.max(0,Math.floor((z-z0)/cell)))];
    const scale=Math.log(Math.max(1,(y-baseDepth)/roughness))/Math.log(.5/roughness);
    v[0]=speed[0]*scale;v[1]=0;v[2]=speed[2]*scale;
  }
  function step(dt,t,wind,pose){
    for(let j=0;j<nz;j++)wind(edge,.5+baseDepth,z0+(j+.5)*cell,samples[j]);
    forest.step(dt,t,wind,pose);
    strip.step(dt,t,upstream);
  }
  function budget(){
    const a=forest.budget(),b=strip.budget();
    const transferError=a.incoming-b.exported;
    const totalInitial=a.initial+b.initial,externalInput=a.input-a.incoming;
    const externalOut=a.out+a.liquidOut+b.out-b.exported;
    const stored=a.air+a.groundKg+a.branchKg+(a.filmKg||0)+a.dropKg+a.waterKg+b.air+b.groundKg;
    return {...a,forestResidualKg:a.residualKg,fetchResidualKg:b.residualKg,transferError,
      fetchLift:b.lift,fetchBounces:b.bounces,totalInitial,externalInput,externalOut,stored,
      residualKg:totalInitial+externalInput-externalOut-stored};
  }
  return {...forest,step,budget,get activity(){return forest.activity;}};
}
