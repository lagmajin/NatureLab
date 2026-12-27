// Seeded conifers, with flexibility increasing along each attached shoot.
const pineRoots=[[-3.15,4.7,9,.19],[4.65,6,10,.24],[-2.75,7.35,11,.22],[1.35,7.15,9,.15]];
// One occupied wind cell per trunk. Avoid doubling its width at grid seams.
function pineBlocks(){
  return pineRoots.map(([x,z,h])=>({trunk:true,min:[x,0,z],max:[x+.001,h,z+.001]}));
}
function rainPines(beamMode=true,measured=false){
  const needles=[],shoots=[],positions=[],colors=[],flex=[],tips=pineRoots.flatMap(([x,z,h])=>[x,.72*h,z]);
  let tree=-1,anchor=-1;
  let seed=852;
  const rand=()=>((seed=Math.imul(1664525,seed)+1013904223>>>0)/4294967296);
  const add=(a,b,k=1)=>a.map((x,i)=>x+b[i]*k);
  function tri(a,b,c,tint,f,g,h,leaf=false){
    for(const p of [a,b,c])needles.push(...(leaf?p.map((v,i)=>v-a[i]):[0,0,0]));
    positions.push(...a,...b,...c);const id=tree*1024+tips.length/3-1;// All descendants inherit their joint height. Trunk rings bend at their own height.
    flex.push(f,id,anchor,g,id,anchor,h,id,anchor);
    for(let i=0;i<3;i++) colors.push(...tint);
  }
  function limb(a,b,r,s,f,g,n){
    const d=b.map((v,i)=>v-a[i]),len=Math.hypot(...d);
    const m=Math.hypot(d[0],d[2])||1;
    const u=m===1&&d[0]===0?[1,0,0]:[-d[2]/m,0,d[0]/m];
    const v=[d[1]*u[2],d[2]*u[0]-d[0]*u[2],-d[1]*u[0]].map(x=>x/len);
    const ring=i=>add(u.map(x=>x*Math.cos(i*6.283185/n)),v,Math.sin(i*6.283185/n));
    for(let i=0;i<n;i++){
      const p=ring(i),q=ring(i+1),k=.055+.10*rand(),col=[k,k*.89,k*.77];
      tri(add(a,p,r),add(a,q,r),add(b,p,s),col,f,f,g);
      tri(add(b,p,s),add(a,q,r),add(b,q,s),col,g,f,g);
    }
  }
  for(const [x,z,height,radius] of pineRoots){
    tree++;anchor=-1;
    const trunk=y=>[x+.022*y,y,z+.035*y];
    const levels=[0,.22,...Array.from({length:24},(_,i)=>1.95+i*.265),height];
    const width=y=>radius*(1-.87*y/height)*(y===0?1.4:1);
    for(let i=1;i<levels.length;i++){
      const lo=levels[i-1],hi=levels[i];
      limb(trunk(lo),trunk(hi),width(lo),width(hi),0,0,18);
    }
    // Buttresses descend into the height field. Keep their RNG separate
    // so changing root detail cannot reseed the canopy.
    const saved=seed;
    for(let j=0;j<6;j++){
      const a=j*2.39996+.22*tree+.36*rand(),dx=Math.cos(a),dz=Math.sin(a);
      const r=radius*(1.06+.70*rand());
      const knee=[x+r*dx,.043+.058*rand(),z+r*dz];
      const foot=[x+r*1.84*dx+.08*dz,.009,z+r*1.84*dz-.08*dx];
      limb(trunk(.21+.23*rand()),knee,radius*.51,radius*.21,0,0,7);
      limb(knee,foot,radius*.21,.006,0,0,7);
    }
    seed=saved;
    for(let j=0;j<24;j++){
      const y=levels[j+2],a=j*2.4+rand(),l=(1.3+rand()*1.45)*(1-y/14);
      const dir=[Math.cos(a),rand()*.42-.23,Math.sin(a)],side=[-dir[2],0,dir[0]];
      const start=trunk(y),tip=add(start,dir,l),soft=.5+rand()*.55;
      anchor=y;tips.push(...tip);
      const joint={tree,id:tips.length/3-1,y};
      const length=l*Math.hypot(...dir),r=measured?firBase(length):pineRadius(length),twigs=[];
      const scale=beamMode?1:soft;
      const main={...joint,start,end:tip,f:0,g:scale,radius:r,length,measured};
      shoots.push(main);
      if(measured){
        const saved=seed;
        for(let k=0;k<8;k++){
          const a=k/8,b=(k+1)/8;
          limb(add(start,dir,l*a),add(start,dir,l*b),firRadius(r,a),firRadius(r,b),a,b,5);
        }
        seed=saved;
      }
      if(!measured)limb(start,tip,r,.30*r,0,scale,5);
      else for(let n=0;n<5;n++)rand();
      for(let i=0;i<18;i++){
        const t=.15+.84*rand(),base=add(start,dir,l*t),f=t*scale;
        const end=add(add(base,side,(i%2?1:-1)*(.14+rand()*.42)*(1.3-t)),dir,.23);
        end[1]+=.15-rand()*.36;
        twigs.push([t,Math.hypot(...end.map((v,j)=>v-base[j]))]);
        limb(base,end,.005,.002,f,f+.21,3);
        // A capsule encloses the needles of each twig, not every triangle.
        shoots.push({...joint,parentShoot:main,start:base,end,f,g:f+.21,radius:.086});
        for(let k=0;k<25;k++){
          const h=rand(),p=add(base,end.map((v,b)=>v-base[b]),h),w=f+h*.21;
          const q=add(p,[rand()-.5,rand()-.37,rand()-.5],.29),b=.085+rand()*.21;
          tri(p,add(p,side,.027),q,[b*.66,b,b*.78],w,w,w+.09,true);
        }
      }
      if(beamMode)main.beam=measured?firBranch(length,twigs,r):pineBranch(length,twigs,r);
      if(measured){
        const children=shoots.slice(-18).sort((a,b)=>a.f-b.f);
        const exponent=.584-.457*Math.min(1.37,length);
        const weights=children.map((q,i)=>{
          const lo=i?(children[i-1].f+q.f)/2:0,hi=i<17?(children[i+1].f+q.f)/2:1;
          return (hi-lo)*Math.max(.055,1-q.f)**exponent;
        });
        const factor=twigs.reduce((a,b)=>a+b[1],0)/weights.reduce((a,b)=>a+b,0);
        children.forEach((q,i)=>q.areaWeight=weights[i]*factor);
      }
    }
  }
  return {positions,colors,flex,tips,shoots,needles};
}

function pineSprings({gl,makeRT,program,fsVS,bindTarget,drawFullscreen,loc},fluid,tips,shoots,aero=false){
  const modes=shoots?treeModes(pineRoots,shoots,aero):null;
  const state=new Float32Array(tips.length/3*4),air=new Float32Array(state.length);
  const loads=new Map();
  const rows=aero?4:1,n=tips.length/3,alloc=()=>makeRT(n,rows,false,true),vao=gl.createVertexArray();
  let a=alloc(),b=alloc();
  const solve=program(fsVS,`#version 300 es
precision highp float;
${fluid.sampleGLSL}
uniform sampler2D previous;
uniform vec3 tips[${n}];
out vec4 state;
void main(){
  int i=int(gl_FragCoord.x);
  vec4 old=texelFetch(previous,ivec2(i,0),0);
  vec3 air=windFluctuation(tips[i]);
  // Let exposed twigs respond to cross-flow even when their tip lies
  // in the wake of the trunk. Keep the spring state shared with debris.
  vec3 flank=vec3(.23,.27,.41);
  air=.65*air+.35*windFluctuation(tips[i]+flank);
  float compliance=mix(.83,1.17,fract(float(i)*.382));
  vec2 target=1.02*compliance*air.xz/(5.8+length(air));
  float omega=mix(5.2,9.4,fract(float(i)*.618034));
  bool crown=i<${pineRoots.length};
  if(crown){
    // Sample outside the solid trunk, at two heights in the canopy.
    vec3 p=tips[i],side=vec3(.92,0.,.68);
    air=.5*(windFluctuation(p+side)+windFluctuation(p-side));
    p.y*=.69;
    air=.65*air+.175*(windFluctuation(p+side)+windFluctuation(p-side));
    target=1.86*air.xz/(8.+length(air));
    omega=mix(2.75,4.1,fract(.33+float(i)*.618034));
  }
  ${modes?'state=vec4(air.xz,length(air.xz),air.y);return;':''}
  vec2 v=old.zw+(omega*omega*(target-old.xy)-(crown?.52:.33)*omega*old.zw)/30.;
  state=vec4(old.xy+v/30.,v);
}`);
  function copy(src,dst){
    gl.bindFramebuffer(gl.FRAMEBUFFER,src.fbo);gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D,dst.tex);
    gl.copyTexSubImage2D(gl.TEXTURE_2D,0,0,0,0,0,n,rows);
    gl.bindFramebuffer(gl.FRAMEBUFFER,null);
  }
  return {
    step(limbs){
      if(modes&&limbs)for(const l of limbs)loads.set(l.id,l.kg+l.water);
      gl.bindVertexArray(vao);gl.disable(gl.RASTERIZER_DISCARD);bindTarget(b);
      gl.viewport(0,0,n,1);gl.useProgram(solve);fluid.bind(solve);
      gl.uniform3fv(loc(solve,'tips[0]'),tips);
      gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,a.tex);
      drawFullscreen();
      if(modes){
        gl.readPixels(0,0,n,1,gl.RGBA,gl.FLOAT,air);
        modes.step(state,air,loads);
        gl.bindFramebuffer(gl.FRAMEBUFFER,null);
        gl.bindTexture(gl.TEXTURE_2D,a.tex);
        gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,n,1,gl.RGBA,gl.FLOAT,state);
        if(aero)gl.texSubImage2D(gl.TEXTURE_2D,0,0,1,n,3,gl.RGBA,gl.FLOAT,modes.foliage);
      }else [a,b]=[b,a];
      gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.enable(gl.RASTERIZER_DISCARD);
    },
    bind(p){
      gl.activeTexture(gl.TEXTURE6);gl.bindTexture(gl.TEXTURE_2D,a.tex);
      gl.uniform1i(loc(p,'branchState'),6);gl.activeTexture(gl.TEXTURE0);
    },
    get foliage(){return aero?modes.foliage:null;},
    get stats(){return modes?.stats;},
    get current(){return a;},
    snapshot(){const dst=alloc();copy(a,dst);return dst;},
    restore(src){
      copy(src,a);
      if(modes){
        gl.bindFramebuffer(gl.FRAMEBUFFER,src.fbo);
        gl.readPixels(0,0,n,1,gl.RGBA,gl.FLOAT,state);
        if(aero){
          gl.readPixels(0,1,n,3,gl.RGBA,gl.FLOAT,modes.foliage);
          for(const s of shoots)if(s.beam)s.twist=modes.foliage[4*s.id];
        }
        gl.bindFramebuffer(gl.FRAMEBUFFER,null);
      }
    },
    free(rt){gl.deleteTexture(rt.tex);gl.deleteFramebuffer(rt.fbo);}
  };
}

 // Each ridge uses the same two spring weights as its supporting twig.
function pineSnowCaps(shoots){
  const positions=[],colors=[],flex=[];
  for(const s of shoots){
    const [x,,z]=s.start,dx=s.end[0]-x,dz=s.end[2]-z;
    const k=s.radius*.83/Math.max(.01,Math.hypot(dx,dz));
    const threshold=.025+.16*(1+Math.sin(151*x+89*z));
    for(const j of [-1,0])for(const [end,r] of [[0,j],[1,j],[0,j+1],[0,j+1],[1,j],[1,j+1]]){
      const p=end?s.end:s.start;
      positions.push(p[0]-dz*k*r,p[1]+.014,p[2]+dx*k*r);
      colors.push(-1,r?.005:.055,threshold);
      flex.push(end?s.g:s.f,s.tree*1024+s.id,s.y);
    }
  }
  return {positions,colors,flex};
}
