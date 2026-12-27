'use strict';
// Bridge the generic parcel model to the forest MAC solver and WebGL camera.
function createSnowView({gpu,shoots=[],windModel,terrain,trunks,stepHz,options}){
  const {gl,program,loc}=gpu,{fluid,branches}=windModel;
  if(!fluid||!fluid.bounded)throw Error('Snow needs a bounded 3D wind field');
  const width=128,height=96,dx=.125;
  const powder=options('powder',1,0,1)>0;
  const fetch=options('snowFetch',48,0,192);
  const config={rebound:!!options('snowRebound',1,0,1),mixing:!!options('snowMixing',1,0,1),powder,wetness:options('snowWet',.2,0,1),width,height,dx,x0:-8,z0:1,terrain,
    threshold:options('snowThreshold',.23,.05,1),erosion:options('snowErosion',.22,0,1),
    baseDepth:options('snowDepth',.085,0,.45),count:Math.round(options('snowCount',17000,0,50000)),
    blocked:(x,y,z)=>trunks.some(([a,b,h,r])=>y<h&&(x-a)**2+(z-b)**2<r*r)};
  const grid={...fluid,origin:[-10,0,1]},initial=fluid.snapshot(),trees=branches?.snapshot();
  const map=gl.createTexture(),data=new Float32Array(width*height*2);
  gl.bindTexture(gl.TEXTURE_2D,map);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RG16F,width,height,0,gl.RG,gl.FLOAT,null);
  for(const key of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,key,gl.LINEAR);
  for(const key of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,key,gl.CLAMP_TO_EDGE);
  const dust=gl.createTexture(),rho=new Float32Array(64*48*48);
  const scratch=new Float32Array(rho.length);
  gl.bindTexture(gl.TEXTURE_3D,dust);
  gl.texStorage3D(gl.TEXTURE_3D,1,gl.R16F,64,48,48);
  for(const key of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_3D,key,gl.LINEAR);
  for(const key of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T,gl.TEXTURE_WRAP_R])gl.texParameteri(gl.TEXTURE_3D,key,gl.CLAMP_TO_EDGE);
  function bindDust(p){
    gl.activeTexture(gl.TEXTURE8);gl.bindTexture(gl.TEXTURE_2D,loadMap);
    gl.uniform1i(loc(p,'branchLoad'),8);
    gl.activeTexture(gl.TEXTURE15);gl.bindTexture(gl.TEXTURE_3D,dust);
    gl.uniform1i(loc(p,'snowDust'),15);gl.activeTexture(gl.TEXTURE0);
  }
  let tick,model,canopy,probe;
  const pose=new Float32Array((branches?.current.w||1)*4),loads=new Float32Array(pose.length*5);
  const loadMap=gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D,loadMap);
  gl.texStorage2D(gl.TEXTURE_2D,1,gl.RGBA32F,pose.length/4,5);
  for(const k of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,k,gl.NEAREST);
  function reset(){
    fluid.restore(initial);if(trees)branches.restore(trees);
    tick=-2*fluid.hz;config.canopy=canopy=branches&&shoots.length?createCanopySnow(shoots,options('branchSnow',.21,0,1),{tempC:options('snowTemp',-2,-40,8),wetness:options('snowWet',.2,0,1)}):null;
    model=snowFetch(config,fetch);probe=driftProbe(config);
  }
  reset();
  function seek(t){
    // Second row retains the pose from the preceding displayed frame.
    loads.set(pose,pose.length);
    if(branches?.foliage)loads.set(branches.foliage,2*pose.length);
    for(let i=0;i<pose.length;i+=4){loads[i+2]=loads[i];loads[i+3]=loads[i+1];}
    const goal=Math.floor(t*fluid.hz+1e-7);
    if(goal<tick)reset();
    while(tick<goal){
      tick++;windModel.driveWind(tick*stepHz/fluid.hz);branches?.step(canopy?.limbs);
      if(canopy){
        gl.bindFramebuffer(gl.FRAMEBUFFER,branches.current.fbo);
        gl.readPixels(0,0,branches.current.w,1,gl.RGBA,gl.FLOAT,pose);
        gl.bindFramebuffer(gl.FRAMEBUFFER,null);
      }
      model.step(1/fluid.hz,tick/fluid.hz,snowWindSampler(grid,fluid.inspect(true)),pose);
      if(tick>=0)probe.sample(model);
    }
    if(canopy){
      for(const l of canopy.limbs){loads[4*l.id]=l.sag;loads[4*l.id+1]=l.kg/l.cap;}
      gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,loadMap);
      gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,pose.length/4,5,gl.RGBA,gl.FLOAT,loads);
    }
    gl.disable(gl.RASTERIZER_DISCARD);gl.bindVertexArray(null);
    // Extinction cross section per volume. Qext ~ 2 for large grains.
    // Coarse shed clumps are resolved by the point pass, never as fog.
    rho.fill(0);
    for(const p of model.particles){
      if(!p.drift||-p.y>=3||(powder&&!p.grain))continue;
      const sigma=powder?3/(917*p.grain):2.2;
      const x=(p.x+8)*4-.5,y=-p.y*16-.5,z=(p.z-1)*4-.5;
      const i=Math.floor(x),j=Math.floor(y),k=Math.floor(z);
      for(let a=i;a<=i+1;a++)for(let b=j;b<=j+1;b++)for(let c=k;c<=k+1;c++){
        if(a<0||a>=64||b<0||b>=48||c<0||c>=48)continue;
        rho[a+64*(b+48*c)]+=256*sigma*p.kg*(1-Math.abs(x-a))*(1-Math.abs(y-b))*(1-Math.abs(z-c));
      }
    }
    if(powder){
      // One diffusion step per horizontal axis with no-flux edges. Filter
      // only the optical estimate; never feed blurred mass back to transport.
      for(let i=0;i<rho.length;i++){
        const x=i%64;
        scratch[i]=.5*rho[i]+.25*(rho[x?i-1:i]+rho[x===63?i:i+1]);
      }
      const stride=64*48;
      for(let i=0;i<rho.length;i++){
        rho[i]=.5*scratch[i]+.25*(scratch[i<stride?i:i-stride]+scratch[i>=rho.length-stride?i:i+stride]);
      }
    }
    gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_3D,dust);
    gl.texSubImage3D(gl.TEXTURE_3D,0,0,0,0,64,48,48,gl.RED,gl.FLOAT,rho);
    for(let i=0;i<terrain.length;i++){
      data[2*i]=model.ground(i)-terrain[i];data[2*i+1]=terrain[i];
    }
    gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,map);
    gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,width,height,gl.RG,gl.FLOAT,data);
  }
  const shader=program(`#version 300 es
precision highp float;
layout(location=0) in vec4 point;
layout(location=1) in vec4 motion;
layout(location=2) in vec4 oldPoint;
uniform mat4 vp,oldVP;
flat out vec3 track;
uniform float focal;uniform vec2 halfSize;
out vec4 shape;
out float powder;
void main(){
  vec4 center=vp*vec4(point.xyz,1.);
  gl_Position=center;
  vec4 prior=oldVP*vec4(oldPoint.xyz,1.);
  track=vec3(.5*(prior.xy/max(.01,prior.w)-center.xy/max(.01,center.w)),prior.w>0.?oldPoint.w:0.);
  float z=max(.2,center.w);
  vec4 prev=vp*vec4(point.xyz-motion.xyz*.009,1.);
  vec2 slide=(center.xy/z-prev.xy/max(.2,prev.w))*halfSize;
  float radius=clamp(point.w*focal/z,.57,4.);
  float blur=.55+3.*(1.-smoothstep(1.,4.,z));
  float r=radius+blur,trail=min(length(slide),10.);
  float a=atan(slide.y,slide.x);
  powder=motion.w;
  r+=max(powder,0.)*3.;
  float w=r+.5*trail;
  gl_PointSize=2.*w;
  shape=vec4(cos(a),sin(a),w/r,(.21+.79*radius/r)*r/w*smoothstep(.65,1.85,z)*exp(-z*.065));
}`,`#version 300 es
precision highp float;
in vec4 shape;
in float powder;
uniform bool vectors;
flat in vec3 track;
out vec4 color;
void main(){
  vec2 p=(gl_PointCoord-.5)*vec2(2.,-2.);
  vec2 q=vec2(dot(p,shape.xy),dot(p,vec2(-shape.y,shape.x))*shape.z);
  float a=max(0.,1.-dot(q,q));
  float opacity=a*a*shape.w*mix(.89,.17,max(powder,0.));
  if(vectors){
    if(opacity<.035)discard;
    color=vec4(track,opacity);
  }else if(powder<0.){
    vec2 h=q-vec2(-.27,.31);
    color=vec4(vec3(.11,.19,.28)+vec3(.82,.91,1.)*(exp(-9.*dot(h,h))+.64*(1.-a)),opacity);
  }else color=vec4(vec3(.78,.87,.99),opacity);
}`);
  const vao=gl.createVertexArray(),buffer=gl.createBuffer();
  let verts=new Float32Array(0);
  let oldVP,serial=0;
  function draw(vp,focal,velocity,main){
    const n=model.particles.length+model.drops.length;
    if(verts.length<n*12)verts=new Float32Array((n+2048)*12);
    let j=0;
    for(const group of [model.particles,model.drops])for(const p of group){
      if(p.grain)continue;
      verts[j++]=p.x;verts[j++]=-p.y;verts[j++]=p.z;verts[j++]=p.radius;
      verts[j++]=p.vx;verts[j++]=-p.vy;verts[j++]=p.vz;verts[j++]=p.liquid?-1:p.freeUntil!==undefined?.28:+p.drift;
      verts[j++]=p.px??p.x;verts[j++]=p.py??-p.y;verts[j++]=p.pz??p.z;
      verts[j++]=p.trackID||0;
      p.px=p.x;p.py=-p.y;p.pz=p.z;
      p.trackID??=1+(serial++%2047);
    }
    const visible=j/12;
    gl.bindVertexArray(vao);gl.useProgram(shader);
    gl.uniformMatrix4fv(loc(shader,'oldVP'),false,oldVP||vp);
    oldVP=new Float32Array(vp);
    gl.uniform1i(loc(shader,'vectors'),0);
    gl.uniformMatrix4fv(loc(shader,'vp'),false,vp);gl.uniform1f(loc(shader,'focal'),focal);gl.uniform2f(loc(shader,'halfSize'),gl.drawingBufferWidth*.5,gl.drawingBufferHeight*.5);
    gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.bufferData(gl.ARRAY_BUFFER,verts.subarray(0,j),gl.DYNAMIC_DRAW);
    for(let i=0;i<3;i++){gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,4,gl.FLOAT,false,48,i*16);}
    gl.enable(gl.DEPTH_TEST);gl.depthMask(false);gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArrays(gl.POINTS,0,visible);
    if(velocity){
      // Keep the opaque scene depth test, but never blend identifiers or motion.
      gl.disable(gl.BLEND);
      gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,velocity.tex,0);
      gl.clearBufferfv(gl.COLOR,0,new Float32Array(4));
      gl.uniform1i(loc(shader,'vectors'),1);
      gl.drawArrays(gl.POINTS,0,visible);
      gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,main.tex,0);
    }
    gl.bindVertexArray(null);gl.disable(gl.BLEND);gl.disable(gl.DEPTH_TEST);gl.depthMask(true);
  }
  return {seek,draw,map,bindDust,profile:()=>probe.report(),budget:()=>model.budget(),get activity(){return model.activity;}};
}
const powderGLSL=`
uniform highp sampler3D snowDust;
vec3 throughSnow(vec3 scene,vec3 origin,vec3 ray,float depth){
  // Integrate only through the portion of the ray inside the powder volume.
  vec3 inv=1./(ray+vec3(1.e-7));
  vec3 a=(vec3(-8.,0.,1.)-origin)*inv,b=(vec3(8.,3.,13.)-origin)*inv;
  vec3 lo=min(a,b),hi=max(a,b);
  float t=max(.0,max(lo.x,max(lo.y,lo.z)));
  float end=min(depth,min(hi.x,min(hi.y,hi.z)));
  if(t>=end)return scene;
  float dt=(end-t)/48.,tau=0.;
  for(int k=0;k<48;k++){
    vec3 p=origin+(t+(float(k)+.5)*dt)*ray;
    vec3 uv=(p-vec3(-8.,0.,1.))/vec3(16.,3.,12.);
    vec2 edge=min(uv.xz,1.-uv.xz);
    float windowWeight=smoothstep(.0,.14,edge.x)*smoothstep(.0,.23,edge.y);
    tau+=textureLod(snowDust,uv,0.).r*windowWeight;
  }
  return mix(scene,vec3(.61,.72,.84),.72*(1.-exp(-tau*dt)));
}`;
