'use strict';

// Display-referred input. Read-only colour and depth, no simulation hooks.
function createNatureStyle({gl,program,fsVS,bindTarget,drawFullscreen,loc,makeRT},w,h){
  const frame=makeRT(w,h),previous=makeRT(w,h),priorDepth=makeRT(w,h);
  let priorFlakes;
  let last=-Infinity,priorStyle='';
  const p=program(fsVS,`#version 300 es
precision highp float;
in vec2 vUv;
uniform highp sampler2D imageTex,depthTex,oldFrame,oldDepth;
uniform bool history;
uniform bool painted,hasFlakes;
uniform highp sampler2D flakes,oldFlakes;
out vec4 outRGB;
float luminance(vec3 c){return dot(c,vec3(.2126,.7152,.0722));}
float grain(vec2 p){
  vec3 v=fract(p.xyx*vec3(.1031,.103,.0973));
  v+=dot(v,v.yzx+33.33);
  return fract((v.x+v.y)*v.z);
}
vec3 ramp(float x){
  vec3 dark=painted?vec3(.132,.103,.224):vec3(.048,.097,.184);
  vec3 mid=painted?vec3(.485,.444,.641):vec3(.246,.401,.588);
  vec3 mist=painted?vec3(.918,.700,.685):vec3(.578,.788,.865);
  vec3 light=painted?vec3(1.,.942,.817):vec3(.97,.986,1.);
  vec3 col=mix(dark,mid,smoothstep(.19,.58,x));
  col=mix(col,mist,smoothstep(.47,.79,x));
  return mix(col,light,smoothstep(.72,.97,x));
}
void main(){
  vec2 px=1./vec2(textureSize(imageTex,0));
  vec3 c=texture(imageTex,vUv).rgb;
  float l=luminance(c),z=texture(depthTex,vUv).r;
  float sum=l,weight=1.,ink=0.,edge=0.;
  // Bilateral smoothing keeps the dark side of the trunk from bleeding
  // into the sky. Ink only the near side of a depth break.
  for(int i=0;i<12;i++){
    float theta=float(i)*2.39996;
    vec2 q=vUv+px*vec2(cos(theta),sin(theta))*sqrt(float(i)+1.)*(painted?1.5:.83);
    float u=luminance(texture(imageTex,q).rgb);
    float d=texture(depthTex,q).r;
    float k=exp(-93.*(l-u)*(l-u));
    sum+=u*k;weight+=k;
    if(i<6){
      ink=max(ink,smoothstep(.12,.68,(d-z)/max(1.,z))*smoothstep(.04,.24,u-l));
      edge=max(edge,u-l);
    }
  }
  float y=sum/weight;
  vec4 data=texelFetch(depthTex,ivec2(gl_FragCoord.xy),0);
  int mat=int(data.g);
  float light=fract(data.g)*2.;
  float width=clamp(fwidth(light)*.62,.045,.26);
  // Short history only on matching, low-contrast surfaces. Never blend outlines.
  vec2 uv0=vUv+((mat==1||mat==2||mat==4)?data.ba:vec2(0.));
  vec4 flake=hasFlakes?texelFetch(flakes,ivec2(gl_FragCoord.xy),0):vec4(0.);
  bool particle=flake.a>0.;
  if(particle)uv0=vUv+flake.xy;
  bool inside=all(greaterThanEqual(uv0,vec2(0.)))&&all(lessThan(uv0,vec2(1.)));
  vec3 prev=texelFetch(oldDepth,ivec2(clamp(uv0/px,vec2(0.),1./px-1.)),0).rgb;
  float old=luminance(texture(oldFrame,uv0).rgb);
  vec4 before=hasFlakes?texelFetch(oldFlakes,ivec2(clamp(uv0/px,vec2(0.),1./px-1.)),0):vec4(0.);
  if(history&&inside&&particle&&flake.z>0.&&before.z==flake.z&&abs(before.a-flake.a)<.12&&abs(old-l)<.13){
    float correction=.38*clamp(old-l,-.055,.055);
    y+=correction;l+=correction;
  }
  if(history&&inside&&!particle&&before.a==0.&&int(prev.g)==mat&&abs(prev.x-z)<.012*max(z,1.)&&abs(old-l)<.05&&edge<.09){
    y+=.46*clamp(old-l,-.028,.028);
    light+=.42*clamp(fract(prev.g)*2.-light,-.08,.08);
  }
  float paper=grain(floor(gl_FragCoord.xy))-.5;
  float levels=mat==1?5.:mat==2?6.:mat==3?9.:8.;
  float b=y*levels;
  float feather=clamp(fwidth(b)*.5,.19,.49);
  float band=(floor(b)+smoothstep(.5-feather,.5+feather,fract(b)))/levels;
  float tone=mix(y,band,painted?.21:.76);
  float cut=mat==1?.58:mat==2?.43:mat==3?.61:.52;
  float lit=smoothstep(cut-width,cut+width,light);
  if(mat!=0)tone+=(lit-.5)*(painted?.044:.076);
  vec3 color=ramp(tone);
  if(mat==1)color*=mix(vec3(.95,.81,.82),vec3(1.16,.98,.91),lit);
  if(mat==2)color*=mix(vec3(.67,.93,.86),vec3(.87,1.08,.93),lit);
  if(mat==3||mat==4)color=mix(color,vec3(.91,.96,1.),lit*(mat==4?.23:.08));
  color+=max(0.,l-y)*1.18;
  color=mix(color,vec3(.055,.092,.175),(.53*ink+.22*smoothstep(.13,.32,edge))*(painted?.45:1.));
  if(painted){
    float hatch=sin(dot(gl_FragCoord.xy,vec2(.73,.94))+.72*paper);
    color+=.043*paper+.022*hatch*(1.-smoothstep(.28,.68,tone));
  }
  outRGB=vec4(color,1.);
}`);
  function remember(src,dst){
    gl.bindFramebuffer(gl.FRAMEBUFFER,src.fbo);
    gl.bindTexture(gl.TEXTURE_2D,dst.tex);
    gl.copyTexSubImage2D(gl.TEXTURE_2D,0,0,0,0,0,w,h);
  }
  return {frame,reset(){last=-Infinity;},draw(style,depth,time,velocity){
    if(velocity&&!priorFlakes)priorFlakes=makeRT(w,h);
    bindTarget(null);gl.useProgram(p);
    gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,frame.tex);
    gl.uniform1i(loc(p,'imageTex'),0);
    gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,depth.tex);
    gl.uniform1i(loc(p,'depthTex'),1);gl.uniform1i(loc(p,'painted'),style==='illustration');
    gl.activeTexture(gl.TEXTURE2);gl.bindTexture(gl.TEXTURE_2D,previous.tex);
    gl.activeTexture(gl.TEXTURE3);gl.bindTexture(gl.TEXTURE_2D,priorDepth.tex);
    gl.uniform1i(loc(p,'oldFrame'),2);gl.uniform1i(loc(p,'oldDepth'),3);
    gl.activeTexture(gl.TEXTURE4);gl.bindTexture(gl.TEXTURE_2D,velocity?.tex||depth.tex);
    gl.activeTexture(gl.TEXTURE5);gl.bindTexture(gl.TEXTURE_2D,priorFlakes?.tex||depth.tex);
    gl.uniform1i(loc(p,'flakes'),4);gl.uniform1i(loc(p,'oldFlakes'),5);
    gl.uniform1i(loc(p,'hasFlakes'),!!velocity);
    gl.uniform1i(loc(p,'history'),style===priorStyle&&time>last&&time-last<=.06);
    drawFullscreen();gl.activeTexture(gl.TEXTURE0);
    remember(frame,previous);remember(depth,priorDepth);if(velocity)remember(velocity,priorFlakes);
    gl.bindFramebuffer(gl.FRAMEBUFFER,null);last=time;priorStyle=style;
  }};
}
