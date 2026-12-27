'use strict';

// Display-referred input. Read-only colour and depth, no simulation hooks.
function createNatureStyle({gl,program,fsVS,bindTarget,drawFullscreen,loc,makeRT},w,h){
  const frame=makeRT(w,h);
  const p=program(fsVS,`#version 300 es
precision highp float;
in vec2 vUv;
uniform highp sampler2D imageTex,depthTex;
uniform bool painted;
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
  float paper=grain(floor(gl_FragCoord.xy))-.5;
  float b=y*8.;
  float band=(floor(b)+smoothstep(.31,.69,fract(b)))/8.;
  float tone=mix(y,band,painted?.21:.76);
  vec3 color=ramp(tone);
  color+=max(0.,l-y)*1.18;
  color=mix(color,vec3(.055,.092,.175),(.53*ink+.22*smoothstep(.13,.32,edge))*(painted?.45:1.));
  if(painted){
    float hatch=sin(dot(gl_FragCoord.xy,vec2(.73,.94))+.72*paper);
    color+=.043*paper+.022*hatch*(1.-smoothstep(.28,.68,tone));
  }
  outRGB=vec4(color,1.);
}`);
  return {frame,draw(style,depth){
    bindTarget(null);gl.useProgram(p);
    gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,frame.tex);
    gl.uniform1i(loc(p,'imageTex'),0);
    gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,depth.tex);
    gl.uniform1i(loc(p,'depthTex'),1);gl.uniform1i(loc(p,'painted'),style==='illustration');
    drawFullscreen();gl.activeTexture(gl.TEXTURE0);
  }};
}
