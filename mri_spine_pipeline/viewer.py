"""Self-contained, offline 3D viewer (single HTML file, WebGL, no external resources)."""
from __future__ import annotations

import html as _html

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#0f1216;--panel:#171b21;--panel2:#1e232b;--line:#2a313b;--text:#e7eaee;--muted:#9aa4b1;--accent:#4aa3ff;--tb:#ff9f43;--ok:#3fb950;--warn:#d29922;--review:#f85149}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--text);font:13px/1.4 system-ui,-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
#app{display:flex;flex-direction:column;height:100%}
header{display:flex;align-items:center;gap:12px;padding:8px 14px;border-bottom:1px solid var(--line);background:var(--panel)}
header h1{font-size:15px;margin:0;font-weight:600}
header .sub{color:var(--muted);font-size:12px}
.badge{padding:2px 8px;border-radius:10px;font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.04em}
.b-pass{background:rgba(63,185,80,.18);color:var(--ok)}.b-warn{background:rgba(210,153,34,.18);color:var(--warn)}.b-review{background:rgba(248,81,73,.18);color:var(--review)}
#qc{padding:6px 14px;border-bottom:1px solid var(--line);font-size:12px;display:flex;gap:10px;align-items:flex-start}
#qc.s-pass{background:rgba(63,185,80,.07)}#qc.s-warn{background:rgba(210,153,34,.08)}#qc.s-review{background:rgba(248,81,73,.08)}
#qc ul{margin:0;padding-left:16px}#qc li{margin:1px 0}
#qc button{margin-left:auto}
#main{flex:1;display:flex;min-height:0}
#stage{flex:1;position:relative;min-width:0}
#gl,#ov{position:absolute;inset:0;width:100%;height:100%;display:block}
#gl{cursor:grab}#gl.drag{cursor:grabbing}
#ov{pointer-events:none}
#tip{position:absolute;pointer-events:none;background:rgba(0,0,0,.75);padding:2px 6px;border-radius:4px;font-size:12px;display:none}
aside{width:320px;flex:none;overflow:auto;border-left:1px solid var(--line);background:var(--panel);padding:10px 12px}
aside h2{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:14px 0 6px}
aside h2:first-child{margin-top:2px}
.seg{display:flex;border:1px solid var(--line);border-radius:6px;overflow:hidden}
.seg button{flex:1;background:var(--panel2);color:var(--text);border:0;border-right:1px solid var(--line);padding:5px 4px;font-size:12px;cursor:pointer}
.seg button:last-child{border-right:0}
.seg button.on{background:var(--accent);color:#fff}
button.btn{background:var(--panel2);color:var(--text);border:1px solid var(--line);border-radius:6px;padding:4px 8px;font-size:12px;cursor:pointer}
.row{display:flex;gap:6px;flex-wrap:wrap}
.layer{display:grid;grid-template-columns:18px 12px 1fr 90px;align-items:center;gap:6px;padding:3px 0}
.layer .sw{width:12px;height:12px;border-radius:3px}
.layer input[type=range]{width:90px}
table{width:100%;border-collapse:collapse;font-size:12px}
td,th{padding:3px 4px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:500}
td.num{text-align:right;font-variant-numeric:tabular-nums}
#insp .empty{color:var(--muted)}
.flag{color:var(--warn)}
.muted{color:var(--muted)}
footer{padding:4px 14px;border-top:1px solid var(--line);color:var(--muted);font-size:11px}
@media (max-width:820px){#main{flex-direction:column}aside{width:auto;border-left:0;border-top:1px solid var(--line);max-height:45%}}
</style>
</head>
<body>
<div id="app">
<header><h1>__TITLE__</h1><span class="sub" id="sub"></span><span style="flex:1"></span><span id="qcbadge" class="badge"></span></header>
<div id="qc"></div>
<div id="main">
<div id="stage"><canvas id="gl"></canvas><canvas id="ov"></canvas><div id="tip"></div></div>
<aside>
<h2>View</h2>
<div class="seg" id="view"><button data-v="sbs">Side by side</button><button data-v="overlay">Overlay</button><button data-v="patient">Patient only</button></div>
<h2>Textbook alignment</h2>
<div class="seg" id="align"><button data-v="best">Best fit</button><button data-v="region">Match each region</button><button data-v="anchor">Anchor</button></div>
<div style="height:6px"></div>
<div class="seg" id="norm"><button data-v="supine">Lying (supine)</button><button data-v="standing">Standing</button></div>
<h2>Camera</h2>
<div class="row" id="cams"><button class="btn" data-c="side">Side</button><button class="btn" data-c="front">Front</button><button class="btn" data-c="back">Back</button><button class="btn" data-c="q34">3/4</button><button class="btn" data-c="reset">Reset</button></div>
<div class="muted" style="margin-top:4px;font-size:11px">Drag to rotate · right/shift-drag to pan · wheel/pinch to zoom · click a vertebra</div>
<h2>Layers</h2>
<div id="layers"></div>
<label style="display:flex;gap:6px;align-items:center;margin-top:4px"><input type="checkbox" id="labels" checked> Level labels</label>
<h2>Inspector</h2>
<div id="insp"><div class="empty">Click or hover a vertebra.</div></div>
<h2>Curves</h2>
<div id="angles"></div>
<h2>Scan</h2>
<div id="scan" class="muted"></div>
</aside>
</div>
<footer id="foot"></footer>
</div>
<script id="spine-data" type="application/json">__DATA__</script>
<script>
(function(){
"use strict";
var D = JSON.parse(document.getElementById('spine-data').textContent);
var errs = [];
window.addEventListener('error', function(e){ errs.push(String(e.message)); showErr(String(e.message)); });
function showErr(m){ var q=document.getElementById('qc'); q.insertAdjacentHTML('afterbegin','<b style="color:#f85149">Viewer error: '+esc(m)+'</b> '); }
function esc(s){ return String(s).replace(/[&<>"]/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c];}); }
function fmt(v,d){ if(v===null||v===undefined||isNaN(v)) return '–'; d=(d===undefined)?1:d; var s=Number(v).toFixed(d); return (s==='-0.0'||s==='-0')?s.slice(1):s; }
function sgn(v,d){ if(v===null||v===undefined) return '–'; return (v>0?'+':'')+fmt(v,d); }
var LEVELS = ["C1","C2","C3","C4","C5","C6","C7","T1","T2","T3","T4","T5","T6","T7","T8","T9","T10","T11","T12","L1","L2","L3","L4","L5","Sacrum"];
// ---------------------------------------------------------------- state
var S = {view:'sbs', align:'best', norm:'supine', yaw:-Math.PI/2, pitch:0, zoom:1, panX:0, panY:0, labels:true, sel:null, hover:null,
         layers:{}, tb:{visible:true, opacity:0.55}};
(D.layers||[]).forEach(function(l){ S.layers[l.id] = {visible:!!l.visible, opacity:l.opacity}; });
var hasTB = D.textbook && D.textbook.supine;
if(!hasTB){ S.view='patient'; }
// ---------------------------------------------------------------- decode meshes
function b64(s){ var bin=atob(s), n=bin.length, u=new Uint8Array(n); for(var i=0;i<n;i++) u[i]=bin.charCodeAt(i); return u; }
var Q = D.quant_mm, O = D.origin;
var lo=[1e9,1e9,1e9], hi=[-1e9,-1e9,-1e9], anyV=false;
var meshes = D.meshes.map(function(m){
  var q = new Int16Array(b64(m.pos).buffer), n=m.nv, p=new Float32Array(n*3);
  for(var i=0;i<n*3;i++){ p[i]=q[i]*Q+O[i%3]; }
  var ib=b64(m.idx), idx = m.idx_type==='u32' ? new Uint32Array(ib.buffer) : new Uint16Array(ib.buffer);
  if(m.layer==='vertebrae'){ anyV=true; for(var j=0;j<n;j++){ for(var k=0;k<3;k++){ var v=p[j*3+k]; if(v<lo[k])lo[k]=v; if(v>hi[k])hi[k]=v; } } }
  return {d:m, pos:p, idx:idx};
});
if(!anyV){ meshes.forEach(function(M){ for(var j=0;j<M.d.nv;j++){ for(var k=0;k<3;k++){ var v=M.pos[j*3+k]; if(v<lo[k])lo[k]=v; if(v>hi[k])hi[k]=v; } } }); }
var C=[(lo[0]+hi[0])/2,(lo[1]+hi[1])/2,(lo[2]+hi[2])/2];
var R=Math.max(40, 0.5*Math.sqrt(Math.pow(hi[0]-lo[0],2)+Math.pow(hi[1]-lo[1],2)+Math.pow(hi[2]-lo[2],2)));
var byId = {}; meshes.forEach(function(M){ byId[M.d.id]=M; for(var i=0;i<M.pos.length;i++){ M.pos[i]-=C[i%3]; } });
function normals(p, idx){
  var n=new Float32Array(p.length);
  for(var t=0;t<idx.length;t+=3){
    var a=idx[t]*3,b=idx[t+1]*3,c=idx[t+2]*3;
    var ux=p[b]-p[a],uy=p[b+1]-p[a+1],uz=p[b+2]-p[a+2],vx=p[c]-p[a],vy=p[c+1]-p[a+1],vz=p[c+2]-p[a+2];
    var nx=uy*vz-uz*vy, ny=uz*vx-ux*vz, nz=ux*vy-uy*vx;
    n[a]+=nx;n[a+1]+=ny;n[a+2]+=nz;n[b]+=nx;n[b+1]+=ny;n[b+2]+=nz;n[c]+=nx;n[c+1]+=ny;n[c+2]+=nz;
  }
  for(var i=0;i<n.length;i+=3){ var l=Math.hypot(n[i],n[i+1],n[i+2])||1; n[i]/=l;n[i+1]/=l;n[i+2]/=l; }
  return n;
}
// ---------------------------------------------------------------- GL setup
var cv=document.getElementById('gl'), ov=document.getElementById('ov'), ctx=ov.getContext('2d');
var gl = cv.getContext('webgl2',{antialias:true,premultipliedAlpha:false}) || cv.getContext('webgl',{antialias:true,premultipliedAlpha:false}) || cv.getContext('experimental-webgl');
if(!gl){ showErr('WebGL is not available in this browser.'); return; }
var isGL2 = (typeof WebGL2RenderingContext!=='undefined') && (gl instanceof WebGL2RenderingContext);
if(!isGL2){ gl.getExtension('OES_element_index_uint'); }
var VS="attribute vec3 aPos;attribute vec3 aNrm;uniform mat4 uModel;uniform mat4 uVP;uniform mat3 uNM;varying vec3 vN;void main(){gl_Position=uVP*(uModel*vec4(aPos,1.0));vN=uNM*aNrm;}";
var FS="precision mediump float;varying vec3 vN;uniform vec4 uColor;uniform float uHi;void main(){vec3 n=normalize(vN);float d=abs(n.z);vec3 L=normalize(vec3(-0.45,0.55,0.70));float k=0.30+0.48*d+0.30*abs(dot(n,L));float sp=pow(d,28.0)*0.18;vec3 c=uColor.rgb*k+vec3(sp);c=mix(c,vec3(1.0,0.55,0.15),uHi*0.45);gl_FragColor=vec4(c,uColor.a);}";
function sh(t,s){ var o=gl.createShader(t); gl.shaderSource(o,s); gl.compileShader(o); if(!gl.getShaderParameter(o,gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(o)); return o; }
var prog=gl.createProgram(); gl.attachShader(prog,sh(gl.VERTEX_SHADER,VS)); gl.attachShader(prog,sh(gl.FRAGMENT_SHADER,FS)); gl.linkProgram(prog);
if(!gl.getProgramParameter(prog,gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
gl.useProgram(prog);
var A={pos:gl.getAttribLocation(prog,'aPos'),nrm:gl.getAttribLocation(prog,'aNrm')};
var U={model:gl.getUniformLocation(prog,'uModel'),vp:gl.getUniformLocation(prog,'uVP'),nm:gl.getUniformLocation(prog,'uNM'),color:gl.getUniformLocation(prog,'uColor'),hi:gl.getUniformLocation(prog,'uHi')};
meshes.forEach(function(M){
  M.nrm=normals(M.pos,M.idx);
  M.vb=gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER,M.vb); gl.bufferData(gl.ARRAY_BUFFER,M.pos,gl.STATIC_DRAW);
  M.nb=gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER,M.nb); gl.bufferData(gl.ARRAY_BUFFER,M.nrm,gl.STATIC_DRAW);
  M.ib=gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,M.ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,M.idx,gl.STATIC_DRAW);
  M.itype = M.d.idx_type==='u32'? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT;
  var c=M.d.color; M.rgb=[parseInt(c.substr(1,2),16)/255,parseInt(c.substr(3,2),16)/255,parseInt(c.substr(5,2),16)/255];
  M.cent=[M.d.centroid[0]-C[0],M.d.centroid[1]-C[1],M.d.centroid[2]-C[2]];
});
gl.enableVertexAttribArray(A.pos); gl.enableVertexAttribArray(A.nrm);
gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA); gl.disable(gl.CULL_FACE);
var TBRGB=[1.0,0.62,0.26];
// ---------------------------------------------------------------- math
function camBasis(){
  var cp=Math.cos(S.pitch), b=[Math.sin(S.yaw)*cp, Math.cos(S.yaw)*cp, Math.sin(S.pitch)];
  var r=[-b[1],b[0],0]; var rl=Math.hypot(r[0],r[1])||1; r=[r[0]/rl,r[1]/rl,0];   // cross(Z,b)
  var u=[b[1]*r[2]-b[2]*r[1], b[2]*r[0]-b[0]*r[2], b[0]*r[1]-b[1]*r[0]];          // cross(b,r)
  return {r:r,u:u,b:b};
}
function viewProj(B,pw,ph){
  var s=S.zoom*Math.min(pw,ph)/(2.15*R), kx=s/(pw/2), ky=s/(ph/2), kz=-1/(R*4);
  var m=new Float32Array(16);
  m[0]=B.r[0]*kx; m[4]=B.r[1]*kx; m[8]=B.r[2]*kx;  m[12]=-S.panX*kx;
  m[1]=B.u[0]*ky; m[5]=B.u[1]*ky; m[9]=B.u[2]*ky;  m[13]=-S.panY*ky;
  m[2]=B.b[0]*kz; m[6]=B.b[1]*kz; m[10]=B.b[2]*kz; m[14]=0;
  m[3]=0; m[7]=0; m[11]=0; m[15]=1;
  return {m:m,s:s};
}
var IDM=new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
function tbXf(id){
  if(!hasTB) return null;
  var md=D.textbook[S.norm].modes[S.align], x=md.xf[id]; if(!x) return null;
  var Rm=[x[0],x[1],x[2],x[4],x[5],x[6],x[8],x[9],x[10]], t=[x[3],x[7],x[11]];
  var tc=[0,0,0]; for(var i=0;i<3;i++){ tc[i]=Rm[i*3]*C[0]+Rm[i*3+1]*C[1]+Rm[i*3+2]*C[2]+t[i]-C[i]; }
  var m=new Float32Array(16);
  m[0]=Rm[0];m[4]=Rm[1];m[8]=Rm[2];m[12]=tc[0];
  m[1]=Rm[3];m[5]=Rm[4];m[9]=Rm[5];m[13]=tc[1];
  m[2]=Rm[6];m[6]=Rm[7];m[10]=Rm[8];m[14]=tc[2];
  m[15]=1; return {m:m,R:Rm,t:tc};
}
function xfPoint(X,p){ if(!X) return p; var R=X.R; return [R[0]*p[0]+R[1]*p[1]+R[2]*p[2]+X.t[0], R[3]*p[0]+R[4]*p[1]+R[5]*p[2]+X.t[1], R[6]*p[0]+R[7]*p[1]+R[8]*p[2]+X.t[2]]; }
function nmat(B,Rm){ // view rotation * model rotation, column-major mat3
  var V=[B.r,B.u,B.b], M=Rm||[1,0,0,0,1,0,0,0,1], o=new Float32Array(9);
  for(var i=0;i<3;i++) for(var j=0;j<3;j++){ o[j*3+i]=V[i][0]*M[j]+V[i][1]*M[3+j]+V[i][2]*M[6+j]; }
  return o;
}
// ---------------------------------------------------------------- draw lists
function visibleLayer(id){ var L=S.layers[id]; return L && L.visible && L.opacity>0.01; }
function patientItems(){
  var out=[]; meshes.forEach(function(M){ if(visibleLayer(M.d.layer)) out.push({M:M, rgb:M.rgb, a:S.layers[M.d.layer].opacity, X:null}); }); return out;
}
function textbookItems(alpha){
  var out=[]; if(!hasTB||!S.tb.visible) return out;
  meshes.forEach(function(M){
    if(M.d.layer!=='vertebrae' && M.d.layer!=='discs') return;
    if(M.d.layer==='discs' && !visibleLayer('discs')) return;
    var X=tbXf(M.d.id); if(!X) return;
    out.push({M:M, rgb: M.d.layer==='discs'? [0.95,0.78,0.45] : TBRGB, a:alpha, X:X});
  }); return out;
}
function drawItems(items,B,VP){
  gl.uniformMatrix4fv(U.vp,false,VP.m);
  var op=[], tr=[];
  items.forEach(function(it){ (it.a>=0.999?op:tr).push(it); });
  function one(it){
    var M=it.M; gl.uniformMatrix4fv(U.model,false,it.X?it.X.m:IDM); gl.uniformMatrix3fv(U.nm,false,nmat(B,it.X?it.X.R:null));
    var hl = (M.d.level && (M.d.level===S.sel || M.d.level===S.hover)) ? (M.d.level===S.sel?1:0.5) : 0;
    gl.uniform4f(U.color,it.rgb[0],it.rgb[1],it.rgb[2],it.a); gl.uniform1f(U.hi,hl);
    gl.bindBuffer(gl.ARRAY_BUFFER,M.vb); gl.vertexAttribPointer(A.pos,3,gl.FLOAT,false,0,0);
    gl.bindBuffer(gl.ARRAY_BUFFER,M.nb); gl.vertexAttribPointer(A.nrm,3,gl.FLOAT,false,0,0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,M.ib); gl.drawElements(gl.TRIANGLES,M.idx.length,M.itype,0);
  }
  gl.depthMask(true); op.forEach(one);
  tr.forEach(function(it){ var c=xfPoint(it.X,it.M.cent); it.z=c[0]*B.b[0]+c[1]*B.b[1]+c[2]*B.b[2]; });
  tr.sort(function(a,b){ return a.z-b.z; });
  gl.depthMask(false); tr.forEach(one); gl.depthMask(true);
}
function panels(){
  var w=cv.width, h=cv.height;
  if(S.view==='sbs') return [{x:0,y:0,w:Math.floor(w/2),h:h,kind:'patient'},{x:Math.floor(w/2),y:0,w:w-Math.floor(w/2),h:h,kind:'textbook'}];
  return [{x:0,y:0,w:w,h:h,kind:S.view==='overlay'?'overlay':'patient'}];
}
var dirty=true, DPR=1;
function resize(){
  DPR=Math.min(window.devicePixelRatio||1,2);
  var r=cv.getBoundingClientRect(), W=Math.max(1,Math.round(r.width*DPR)), H=Math.max(1,Math.round(r.height*DPR));
  if(cv.width!==W||cv.height!==H){ cv.width=W; cv.height=H; ov.width=W; ov.height=H; }
  dirty=true;
}
function modeLabel(){ return (S.norm==='supine'?'lying norm':'standing norm')+', '+({best:'best fit',region:'regions matched',anchor:'anchored at '+(hasTB?D.textbook[S.norm].base:'')})[S.align]; }
function render(){
  dirty=false;
  var B=camBasis();
  gl.enable(gl.SCISSOR_TEST);
  gl.scissor(0,0,cv.width,cv.height); gl.clearColor(0.06,0.07,0.09,1); gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  ctx.setTransform(1,0,0,1,0,0); ctx.clearRect(0,0,ov.width,ov.height);
  var P=panels();
  P.forEach(function(p){
    gl.viewport(p.x,p.y,p.w,p.h); gl.scissor(p.x,p.y,p.w,p.h);
    var VP=viewProj(B,p.w,p.h); p.VP=VP; p.B=B;
    var items = p.kind==='textbook' ? textbookItems(Math.max(S.tb.opacity,0.999)) : patientItems();
    if(p.kind==='overlay') items=items.concat(textbookItems(S.tb.opacity));
    drawItems(items,B,VP);
    overlay(p,B,VP);
  });
  gl.disable(gl.SCISSOR_TEST);
  if(S.view==='sbs'){ ctx.fillStyle='#2a313b'; ctx.fillRect(Math.floor(cv.width/2)-1,0,2,cv.height); }
  window.__rendered = (window.__rendered||0)+1;
}
function project(p,B,VP,panel){
  var x=(p[0]*B.r[0]+p[1]*B.r[1]+p[2]*B.r[2]-S.panX)*VP.s, y=(p[0]*B.u[0]+p[1]*B.u[1]+p[2]*B.u[2]-S.panY)*VP.s;
  return [panel.x+panel.w/2+x, (cv.height-panel.y-panel.h)+panel.h/2-y];
}
function levelPoints(panel){
  var pts=[];
  (D.levels||[]).forEach(function(L){
    var M=byId[L.name]; if(!M) return;
    var c=[L.centroid[0]-C[0],L.centroid[1]-C[1],L.centroid[2]-C[2]];
    if(panel.kind==='textbook') c=xfPoint(tbXf(L.name),c);
    pts.push({name:L.name, c:c});
  });
  return pts;
}
function overlay(p,B,VP){
  ctx.save(); ctx.beginPath(); ctx.rect(p.x,cv.height-p.y-p.h,p.w,p.h); ctx.clip();
  var f=Math.round(11*DPR);
  ctx.font='600 '+Math.round(12*DPR)+'px system-ui,sans-serif'; ctx.textBaseline='top';
  var title = p.kind==='textbook' ? 'Textbook ('+modeLabel()+')' : p.kind==='overlay' ? 'Patient + textbook (orange: '+modeLabel()+')' : 'Patient';
  ctx.fillStyle = p.kind==='textbook' ? '#ff9f43' : '#e7eaee'; ctx.fillText(title, p.x+10*DPR, cv.height-p.y-p.h+8*DPR);
  if(S.labels && visibleLayer('vertebrae')){
    ctx.font=f+'px system-ui,sans-serif'; ctx.textBaseline='middle';
    var pts=levelPoints(p.kind==='textbook'?p:{kind:'patient'});
    var minX=1e9,maxX=-1e9; var sp=pts.map(function(q){ var s=project(q.c,B,VP,p); minX=Math.min(minX,s[0]); maxX=Math.max(maxX,s[0]); return s; });
    var lx = maxX + 28*DPR;
    pts.forEach(function(q,i){
      var s=sp[i]; var on=(q.name===S.sel||q.name===S.hover);
      ctx.strokeStyle= on?'rgba(255,159,67,.9)':'rgba(154,164,177,.35)'; ctx.lineWidth=DPR;
      ctx.beginPath(); ctx.moveTo(s[0]+4*DPR,s[1]); ctx.lineTo(lx-3*DPR,s[1]); ctx.stroke();
      ctx.fillStyle= on?'#ffb366':'#c9d1d9'; ctx.fillText(q.name, lx, s[1]);
    });
  }
  ctx.restore();
}
function loop(){ if(dirty) render(); requestAnimationFrame(loop); }
// ---------------------------------------------------------------- picking
function pick(cx,cy){
  var P=panels(), B=camBasis(), best=null, bd=26*DPR;
  P.forEach(function(p){
    var top=cv.height-p.y-p.h; if(cx<p.x||cx>p.x+p.w||cy<top||cy>top+p.h) return;
    var VP=viewProj(B,p.w,p.h);
    levelPoints(p.kind==='textbook'?p:{kind:'patient'}).forEach(function(q){
      var s=project(q.c,B,VP,p), d=Math.hypot(s[0]-cx,s[1]-cy); if(d<bd){ bd=d; best=q.name; }
    });
  });
  return best;
}
// ---------------------------------------------------------------- interaction
var ptrs={}, drag=null, moved=false;
cv.addEventListener('contextmenu',function(e){e.preventDefault();});
cv.addEventListener('pointerdown',function(e){
  cv.setPointerCapture(e.pointerId); ptrs[e.pointerId]={x:e.clientX,y:e.clientY};
  drag={x:e.clientX,y:e.clientY,pan:(e.button===2||e.button===1||e.shiftKey)}; moved=false; cv.classList.add('drag');
});
cv.addEventListener('pointermove',function(e){
  var r=cv.getBoundingClientRect();
  if(drag && ptrs[e.pointerId]){
    var ids=Object.keys(ptrs);
    if(ids.length===2){
      var a=ptrs[ids[0]], b=ptrs[ids[1]], d0=Math.hypot(a.x-b.x,a.y-b.y);
      ptrs[e.pointerId]={x:e.clientX,y:e.clientY}; a=ptrs[ids[0]]; b=ptrs[ids[1]];
      var d1=Math.hypot(a.x-b.x,a.y-b.y); if(d0>0) S.zoom=Math.max(0.2,Math.min(12,S.zoom*d1/d0)); moved=true; dirty=true; return;
    }
    var dx=e.clientX-drag.x, dy=e.clientY-drag.y; if(Math.abs(dx)+Math.abs(dy)>3) moved=true;
    drag.x=e.clientX; drag.y=e.clientY; ptrs[e.pointerId]={x:e.clientX,y:e.clientY};
    if(drag.pan){ var s=viewProj(camBasis(),cv.width/(S.view==='sbs'?2:1),cv.height).s/DPR; S.panX-=dx/s; S.panY+=dy/s; }
    else { S.yaw-=dx*0.008; S.pitch=Math.max(-1.45,Math.min(1.45,S.pitch+dy*0.008)); }
    dirty=true; return;
  }
  var h=pick((e.clientX-r.left)*DPR,(e.clientY-r.top)*DPR);
  var tip=document.getElementById('tip');
  if(h){ tip.style.display='block'; tip.textContent=h; tip.style.left=(e.clientX-r.left+12)+'px'; tip.style.top=(e.clientY-r.top+10)+'px'; } else tip.style.display='none';
  if(h!==S.hover){ S.hover=h; dirty=true; if(!S.sel) inspector(h); }
});
function up(e){
  var r=cv.getBoundingClientRect();
  if(drag && !moved && Object.keys(ptrs).length===1){ var h=pick((e.clientX-r.left)*DPR,(e.clientY-r.top)*DPR); S.sel=h; inspector(h); dirty=true; }
  delete ptrs[e.pointerId]; if(!Object.keys(ptrs).length){ drag=null; cv.classList.remove('drag'); }
}
cv.addEventListener('pointerup',up); cv.addEventListener('pointercancel',up);
cv.addEventListener('wheel',function(e){ e.preventDefault(); S.zoom=Math.max(0.2,Math.min(12,S.zoom*Math.exp(-e.deltaY*0.0015))); dirty=true; },{passive:false});
window.addEventListener('resize',resize);
window.addEventListener('keydown',function(e){ if(e.key==='r'||e.key==='R') cam('reset'); if(e.key==='Escape'){ S.sel=null; inspector(null); dirty=true; } });
function cam(c){
  if(c==='side'){S.yaw=-Math.PI/2;S.pitch=0;} else if(c==='front'){S.yaw=0;S.pitch=0;} else if(c==='back'){S.yaw=Math.PI;S.pitch=0;}
  else if(c==='q34'){S.yaw=-Math.PI/4;S.pitch=0.18;} else {S.yaw=-Math.PI/2;S.pitch=0;S.zoom=1;S.panX=0;S.panY=0;}
  dirty=true;
}
document.querySelectorAll('#cams button').forEach(function(b){ b.onclick=function(){ cam(b.getAttribute('data-c')); }; });
function segctl(id,key){
  var el=document.getElementById(id);
  function sync(){ el.querySelectorAll('button').forEach(function(b){ b.classList.toggle('on', b.getAttribute('data-v')===S[key]); }); }
  el.querySelectorAll('button').forEach(function(b){ b.onclick=function(){ S[key]=b.getAttribute('data-v'); sync(); dirty=true; inspector(S.sel||S.hover); angles(); }; if(!hasTB && key!=='view' ) b.disabled=true; if(!hasTB && key==='view' && b.getAttribute('data-v')!=='patient') b.disabled=true; });
  sync();
}
segctl('view','view'); segctl('align','align'); segctl('norm','norm');
// layers
(function(){
  var host=document.getElementById('layers'), rows=[];
  (D.layers||[]).forEach(function(l){ rows.push({id:l.id,label:l.label,color:l.color,st:S.layers[l.id]}); });
  if(hasTB) rows.splice(1,0,{id:'__tb',label:'Textbook reference',color:'#ff9f43',st:S.tb});
  rows.forEach(function(r){
    var d=document.createElement('div'); d.className='layer'; d.setAttribute('data-id',r.id);
    var n=(D.meshes||[]).filter(function(m){return m.layer===r.id;}).length;
    d.innerHTML='<input type="checkbox" '+(r.st.visible?'checked':'')+'><span class="sw" style="background:'+r.color+'"></span><span>'+esc(r.label)+(n>1?' <span class="muted">('+n+')</span>':'')+'</span><input type="range" min="0" max="100" value="'+Math.round(r.st.opacity*100)+'" title="opacity">';
    var cb=d.querySelector('input[type=checkbox]'), rg=d.querySelector('input[type=range]');
    cb.onchange=function(){ r.st.visible=cb.checked; dirty=true; };
    cb.onclick=function(){ r.st.visible=cb.checked; dirty=true; };
    rg.oninput=function(){ r.st.opacity=rg.value/100; dirty=true; };
    host.appendChild(d);
  });
  var lb=document.getElementById('labels'); lb.onchange=function(){ S.labels=lb.checked; dirty=true; };
})();
// ---------------------------------------------------------------- panels: QC, inspector, angles
function qcBanner(){
  var q=D.qc||{status:'pass',checks:[]}, el=document.getElementById('qc'), b=document.getElementById('qcbadge');
  b.className='badge b-'+q.status; b.textContent='QC: '+q.status;
  el.className='s-'+q.status;
  var flagged=q.checks.filter(function(c){return c.status==='warn'||c.status==='review';});
  var info=q.checks.filter(function(c){return c.status==='info';});
  var html='<span class="badge b-'+q.status+'">'+esc(q.status)+'</span><div>';
  if(!flagged.length) html+='<div>No scan problems flagged. '+esc((q.checks.filter(function(c){return c.id==='coverage';})[0]||{}).message||'')+'</div>';
  else html+='<ul>'+flagged.map(function(c){return '<li><b class="'+(c.status==='review'?'':'flag')+'" style="'+(c.status==='review'?'color:#f85149':'')+'">'+esc(c.status)+'</b> '+esc(c.message)+'</li>';}).join('')+'</ul>';
  html+='<div id="qcmore" style="display:none"><ul>'+info.concat(q.checks.filter(function(c){return c.status==='pass';})).map(function(c){return '<li class="muted">'+esc(c.status)+': '+esc(c.message)+'</li>';}).join('')+'</ul></div></div>';
  html+='<button class="btn" id="qct">Details</button>';
  el.innerHTML=html;
  document.getElementById('qct').onclick=function(){ var m=document.getElementById('qcmore'); m.style.display=m.style.display==='none'?'block':'none'; };
}
var LV={}; (D.levels||[]).forEach(function(l){ LV[l.name]=l; });
function inspector(name){
  var el=document.getElementById('insp');
  if(!name||!LV[name]){ el.innerHTML='<div class="empty">Click or hover a vertebra.</div>'; return; }
  var L=LV[name], md=hasTB?D.textbook[S.norm].modes[S.align]:null, off=md?md.offsets[name]:null, tt=md?md.tilt_deg[name]:null;
  var rows=[
    ['Region', L.region],
    ['Volume', fmt(L.volume_mm3/1000,1)+' cm³ ('+L.voxels+' vox)'],
    ['Size H × W × D', fmt(L.height_mm)+' × '+fmt(L.width_mm)+' × '+fmt(L.depth_mm)+' mm'],
    ['Sagittal tilt', fmt(L.tilt_sagittal_deg)+'°'+(tt!==null&&tt!==undefined?' <span class="muted">(textbook '+fmt(tt)+'°, diff '+sgn(L.tilt_sagittal_deg-tt)+'°)</span>':'')],
    ['Coronal tilt', sgn(L.tilt_coronal_deg)+'° <span class="muted">(+ = top to patient right)</span>'],
  ];
  if(off){ rows.push(['vs textbook', 'forward '+sgn(off.anterior_mm)+' · right '+sgn(off.lateral_mm)+' · up '+sgn(off.superior_mm)+' mm<br><span class="muted">distance '+fmt(off.distance_mm)+' mm ('+esc(modeLabel())+')</span>']); }
  rows.push(['Tilt source', esc(L.up_axis_source)]);
  rows.push(['Centre (RAS)', L.centroid.map(function(v){return fmt(v);}).join(', ')+' mm']);
  if(L.qc_flags&&L.qc_flags.length) rows.push(['QC', '<span class="flag">'+esc(L.qc_flags.join(', '))+'</span>']);
  el.innerHTML='<div style="font-size:15px;font-weight:600;margin-bottom:4px">'+esc(name)+(name===S.sel?' <span class="muted" style="font-size:11px">(selected · Esc to clear)</span>':'')+'</div><table>'+rows.map(function(r){return '<tr><th>'+r[0]+'</th><td>'+r[1]+'</td></tr>';}).join('')+'</table>';
}
function angles(){
  var a=D.angles||{}, el=document.getElementById('angles'), N=(D.norms||{})[S.norm]||{};
  var names={cervical_lordosis:'Neck lordosis',thoracic_kyphosis:'Mid-back kyphosis',lumbar_lordosis:'Low-back lordosis'};
  var h='<table><tr><th></th><th>Patient</th><th>Norm ('+(S.norm==='supine'?'lying':'standing')+')</th><th>Std range</th></tr>';
  Object.keys(names).forEach(function(k){ var v=a[k]||{}; var rg=(D.normal_ranges||{})[k];
    h+='<tr><td>'+names[k]+' <span class="muted">'+esc(v.span||'')+'</span></td><td class="num">'+(v.value_deg===null||v.value_deg===undefined?'<span class="muted">n/a</span>':fmt(v.value_deg)+'°')+'</td><td class="num">'+fmt(N[k],0)+'°</td><td class="num">'+(rg?rg[0]+'–'+rg[1]+'°':'')+'</td></tr>'; });
  h+='</table>';
  if(a.coronal) h+='<div class="muted" style="margin-top:4px">Coronal: max sideways deviation '+sgn(a.coronal.max_lateral_deviation_mm)+' mm at '+esc(a.coronal.at)+'; tilt range '+fmt(a.coronal.coronal_tilt_range_deg)+'°.</div>';
  if(hasTB){ var md=D.textbook[S.norm].modes[S.align]; h+='<div class="muted" style="margin-top:4px">Textbook fit RMS '+fmt(md.rms_mm)+' mm ('+esc(modeLabel())+').</div>'; }
  el.innerHTML=h;
}
function scan(){
  var s=D.series||{};
  document.getElementById('sub').textContent=(s.voxel_mm||[]).map(function(v){return fmt(v,2);}).join('×')+' mm';
  var tags=[s.orientation,s.contrast].filter(function(x){return !!x;}); document.getElementById('scan').innerHTML=esc(s.description||'')+(tags.length?' ('+esc(tags.join(', '))+')':'')+'<br>'+esc((s.shape||[]).join('×'))+' voxels, '+(s.voxel_mm||[]).map(function(v){return fmt(v,2);}).join(' × ')+' mm<br>'+meshes.length+' meshes, '+meshes.reduce(function(a,m){return a+m.d.nt;},0)+' triangles';
  document.getElementById('foot').textContent=(D.generator||'')+' · RAS mm · textbook = patient vertebrae re-posed onto normative curves (one continuous chain, no sideways curve or rotation).';
}
qcBanner(); angles(); scan(); resize(); cam('side'); requestAnimationFrame(loop);
window.__viewer={state:S, errors:errs, render:function(){render();}, select:function(n){ S.sel=n; inspector(n); dirty=true; }};
})();
</script>
</body>
</html>
"""


def render_viewer(data_json: str, title: str = "Spine 3D") -> str:
    safe = data_json.replace("</", "<\\/").replace("<!--", "\\u003c!--")
    return TEMPLATE.replace("__TITLE__", _html.escape(title)).replace("__DATA__", safe)
