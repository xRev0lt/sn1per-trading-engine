export default function(component) {
  const host=component.parentElement.querySelector('.brain');
  if (!host) return;
  if (!host.controller) host.controller = createBrain(host);
  host.controller.update(component.data || {});
}

function createBrain(host) {
  const NS='http://www.w3.org/2000/svg', svg=host.querySelector('svg'),
    nodeRoot=host.querySelector('.brain-nodes'), edgeRoot=host.querySelector('.brain-edges'),
    tip=host.querySelector('.brain-tip'), nodes=new Map(), edges=new Map(), slots=new Map();
  let current={}, selected=null;
  const number=(v, signed=false)=>v==null?'—':typeof v==='number'?(signed&&v>0?'+':'')+v.toFixed(Math.abs(v)>10?1:3):String(v);
  function el(name,attrs={}){const item=document.createElementNS(NS,name);for(const[k,v]of Object.entries(attrs))item.setAttribute(k,v);return item;}
  function attr(element,key,value){if(element.getAttribute(key)!==String(value))element.setAttribute(key,value);}
  function text(element,value){if(element.textContent!==value)element.textContent=value;}
  function inspect(id){
    const n=current.nodes?.find(n=>n.id===id);if(!n)return;
    let lines=[n.label];
    if(n.kind==='feature')lines.push('Raw: '+number(n.value),'Transformed: '+number(n.transformed),'Group: '+n.group);
    if(n.kind==='model')lines.push('Net SHAP: '+number(n.value,true),'Bias: '+number(n.base,true),'Raw margin: '+number(n.raw_margin,true),'Probability: '+number(n.probability));
    else lines.push('LONG contribution: '+number(n.long,true),'SHORT contribution: '+number(n.short,true));
    lines.push('Prediction: '+(current.prediction_id||'unavailable'));
    text(tip,lines.join('\n'));tip.hidden=false;
  }
  function createNode(n){
    const g=el('g',{'data-id':n.id,tabindex:0,role:'button'});
    const shape=el(n.kind==='contribution'?'circle':'rect');g.append(shape);
    const label=el('text'),detail=el('text',{'class':'detail'}),other=el('text',{'class':'detail short-value'});
    g.append(label,detail,other);
    g.onmouseenter=()=>inspect(n.id);g.onmouseleave=()=>{if(!selected)tip.hidden=true;};
    g.onfocus=()=>inspect(n.id);g.onblur=()=>{if(!selected)tip.hidden=true;};
    g.onclick=()=>{selected=selected===n.id?null:n.id;refreshSelection();if(selected)inspect(selected);else tip.hidden=true;};
    g.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();g.onclick();}if(e.key==='Escape'){selected=null;tip.hidden=true;refreshSelection();}};
    nodeRoot.append(g);return {g,shape,label,detail,other};
  }
  function refreshSelection(){for(const[id,item]of nodes)item.g.classList.toggle('selected',id===(selected||current.selected_id));}
  function update(data){
    const start=performance.now();current=data;
    const frozen=data.status!=='ONLINE'||data.mode!=='LIVE';
    attr(host,'data-frozen',frozen);attr(host,'data-available',!!data.available);
    attr(host,'data-prediction-id',data.prediction_id||'');
    text(host.querySelector('.brain-state'),data.mode&&data.mode!=='LIVE'?data.mode+' · '+data.status:data.status||'UNAVAILABLE');
    text(host.querySelector('.brain-focus'),data.available?`TOP ${data.focus_count} / ${data.feature_count} SENSORS`:'AWAITING STORED EXPLANATION');
    const empty=host.querySelector('.brain-empty');empty.hidden=!!data.available;text(empty,data.reason||'Explanation unavailable');
    nodeRoot.style.visibility=edgeRoot.style.visibility=data.available?'visible':'hidden';
    if(!data.available){
      tip.hidden=true;
      for(const path of edges.values())for(const animation of path.getAnimations())animation.cancel();
      host.dataset.updateMs=performance.now()-start;
      return;
    }
    const next=new Map((data.nodes||[]).map(n=>[n.id,n]));
    const featureIds=(data.nodes||[]).filter(n=>n.kind==='feature').map(n=>n.id);
    for(const id of slots.keys())if(!featureIds.includes(id))slots.delete(id);
    for(const id of featureIds)if(!slots.has(id)){let i=0;while([...slots.values()].includes(i))i++;slots.set(id,i);}
    const positions=new Map();
    for(const n of next.values()){
      let x,y,w=194,h=33;
      if(n.kind==='feature'){x=12;y=45+slots.get(n.id)*38;}
      else if(n.kind==='group'){x=254;y=43+n.index*35;w=170;h=31;}
      else if(n.kind==='contribution'){const angle=(-135+n.index*40)*Math.PI/180;x=666+94*Math.cos(angle);y=192+94*Math.sin(angle);w=0;h=0;}
      else{x=923;y=n.side==='LONG'?110:239;w=200;h=65;}
      positions.set(n.id,{x,y,w,h});
      let item=nodes.get(n.id);if(!item){item=createNode(n);nodes.set(n.id,item);}
      const {g,shape,label,detail,other}=item;
      attr(g,'class','node '+n.kind+' '+(n.side||'').toLowerCase());attr(g,'transform',`translate(${x},${y})`);attr(g,'aria-label',n.label);
      if(n.kind==='contribution'){
        attr(shape,'r',4+Math.min(7,Math.abs(n.long||0)+Math.abs(n.short||0))*2);
        shape.style.stroke=Math.abs(n.long||0)>=Math.abs(n.short||0)?'#3bd6a1':'#f77788';
        shape.style.opacity=n.long==null&&n.short==null?'.25':'1';
        text(label,'');text(detail,'');text(other,'');
      } else {
        for(const[k,v]of Object.entries({width:w,height:h,rx:n.kind==='model'?9:6}))attr(shape,k,v);
        attr(label,'x',10);attr(label,'y',n.kind==='model'?20:13);
        text(label,n.label.replaceAll('_',' ').slice(0,26));
        attr(detail,'x',10);attr(detail,'y',n.kind==='model'?47:26);
        attr(other,'x',w/2+6);attr(other,'y',26);
        if(n.kind==='feature'){text(detail,'L '+number(n.long,true));text(other,'S '+number(n.short,true));attr(detail,'class','detail long-value');}
        else if(n.kind==='group'){text(detail,'L '+number(n.long,true));text(other,'S '+number(n.short,true));attr(detail,'class','detail long-value');}
        else {text(detail,number(n.value,true)+' SHAP');text(other,'');}
      }
    }
    for(const[id,item]of nodes)if(!next.has(id)){item.g.remove();nodes.delete(id);}
    const maxima={LONG:1e-9,SHORT:1e-9};for(const e of data.edges||[])maxima[e.side]=Math.max(maxima[e.side],Math.abs(e.value));
    const nextEdges=new Set();
    for(const e of data.edges||[]){
      const a=positions.get(e.source),b=positions.get(e.target);if(!a||!b)continue;nextEdges.add(e.id);
      let path=edges.get(e.id);if(!path){path=el('path',{'data-id':e.id});edgeRoot.append(path);edges.set(e.id,path);}
      const offset=e.side==='LONG'?-2:2,x1=a.x+a.w,y1=a.y+a.h/2+offset,x2=b.x,y2=b.y+b.h/2+offset;
      const magnitude=Math.abs(e.value)/maxima[e.side];
      attr(path,'d',`M${x1} ${y1} C${x1+(x2-x1)*.48} ${y1} ${x2-(x2-x1)*.48} ${y2} ${x2} ${y2}`);
      attr(path,'stroke',e.side==='LONG'?'#3bd6a1':'#f77788');attr(path,'stroke-width',.6+3*magnitude);attr(path,'opacity',.07+.58*magnitude);
      const changed=path.dataset.value!==String(e.value);path.dataset.value=e.value;
      attr(path,'class','edge'+(e.value<0?' opposes':''));
      if(frozen||matchMedia('(prefers-reduced-motion: reduce)').matches){
        for(const animation of path.getAnimations())animation.cancel();
      }else if(changed&&magnitude>.35&&e.source.startsWith('core:')){
        for(const animation of path.getAnimations())animation.cancel();
        path.animate([{strokeDashoffset:0},{strokeDashoffset:e.value<0?32:-32}],{duration:900,iterations:2});
        attr(path,'stroke-dasharray',e.value<0?'2 6':'4 12');
      }
    }
    for(const[id,path]of edges)if(!nextEdges.has(id)){path.remove();edges.delete(id);}
    text(host.querySelector('.core-lead'),data.core?.lead||'');text(host.querySelector('.core-evidence'),data.core?.evidence||'');
    text(host.querySelector('.core-forces'),(data.core?.forces||[]).join(' · '));
    if(selected&&!next.has(selected)){selected=null;tip.hidden=true;}
    if(selected)inspect(selected);else tip.hidden=true;
    refreshSelection();host.dataset.updateMs=performance.now()-start;host.dataset.svgNodes=svg.querySelectorAll('*').length;
  }
  return {update};
}
