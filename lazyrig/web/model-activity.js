'use strict';
(() => {
  const panel=document.querySelector('#model-activity'), select=document.querySelector('#lram-model');
  if(!panel||!select)return;
  const tiles=document.querySelector('#lram-tiles'), glow=document.querySelector('#lram-glow');
  const legend=document.querySelector('#lram-legend'), counts=document.querySelector('#lram-counts');
  const core=document.querySelector('#lram-number'), phase=document.querySelector('#lram-phase');
  const note=document.querySelector('#lram-note'), geometry=document.querySelector('.lram-figure');
  const kicker=panel.querySelector('#lram-kicker'), hint=panel.querySelector('#lram-hint');
  const badge=panel.querySelector('#lram-state'), device=panel.querySelector('#lram-device');
  const ns='http://www.w3.org/2000/svg', rad=Math.sqrt(3), tau=2*Math.PI;
  const reduced=matchMedia('(prefers-reduced-motion: reduce)');
  let models=[], resident={}, view=false, connected=true, inFrame=false, picked='', signature='', revision=0;
  let timer=0, controller=null, loading=false, lastPlan=null;
  let baseline=null, baselinePass=0, eventSerial=0, defaultChosen=false;
  const counters=new Map();
  const overlays=new Map(), locations=new Map(), fades=new Map(), seen=new Map(), typeMarkers=new Map();
  const measuredEnvelopes=new Map(), held=new Map();
  let expiryTimer=0;
  let visionCount=0, currentPass=0;
  const isDecode=key=>key.startsWith('text:')||key.startsWith('bank:');
  const isVision=key=>key==='vision_encode'||key.startsWith('vision:');
  const noun=(n,s)=>n+' '+s+(n===1?'':'s');
  const element=(tag,attrs)=>{const a=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))a.setAttribute(k,v);return a;};
  const replace=(el,s)=>{if(el.textContent!==s)el.textContent=s;};
  function shape(n) {
    if(!n)return [];
    let raw=[], radius;
    if(n<17){
      radius=Math.min(19,120/n+9);
      raw=Array.from({length:n},(_,i)=>({x:129*Math.sin(i*tau/n),y:-129*Math.cos(i*tau/n)}));
    }else{
      const h=Math.sqrt(n*1.5*rad/Math.PI/(1-.36**2)), median=h*.68, reach=Math.ceil(h)+4;
      const pairs=[];
      for(let q=0;q<=reach;q++)for(let r=-reach;r<=reach;r++){
        if(q===0&&r<=0)continue;
        const x=1.5*q,y=rad*(r+q/2);
        pairs.push({x,y,score:Math.abs(Math.hypot(x,y)-median),a:Math.abs(Math.atan2(y,x))});
      }
      pairs.sort((a,b)=>a.score-b.score||a.a-b.a);
      const points=pairs.slice(0,Math.floor(n/2)).flatMap(c=>[c,{x:-c.x,y:-c.y}]);
      if(n%2)points.push(pairs[Math.floor(n/2)]);
      const ax=Math.max(1,...points.map(c=>c.x)), bx=Math.max(1,...points.map(c=>-c.x));
      const ay=Math.max(1,...points.map(c=>c.y)), by=Math.max(1,...points.map(c=>-c.y));
      radius=.82*Math.min(180/(Math.max(ax,bx)+.82),169/(Math.max(ay,by)+.82*rad/2));
      const ox=180-radius,oy=169-radius*rad/2;
      raw=points.map(c=>({x:c.x*ox/(c.x>=0?ax:bx),y:c.y*oy/(c.y>=0?ay:by)}));
      raw.sort((a,b)=>((Math.atan2(a.x,-a.y)+tau*1.25)%tau)-((Math.atan2(b.x,-b.y)+tau*1.25)%tau)||
                      Math.hypot(b.x,b.y)-Math.hypot(a.x,a.y));
    }
    return raw.map(c=>Array.from({length:6},(_,i)=>{
      const angle=i*tau/6;return (300+c.x+radius*Math.cos(angle)).toFixed(1)+','+(203+c.y+radius*Math.sin(angle)).toFixed(1);
    }).join(' '));
  }
  function stopDecode(){
    clearTimeout(expiryTimer);expiryTimer=0;
    for(const state of held.values()){
      state.shell.removeAttribute('data-held');
      state.out?.cancel();
    }
    held.clear();
  }
  function stopFades(){
    stopDecode();
    for(const animation of fades.values())animation.cancel();
    fades.clear();
  }
  reduced.addEventListener('change',stopFades);
  function paintPlan(plan){
    lastPlan=plan;stopFades();overlays.clear();locations.clear();typeMarkers.clear();
    measuredEnvelopes.clear();visionCount=0;currentPass=0;
    const base=document.createDocumentFragment(), pulses=document.createDocumentFragment(), keys=document.createDocumentFragment();
    const groups=plan.groups||[], total=plan.block_count+plan.bank_count+plan.component_count;
    const stride=Math.max(1,Math.ceil(total/224));
    const cells=groups.flatMap(g=>Array.from({length:Math.ceil(g.count/stride)},(_,i)=>({
      ...g, indices:g.indices?.slice(i*stride,(i+1)*stride)||[]
    })));
    // A one-block draft used to have a second, summary-only tile. Keep
    // that slot empty so removing the duplicate cannot reflow the model.
    const draftIndex=cells.findIndex(g=>g.kind==='mtp'&&g.role==='block'&&g.count===1&&g.cell==='mtp_draft');
    const emptySlot=draftIndex<0?-1:draftIndex+1;
    const points=shape(cells.length+Number(emptySlot>=0));
    if(emptySlot>=0)points.splice(emptySlot,1);
    const kinds=new Set();
    cells.forEach((g,i)=>{
      const baseTile=element('polygon',{points:points[i],class:'lram-tile','data-kind':g.kind});
      base.append(baseTile);
      if(g.kind==='vision')visionCount+=g.indices.length;
      const family=['bank','vision'].includes(g.kind)?g.kind:'text';
      for(const id of g.indices)locations.set(family+':'+id,{kind:g.kind,points:points[i]});
      if(g.cell){
        const el=element('polygon',{points:points[i],class:'lram-light','data-kind':g.kind,'data-cell':g.cell});
        overlays.set(g.cell,el);pulses.append(el);
      }
      if(!kinds.has(g.kind)){
        kinds.add(g.kind);const item=document.createElement('li');item.dataset.kind=g.kind;
        const mark=document.createElement('i');typeMarkers.set('type:'+g.kind,mark);
        item.append(mark,g.label);keys.append(item);
      }
    });
    tiles.replaceChildren(base);glow.replaceChildren(pulses);legend.replaceChildren(keys);
    legend.hidden=!kinds.size;
    const image=models.find(m=>m.id===picked)?.task==='text-to-image';
    replace(kicker,image?'Image pipeline':'Model layout');
    const layers=[plan.block_count?noun(plan.block_count,'block'):'',plan.bank_count?noun(plan.bank_count,'expert bank'):''].filter(Boolean);
    const stages=plan.component_count?noun(plan.component_count,'component stage'):'';
    const inventory=[...layers,stages].filter(Boolean).join(' \u00b7 ');
    const summary=image?inventory:layers.join(' \u00b7 ')||stages;
    replace(counts,summary||'Layout unavailable');
    const description=inventory+(stride>1?' \u00b7 grouped cells':'');
    counts.title=description;
    replace(document.querySelector('#lram-map-desc'),description||'Architecture not available');
  }
  function allowed(){return view&&connected&&inFrame&&!document.hidden&&Boolean(picked);}
  async function getPath(suffix, signal) {
    const clientKey=sessionStorage.getItem('lazyrig.key')||'';
    const result=await fetch('/api/models/'+encodeURIComponent(picked)+'/'+suffix,
       {signal,cache:'no-store',headers:clientKey?{Authorization:'Bearer '+clientKey}:{}});
    if(!result.ok)throw Error('Model view unavailable');
    return await result.json();
  }
  function release(key,state){
    state.shell.removeAttribute('data-held');
    state.out=state.shell.animate([{opacity:1},{opacity:0}],
      {duration:reduced.matches?1:state.decay,easing:'linear',fill:'backwards'});
    state.out.onfinish=()=>{
      if(held.get(key)!==state || !state.out)return;
      held.delete(key);
    };
  }
  function scheduleExpiry(){
    clearTimeout(expiryTimer);expiryTimer=0;
    const now=performance.now();
    let next=Infinity;
    for(const [key,state] of held){
      if(state.out)continue;
      if(state.until<=now)release(key,state);
      else next=Math.min(next,state.until);
    }
    if(next<Infinity)expiryTimer=setTimeout(scheduleExpiry,Math.max(1,Math.ceil(next-now)));
  }
  function extend(key,node,shell,age){
    let state=held.get(key);
    const lease=state?.lease??320;
    if(age>=lease)return; // Late responses cannot restart old activity.
    if(!state){
      state={shell,lease,decay:180,out:null};
      held.set(key,state);
    }else if(state.out){
      state.out.onfinish=null;
      state.out.cancel();
      state.out=null;
    }
    if(!shell.hasAttribute('data-held'))shell.setAttribute('data-held','');
    // Keep brightness independent of snapshots. Only measured work renews
    // this deadline, and the complete hold + fade never exceeds one second.
    state.until=performance.now()+lease-Math.max(0,age);
  }
  function flash(key,age){
    if(!allowed())return;
    const typeOnly=typeMarkers.has(key);
    let node=typeMarkers.get(key)||overlays.get(key);
    if(!node && locations.has(key)){
      const loc=locations.get(key);
      node=element('polygon',{points:loc.points,class:'lram-light','data-kind':loc.kind,'data-cell':key});
      overlays.set(key,node);
      if(isDecode(key)){
        const shell=element('g',{class:'lram-envelope','data-envelope':key});
        // Display phase only. Named work still owns the envelope and its expiry.
        let seed=2166136261;
        for(let i=0;i<key.length;i++)seed=Math.imul(seed^key.charCodeAt(i),16777619);
        seed=Math.imul(seed^(seed>>>16),0x85ebca6b);
        seed=(seed^(seed>>>13))>>>0;
        const cycle=172+(seed%137);
        shell.style.setProperty('--lram-fade-cycle',cycle+'ms');
        shell.style.setProperty('--lram-fade-phase',-((seed>>>9)%cycle)+'ms');
        measuredEnvelopes.set(key,shell);
        shell.append(node);glow.append(shell);
      }else glow.append(node);
    }
    if(!node||typeof node.animate!=='function')return;
    const shell=measuredEnvelopes.get(key);
    if(shell){extend(key,node,shell,age);return;}
    if(fades.has(key)&&!typeOnly&&!isVision(key)){
      fades.get(key).cancel();
    }else if(fades.has(key))return;
    const vision=isVision(key);
    const a=node.animate(typeOnly?[{opacity:1,transform:'scale(1.35)'},{opacity:.68,transform:'scale(1)'}]
      : [{opacity:.96},{opacity:0}],{duration:reduced.matches?330:(vision?2600:430),
        delay:0,easing:reduced.matches?'steps(1,end)':(vision?'ease-in-out':'ease-out')});
    fades.set(key,a);a.onfinish=()=>{if(fades.get(key)===a)fades.delete(key);};
  }
  function showNote(text,fallback=''){
    replace(note,text);
    note.hidden=!text;
    replace(hint,text?'':fallback);
    hint.hidden=Boolean(text)||!fallback;
  }
  function showContext(row,active){
    const model=models.find(m=>m.id===picked);
    const effective=model?.effective_placement;
    const target=row.resident?effective?.target:
      model?.placement?.mode==='auto'?'Automatic':model?.placement?.devices?.join(' + ')||model?.device;
    const state=row.resident?(active?'Generating':'Loaded'):
      row.worker_state==='loading'?'Loading':row.worker_state==='unloading'?'Unloading':
      row.worker_state==='disabled'?'Disabled':model?.unavailable_reason?'Unavailable':'Unloaded';
    if(badge.textContent!==state){
      replace(badge,state);
      badge.dataset.state=state;
    }
    replace(device,target||'');
    const caption=row.resident?'Loaded device':'Configured placement';
    if(device.title!==caption)device.title=caption;
    showNote(activityNote(row),stateNotes[state]);
  }
  const stateNotes={
    Loaded:'No recent activity.',Generating:'Waiting for activity details.',
    Unloaded:'Load this model to see activity.',Unavailable:'Check the model files and location.',
    Disabled:'Enable this model to see activity.',Loading:'Loading this model.',Unloading:'Unloading this model.'
  };

  function activityNote(row){
    // Missing worker, idle and missing observations are not capability checks.
    if(!row.resident||!lastPlan||loading)return '';
    if(row.block_reporting)return row.active?'Each lit cell shows a component active in this request.':'Named work reported on the last run.';
    if(row.component_reporting)return row.request_activity?'Denoising progress from the image pipeline.':'Named model component activity.';
    if(row.named_slots>0&&row.published_slots===0)return 'Received names outside the verified layout.';
    if(row.request_activity===true&&row.gpu_activity_status==='request')return 'Request progress only. This worker does not report named blocks.';
    if(row.native===true&&row.gpu_activity_status==='embeddings_only')return 'This worker reports component activity only.';
    if(row.gpu_activity_status==='pipeline')return 'This pipeline does not report block activity.';
    return '';
  }
  function pendingRow(){
    const model=models.find(m=>m.id===picked);
    const state=model?.enabled===false?'disabled':resident[picked];
    return {resident:state==='loaded',worker_state:state};
  }
  function render(row){
    const isResident=Boolean(row.resident);
    panel.dataset.resident=String(isResident);
    const reporting=row.native===true||row.request_activity===true;
    panel.dataset.active=String(isResident&&reporting&&row.active===true);
    if(!isResident)stopFades();
    if(isResident&&row.native&&Number.isInteger(row.named_slots)){
      note.title=`${row.named_slots} distinct native slots, ${row.ir_matched_slots} matched to graph names, ${row.published_slots} displayed`;
    }else note.removeAttribute('title');
    if(isResident&&row.active&&Number.isSafeInteger(row.pass_sequence)&&row.pass_sequence!==currentPass){
      if(currentPass){
        stopDecode();
        for(const [key,animation] of fades){
          if(isVision(key)){animation.cancel();fades.delete(key);}
        }
      }
      currentPass=row.pass_sequence;
    }
    let number=isResident?'Loaded':'Off', status=isResident?'No recent activity':'Unloaded';
    if(!isResident){
      if(row.worker_state==='loading'||row.worker_state==='unloading'){
        number='';status=row.worker_state==='loading'?'Loading':'Unloading';
      }else if(row.worker_state==='disabled')status='Disabled';
    }else if(reporting){
      if(Number.isInteger(row.output_tokens)&&row.output_tokens>0){
        number=String(row.output_tokens);
        status=row.active?'output tokens':'output tokens \u00b7 last run';
      }else if(Number.isInteger(row.step)&&Number.isInteger(row.steps)){
        number=row.step+'/'+row.steps;
        status=row.active?'denoising steps':'denoising \u00b7 last run';
      }else if(row.active){
        number='Running';status=row.phase==='image'?'Image generation':'Before first token';
      }
      let renewed=false;
      for(const event of row.cell_events||[]){
        if(event.age_ms<=1000&&event.sequence!==seen.get(event.id)){
          seen.set(event.id,event.sequence);
          const decode=isDecode(event.id);
          if(decode&&!row.active)continue;
          flash(event.id,event.age_ms);
          renewed||=decode;
        }
      }
      if(row.active===false&&held.size){
        const now=performance.now();
        for(const state of held.values())state.until=Math.min(state.until,now);
        renewed=true;
      }
      if(renewed)scheduleExpiry();
    }
    replace(core,number);replace(phase,status);
    showContext(row,isResident&&reporting&&row.active===true);
  }
  function schedule(ms){
    clearTimeout(timer);
    timer=0;if(allowed())timer=setTimeout(poll,ms);
  }
  async function poll(){
    timer=0;
    if(!allowed()||controller)return;
    const current=revision, signalOwner=new AbortController();controller=signalOwner;
    const deadline=setTimeout(()=>signalOwner.abort(),5000);
    let next=1000;
    try{
      if(!lastPlan){
        loading=true;render(pendingRow());
        const plan=await getPath('map',signalOwner.signal);
        if(current!==revision||!allowed())return;
        paintPlan(plan);loading=false;
      }
      const requestStart=performance.now();
      const row=await getPath('activity',signalOwner.signal);
      const responseAge=performance.now()-requestStart;
      if(current!==revision||!allowed())return;
      if(row.changing_pass||responseAge>1000){
        resetSignal();
        render(pendingRow());
        next=125;return;
      }
      const marks=row.marks||[];
      const sameWorker=baseline===row.worker;
      const samePass=sameWorker&&baselinePass===row.pass_sequence;
      if(baseline && (!sameWorker||!samePass)){stopFades();seen.clear();currentPass=0;}
      // A replacement can have different graph metadata under the same alias.
      if(!sameWorker&&baseline&&row.worker){
        resetSignal();lastPlan=null;
        render({resident:true});next=0;return;
      }
      const newAfterUnload=baseline===''&&Boolean(row.worker);
      const events=[];
      for(const [id,count] of marks){
        const previous=samePass?(counters.get(id)||0):0;
        if((sameWorker||newAfterUnload)&&count!==previous){
          events.push({id,sequence:++eventSerial,age_ms:responseAge});
        }
      }
      if(events.some(e=>e.id.startsWith('vision:'))){
        events.push({id:'vision_encode',sequence:++eventSerial,age_ms:responseAge});
      }
      baseline=row.worker||(row.resident?null:'');
      baselinePass=row.pass_sequence||0;
      counters.clear();for(const [id,count] of marks)counters.set(id,count);
      row.cell_events=events;
      row.block_reporting=marks.some(([id])=>isDecode(id)||id.startsWith('vision:'));
      row.component_reporting=marks.length>0;
      render(row);
      next=row.resident?(row.active?125:250):500;
    } catch {
      if(current===revision&&allowed()){
        loading=false;resetSignal();
        const pending=pendingRow();
        render(pending);
        showNote('Activity unavailable. Reconnecting…');
        next=1800;
      }
    } finally {
      clearTimeout(deadline);
      if(controller===signalOwner)controller=null;
      if(current===revision)schedule(next);
    }
  }
  function resetSignal(){
    baseline=null;baselinePass=0;currentPass=0;
    counters.clear();seen.clear();stopFades();
  }
  function cancel(){
    clearTimeout(timer);timer=0;
    controller?.abort();controller=null;
    revision++;resetSignal();
  }
  function refreshControls(){
    for(const button of document.querySelectorAll('[data-lram-toggle]')){
      const yes=button.dataset.lramToggle===picked;
      const label=(yes?'Hide model activity for ':'Show model activity for ')+button.dataset.lramToggle;
      button.setAttribute('aria-pressed',String(yes));
      button.setAttribute('aria-label',label);
      button.title=label;
    }
  }
  function showPanel(){
    panel.hidden=!(view&&models.length&&picked);
    if(!allowed())cancel();else if(!timer&&!controller)schedule(0);
  }
  function setOpen(mid){
    cancel();
    picked=mid;
    if(mid)select.value=mid;
    lastPlan=null;seen.clear();loading=Boolean(mid);
    paintPlan({block_count:0,bank_count:0,component_count:0,groups:[]});lastPlan=null;
    render(pendingRow());
    refreshControls();showPanel();
  }
  function toggle(id){
    if(!connected||!models.some(m=>m.id===id))return;
    if(id===picked){
      try{sessionStorage.setItem('lazyrig.activity.visible','0');}catch{}
      setOpen('');
      const row=Array.from(document.querySelectorAll('[data-lram-toggle]')).find(b=>b.dataset.lramToggle===id);
      requestAnimationFrame(()=>row?.focus({preventScroll:true}));
    }else{
      try{sessionStorage.setItem('lazyrig.activity.visible','1');}catch{}
      setOpen(id);
      panel.scrollIntoView({block:'nearest'});
    }
  }
  document.querySelector('#lram-close').onclick=()=>toggle(picked);
  select.addEventListener('change',()=>toggle(select.value));
  document.addEventListener('visibilitychange',()=>{
    if(!allowed())cancel();else schedule(0);
  });
  const visibility=new IntersectionObserver(([entry])=>{
    inFrame=entry.isIntersecting;if(!allowed())cancel();else schedule(0);
  });
  visibility.observe(geometry);
  window.ModelActivity={
    toggle,
    show(visible){view=visible;showPanel();},
    disconnect(){connected=false;setOpen('');},
    setModels(list,states,defaultOpen=false){
      const old=models.find(m=>m.id===picked), previous=pendingRow().worker_state;
      models=list;resident=states||{};connected=true;
      const next=models.find(m=>m.id===picked);
      if(old&&next&&(old.presets?.scope!==next.presets?.scope||old.pipeline!==next.pipeline))setOpen(picked);
      const sig=JSON.stringify(models.map(m=>[m.id,m.name,m.presets?.scope,m.pipeline]));
      if(sig!==signature){
        signature=sig;
        select.replaceChildren(...models.map(m=>new Option(m.name||m.id,m.id)));
        if(picked&&models.some(m=>m.id===picked))select.value=picked;
        else if(picked)setOpen('');
        select.disabled=models.length<2;
      }
      if(defaultOpen && models.length && !defaultChosen){
        defaultChosen=true;
        let choice=null;
        try{choice=sessionStorage.getItem('lazyrig.activity.visible');}catch{}
        if(choice!=='0')setOpen((models.find(m=>resident[m.id]==='loaded')||models[0]).id);
      }
      // Invalidate any outstanding poll on an actual transition. Repeated
      // dashboard refreshes must not override a newer per-worker snapshot.
      const pending=pendingRow();
      if(picked&&next&&previous!==pending.worker_state&&!pending.resident){
        cancel();render(pending);
      }
      refreshControls();showPanel();
    }
  };
})();
