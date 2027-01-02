'use strict';
const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=n=>Number(n||0).toLocaleString(), done=s=>['completed','failed','cancelled','interrupted'].includes(s);
const fmtMemory=n=>Number(n||0).toLocaleString(undefined,{minimumFractionDigits:1,maximumFractionDigits:1});
const views=['models','devices','server','downloads','chat'];
let runtimeUpdateState=null, runtimeUpdatePending=sessionStorage.getItem('lazyrig.runtime-update')||'', runtimeUpdateTimer, runtimeUpdatePolling=false;
let modelFilter='all';
let deviceMemoryExpires=0, deviceMemoryTimer, deviceCardsMarkup='';
let dashboardAuthenticated=false;
let state, view='models', key=sessionStorage.getItem('lazyrig.key')||'', selectedModel, toastTimer, toastKind='', folderTarget, folderState, pendingRefresh=null;
// Keep refresh in this tab's current section; chat restores its own conversation.
try{const savedView=sessionStorage.getItem('lazyrig.view');if(views.includes(savedView))view=savedView;}catch{}
if(location.hash==='#devices')view='devices';
function hideToast(){clearTimeout(toastTimer);const notice=$('#toast');notice.hidden=true;toastKind='';document.body.append(notice);}
function toast(s,kind=''){
  const notice=$('#toast');
  const dialog=document.activeElement?.closest('dialog[open]')||$$('dialog[open]').at(-1);
  // A modal's backdrop covers page-level notices regardless of their z-index.
  // Keep the alert inside the active dialog so it remains readable and accessible.
  if(dialog){const heading=dialog.querySelector('.panel-heading, h2');if(heading)heading.after(notice);else dialog.prepend(notice);}
  else document.body.append(notice);
  toastKind=kind;notice.textContent=s;notice.hidden=false;
  clearTimeout(toastTimer);toastTimer=setTimeout(hideToast,7000);
}
document.addEventListener('close',event=>{if(event.target.tagName==='DIALOG'&&!event.target.open&&event.target.contains($('#toast')))hideToast();},true);
function requireClientKey(){
  dashboardAuthenticated=false;
  if(!$('#key-dialog').open)$('#key-dialog').showModal();
}
async function api(path,body,timeout=0){const response=await fetch(path,{...(timeout?{signal:AbortSignal.timeout(timeout)}:{}),method:body===undefined?'GET':'POST',headers:{...(body!==undefined?{'Content-Type':'application/json'}:{}),...(key?{Authorization:'Bearer '+key}:{})},...(body!==undefined?{body:JSON.stringify(body)}:{})});const data=await response.json();if(!response.ok){if(response.status===401)requireClientKey();const error=new Error(data.error?.message||data.error||response.statusText);error.data=data;error.status=response.status;throw error;}return data;}
function formObject(form){return Object.fromEntries(new FormData(form));}
function numbers(o,keys){for(const k of keys)if(k in o)o[k]=Number(o[k]);return o;}
function status(s){return `<span class="status ${esc(s)}">${esc(s)}</span>`;}
function deviceLabel(d){return `${d.id} · ${d.name}${d.support_level==='experimental'?' · Experimental':''}${d.detected===false?' · Not detected':''}`;}
function preferredDevice(){
  const devices=placementDevices().filter(d=>d.detected!==false),recommended=state?.hardware.recommended_device;
  if(devices.some(d=>d.id===recommended))return recommended;
  const gpus=devices.filter(d=>d.id.startsWith('GPU')&&d.support_level==='supported').sort((a,b)=>Number(b.device_type==='discrete')-Number(a.device_type==='discrete')||Number(b.budget_gib||0)-Number(a.budget_gib||0));
  return (gpus[0]||devices.find(d=>d.id==='CPU')||devices[0])?.id;
}
function deviceOptions(value){if(!placementDevices().some(d=>d.id===value))value=preferredDevice();return placementDevices().map(d=>`<option value="${esc(d.id)}" ${value===d.id?'selected':''}>${esc(deviceLabel(d))}</option>`).join('');}
function mtpDeviceOptions(value=''){return `<option value="" ${!value?'selected':''}>Same as model</option>`+state.scheduler.devices.filter(d=>/^(CPU|GPU)(\.\d+)*$/.test(d.id)).map(d=>`<option value="${esc(d.id)}" ${value===d.id?'selected':''}>${esc(deviceLabel(d))}</option>`).join('');}
function placementDevices(){return state?.scheduler.devices||[];}
function placementName(id){const d=placementDevices().find(d=>d.id===id);return d?deviceLabel(d):id;}
function placementAllowsMultiple(m){return m.task==='text-generation'&&!m.placement_info?.custom_properties&&m.placement_info?.multi_device_supported!==false;}
function normalizedPlacement(m,value=m.placement){
  const mode=['auto','single','split','expert_offload'].includes(value?.mode)?value.mode:'auto';
  const known=new Set(placementDevices().map(d=>d.id));
  let devices=[...new Set(value?.devices||m.placement_info?.default_devices||[m.device])].filter(id=>known.has(id));
  if(!devices.length&&known.has(m.device))devices=[m.device];
  if(!devices.length&&placementDevices().length)devices=[placementDevices()[0].id];
  if(!placementAllowsMultiple(m)||mode==='single'||mode==='expert_offload')devices=devices.slice(0,1);
  if(devices.length>1){
    devices=devices.filter(id=>!id.startsWith('NPU'));
    if(devices[0]==='CPU')devices=[...devices.filter(id=>id!=='CPU'),'CPU'];
    else devices=[devices[0],...devices.slice(1).filter(id=>id!=='CPU'),...devices.slice(1).filter(id=>id==='CPU')];
  }
  return {mode:placementAllowsMultiple(m)?mode:'single',devices,shares:{},allow_fallback:mode==='auto'&&value?.allow_fallback===true,shared_memory:!['split','expert_offload'].includes(mode)&&m.task==='text-generation'&&devices[0]?.startsWith('GPU')&&value?.shared_memory==='allow'?'allow':'budget',...(mode==='expert_offload'?{expert_offload_percent:value?.expert_offload_percent??70}:{})};
}
function placementPayload(value){return {...value,devices:[...value.devices],shares:{},allow_fallback:value.mode==='auto'&&value.allow_fallback,shared_memory:['split','expert_offload'].includes(value.mode)?'budget':value.shared_memory};}
function placementCaption(value){return value.devices.length?({auto:'Auto',single:'Single',split:'Split',expert_offload:'Expert offload'}[value.mode]+' · '+value.devices.join(' + ')):'Choose devices';}
function kvDeviceReason(lc,id,streaming){
  if(lc.blocked)return lc.blocked;
  const target=lc.targets?.find(row=>row.id===id);
  if(!target)return 'Select an available physical GPU. CPU and split placement require K/V offload to be off.';
  return target.reason||(streaming&&!target.expert?'This GPU cannot stream expert weights for this model.':'');
}
function placementProblem(m,value,mtp=m.mtp?.enabled,relinking=false){
  if(m.long_context?.enabled){
    const problem=kvDeviceReason(m.long_context,value.devices[0],value.mode==='expert_offload');
    if(problem)return problem;
  }
  if(!value.devices.length)return 'Select at least one device.';
  if(value.mode==='expert_offload'){
    if(!relinking&&!m.placement_info?.expert_offload_supported)return 'This mode requires a compatible OpenVINO MoE graph and its weight files.';
    if(mtp)return 'Turn off MTP before using Expert offload.';
    const gpu=placementDevices().find(d=>d.id===value.devices[0]);
    if(value.devices.length!==1||!gpu?.id.startsWith('GPU')||!['discrete','gpu'].includes(gpu.device_type)||gpu.detected===false)return 'Select one detected discrete GPU.';
    if(!Number.isInteger(value.expert_offload_percent)||value.expert_offload_percent<1||value.expert_offload_percent>100)return 'Enter a whole percentage from 1 to 100.';
  }
  if(value.mode==='split'){
    if(mtp)return 'Split mode is unavailable while MTP is enabled. Disable MTP explicitly, or choose Automatic / Single device.';
    if(value.devices.length<2)return 'Select at least two devices for Split mode.';
    const host=value.devices.filter(id=>id==='CPU'||placementDevices().find(d=>d.id===id)?.device_type==='integrated');
    if(host.length>1)return 'Select either an integrated GPU or CPU as the shared-memory stage. Automatic can try them as alternatives.';
  }
  return '';
}
function placementSummary(value,mtp){
  if(value.mode==='expert_offload')return 'OpenVINO streams expert weights from the host. The GPU still runs the expert math. No device fallback.';
  if(value.mode==='split')return 'Split across all selected devices. No whole-model fallback. OpenVINO decides the partition; device budgets do not set partition sizes.';
  let note=value.mode==='single'?'Only the primary device is used.':'Try the primary device first. '+(mtp?'Splitting is disabled by MTP.':value.devices.length>1?'Then try a supported split across selected devices.':'Select more devices to allow a split.');
  if(value.shared_memory==='allow')note+=' If stored weights exceed its budget, permit a primary GPU shared-memory attempt'+(value.mode==='auto'?' after splitting.':'.');
  if(value.mode==='auto')note+=value.allow_fallback?' Finally, allow the whole model on another selected device.':' Whole-model fallback is off.';
  return note;
}
function executionModeControl(m){
  if(!m.long_context?.enabled&&placementAllowsMultiple(m)){
    return '<label>Execution mode<select data-placement-mode aria-label="Execution mode"><option value="auto">Automatic</option><option value="single">Single device</option><option value="split">Split across selected devices</option><option value="expert_offload">Expert offload</option></select></label>';
  }
  const reason=m.long_context?.enabled
    ? 'K/V offload requires one GPU. Automatic K/V placement moves cache banks only. To change execution mode, turn off K/V offload in Model settings → General.'
    : m.placement_info?.reason||'This pipeline uses one device.';
  return `<div class="field" data-placement-fixed>
    <span class="field-label">Execution mode</span>
    <div><strong data-placement-current></strong></div>
    <div class="fine">${esc(reason)}</div>
  </div>`;
}
function devicePicker(m,value,editing=false){
  return `<details class="device-picker" data-device-picker><summary title="${esc(value.devices.map(placementName).join(' + '))}" aria-label="Devices for ${esc(m.id)}">${UI.icon(editing?'tune':value.devices[0]==='CPU'?'chip':'gpu')}${editing?'Choose devices':''}<span data-device-caption ${editing?'hidden':''}>${esc(placementCaption(value))}</span></summary><div class="device-picker-menu"><div class="device-picker-body">
    ${executionModeControl(m)}
    <label>Primary device<select data-placement-primary aria-label="Primary device for ${esc(m.id)}"></select></label>
    <fieldset class="device-picker-choices"><legend>Devices</legend>${placementDevices().map(d=>`<label class="checkbox"><input type="checkbox" value="${esc(d.id)}" data-placement-device><span>${esc(placementName(d.id))}</span></label>`).join('')}</fieldset>
    <label class="checkbox placement-policy"><input type="checkbox" data-placement-fallback><span>Allow whole-model fallback to another selected device</span></label>
    <label class="checkbox placement-policy"><input type="checkbox" data-placement-shared><span>Allow primary GPU shared-memory attempt above its planning budget</span></label>
    <p class="fine placement-shared-help">The driver decides whether system RAM can be used. This permits an attempt; it does not allocate extra VRAM. System RAM guards remain active.</p>
    <div data-expert-percent-row hidden><label>Expert offload (%)<input type="number" data-expert-percent min="1" max="100" step="1" value="70"></label></div>
    <p class="fine device-picker-note" data-placement-note role="status"></p></div>
    <div class="actions"><button type="button" class="primary" data-placement-apply>Apply</button><button type="button" class="secondary" data-placement-cancel>Cancel</button></div>
  </div></details>`;
}
// Position the floating device form inside the visible viewport and its modal, if any.
function positionDeviceMenu(picker) {
  if (!picker.open) return;
  const trigger = picker.querySelector('summary').getBoundingClientRect();
  const menu = picker.querySelector('.device-picker-menu');
  const modal = picker.closest('dialog')?.getBoundingClientRect();
  const viewport = window.visualViewport;
  const x = viewport?.offsetLeft ?? 0;
  const y = viewport?.offsetTop ?? 0;
  const left = Math.max(x, modal?.left ?? x) + 8;
  const top = Math.max(y, modal?.top ?? y) + 8;
  const right = Math.min(x + (viewport?.width ?? document.documentElement.clientWidth), modal?.right ?? Infinity) - 8;
  const bottom = Math.min(y + (viewport?.height ?? innerHeight), modal?.bottom ?? Infinity) - 8;
  const scroller = picker.closest('.settings-scroll')?.getBoundingClientRect();
  if (trigger.bottom <= Math.max(top, scroller?.top ?? top) || trigger.top >= Math.min(bottom, scroller?.bottom ?? bottom)) {
    picker.open = false;
    return;
  }
  const width = Math.min(370, right - left);
  menu.style.width = width + 'px';
  menu.style.left = Math.max(left, Math.min(trigger.left, right - width)) + 'px';
  const below = Math.max(0, bottom - trigger.bottom - 6);
  const above = Math.max(0, trigger.top - top - 6);
  const body = menu.querySelector('.device-picker-body');
  const naturalHeight = menu.offsetHeight + body.scrollHeight - body.clientHeight;
  const opensBelow = naturalHeight <= below || below >= above;
  const room = opensBelow ? below : above;
  // A short viewport can leave too little room on either side for the fields and actions.
  if (room < 160 && naturalHeight > room) {
    menu.style.maxHeight = (bottom - top) + 'px';
    menu.style.top = top + 'px';
  } else {
    menu.style.maxHeight = room + 'px';
    menu.style.top = (opensBelow ? trigger.bottom + 6 : trigger.top - 6 - menu.offsetHeight) + 'px';
  }
}

function bindDevicePicker(container,m,initial,onApply){
  const picker=container.querySelector('[data-device-picker]'),primary=picker.querySelector('[data-placement-primary]'),choices=[...picker.querySelectorAll('[data-placement-device]')],apply=picker.querySelector('[data-placement-apply]'),note=picker.querySelector('[data-placement-note]'),mode=picker.querySelector('[data-placement-mode]'),fallback=picker.querySelector('[data-placement-fallback]'),shared=picker.querySelector('[data-placement-shared]');
  const formDraft=!!container.closest('#model-form');
  const kv=m.long_context?.enabled?m.long_context:null;
  const expert=picker.querySelector('[data-expert-percent]'),expertRow=picker.querySelector('[data-expert-percent-row]');
  const fixedMode=picker.querySelector('[data-placement-current]');
  const expertOption=mode?.querySelector('[value="expert_offload"]');
  if(!m.placement_info?.expert_offload_supported&&initial.mode!=='expert_offload')expertOption?.remove();
  const mtpEnabled=()=>container.closest('form')?.elements.mtp_enabled?.value==='true'||(!container.closest('form')?.elements.mtp_enabled&&m.mtp?.enabled);
  let saved=normalizedPlacement(m,initial),draft=structuredClone(saved),busy=false,errorMessage='';
  const render=()=>{
    const multiple=placementAllowsMultiple(m)&&!['single','expert_offload'].includes(draft.mode),npu=draft.devices.some(id=>id.startsWith('NPU')),custom=!!m.placement_info?.custom_properties;
    const problem=placementProblem(m,draft,mtpEnabled());
    const offloading=draft.mode==='expert_offload';
    if(mode){
      mode.value=draft.mode;
      mode.disabled=busy;
      mode.querySelector('[value="split"]').disabled=!!mtpEnabled();
      expertOption.disabled=!!mtpEnabled()&&!offloading;
    }else{
      fixedMode.textContent=custom?'Managed by runtime properties':offloading?'Single device · Expert offload':'Single device';
    }
    expertRow.hidden=!!kv||!offloading;expert.disabled=!!kv||busy||!offloading;
    if(document.activeElement!==expert)expert.value=draft.expert_offload_percent??70;
    // Field help preserves the policy class when it replaces a label with a div.
    for(const policy of picker.querySelectorAll('.placement-policy')) policy.hidden=!!kv||offloading;
    picker.querySelector('.placement-shared-help').hidden=!!kv||offloading;
    picker.querySelector('.device-picker-choices').hidden=!!kv||offloading;
    fallback.checked=draft.allow_fallback;fallback.disabled=busy||custom||draft.mode!=='auto';
    shared.checked=draft.shared_memory==='allow';shared.disabled=busy||custom||m.task!=='text-generation'||['split','expert_offload'].includes(draft.mode)||!draft.devices[0]?.startsWith('GPU');
    for(const choice of choices){choice.checked=draft.devices.includes(choice.value);choice.disabled=busy||custom;}
    const candidates=placementDevices().filter(d=>kv?d.id.startsWith('GPU'):!offloading||(d.id.startsWith('GPU')&&['discrete','gpu'].includes(d.device_type)&&d.detected!==false)).map(device=>device.id),gpuSelected=multiple&&draft.devices.some(id=>id.startsWith('GPU'));
    primary.innerHTML=(!draft.devices.length?'<option value="" disabled selected>Choose primary device</option>':'')+candidates.map(id=>`<option value="${esc(id)}" ${draft.devices[0]===id?'selected':''} ${id==='CPU'&&gpuSelected?'disabled title="Use CPU alone to make it primary."':''}>${esc(placementName(id))}</option>`).join('');
    const unavailable=[];
    if(kv){
      for(const option of primary.options){
        const target=kv.targets?.find(row=>row.id===option.value);
        const reason=kvDeviceReason(kv,option.value,offloading)||
          (!formDraft&&kv.adaptive!==false&&target?.shared_memory?'Choose Manual in Model settings before selecting a shared-memory GPU.':'');
        if(reason){
          option.disabled=true;
          option.title=reason;
          if(!unavailable.includes(reason))unavailable.push(reason);
        }
      }
    }
    primary.disabled=busy||custom||!candidates.length;
    apply.disabled=busy||custom||!!problem||!!(kv&&draft.devices[0]===saved.devices[0]);
    apply.textContent=busy?(formDraft?'Applying...':'Saving...'):(formDraft?'Use selection':'Apply');
    picker.querySelector('[data-placement-cancel]').disabled=busy;
    const experimental=draft.devices.some(id=>placementDevices().find(d=>d.id===id)?.support_level==='experimental');
    const allocationNote=problem||(!fixedMode||offloading?placementSummary(draft,mtpEnabled()):'');
    note.textContent=errorMessage||[allocationNote,kv?unavailable.join(' '):experimental?'Experimental devices remain selectable; compatibility is not validated.':''].filter(Boolean).join(' ');
    note.hidden=!note.textContent;
    positionDeviceMenu(picker);
  };
  const updateCaption=()=>{const summary=picker.querySelector('summary'),names=saved.devices.map(placementName).join(' + ');picker.querySelector('[data-device-caption]').textContent=placementCaption(saved);summary.title=names;summary.setAttribute('aria-label',`Devices for ${m.id}: ${names}`);};
  picker.querySelector('summary').addEventListener('click',event=>{
    event.preventDefault();if(busy)return;picker.open=!picker.open;
    if(picker.open){for(const other of document.querySelectorAll('[data-device-picker][open]'))if(other!==picker)other.open=false;draft=structuredClone(saved);errorMessage='';render();}
  });
  // Native toggle is queued: it must not reset a draft after a quick change.
  picker.addEventListener('toggle',()=>positionDeviceMenu(picker));
  picker.addEventListener('placement-default',event=>{
    saved=normalizedPlacement(m,event.detail);draft=structuredClone(saved);
    errorMessage='';picker.open=false;updateCaption();render();
  });
  for(const choice of choices)choice.addEventListener('change',()=>{
    errorMessage='';
    if(choice.checked){
      if(!placementAllowsMultiple(m)||draft.mode==='single'||choice.value.startsWith('NPU')||draft.devices.some(id=>id.startsWith('NPU')))draft.devices=[choice.value];
      else if(!draft.devices.includes(choice.value))draft.devices.push(choice.value);
    }else draft.devices=draft.devices.filter(id=>id!==choice.value);
    if(draft.devices.length)draft=normalizedPlacement(m,draft);
    render();
  });
  if(mode)mode.onchange=()=>{
    errorMessage='';
    let devices=draft.devices;
    if(mode.value==='expert_offload'){
      const gpus=placementDevices().filter(d=>d.id.startsWith('GPU')&&['discrete','gpu'].includes(d.device_type)&&d.detected!==false);
      devices=[gpus.find(d=>d.id===devices[0])?.id||gpus[0]?.id].filter(Boolean);
    }
    draft=normalizedPlacement(m,{...draft,mode:mode.value,devices});render();
  };
  expert.oninput=()=>{errorMessage='';draft.expert_offload_percent=expert.value===''?Number(expert.dataset.defaultPercent||70):expert.valueAsNumber;render();};
  fallback.onchange=()=>{draft.allow_fallback=fallback.checked;render();};
  shared.onchange=()=>{draft.shared_memory=shared.checked?'allow':'budget';render();};
  container.closest('form')?.elements.mtp_enabled?.addEventListener('change',render);
  primary.addEventListener('change',()=>{
    errorMessage='';
    const selected=primary.value;
    const devices=!placementAllowsMultiple(m)||['single','expert_offload'].includes(draft.mode)||selected.startsWith('NPU')?[selected]:[selected,...draft.devices.filter(id=>id!==selected&&!id.startsWith('NPU'))];
    draft=normalizedPlacement(m,{...draft,devices});render();
  });
  const dismiss = () => {
    picker.open = false;
    picker.querySelector('summary').focus({preventScroll:true});
  };
  picker.querySelector('[data-placement-cancel]').onclick = dismiss;
  picker.addEventListener('keydown', event => {
    if (event.key !== 'Escape' || !picker.open || event.defaultPrevented) return;
    // Let the browser dismiss an open select before dismissing its parent menu.
    if (CSS.supports('selector(select:open)') && picker.querySelector('select:open')) return;
    event.preventDefault();
    event.stopPropagation();
    dismiss();
  });
  apply.onclick=async()=>{
    if(busy||m.placement_info?.custom_properties||placementProblem(m,draft,mtpEnabled()))return;
    busy=true;render();
    try{await onApply(structuredClone(draft));saved=structuredClone(draft);updateCaption();dismiss();}
    catch(error){errorMessage=error.message;toast(errorMessage,'error');}
    finally{busy=false;render();}
  };
  updateCaption();render();
  return {get:()=>structuredClone(saved),set:value=>{saved=normalizedPlacement(m,value);draft=structuredClone(saved);updateCaption();if(picker.open)render();}};
}
function loadedPlacement(effective) {
  if(effective.expert_adapter)return placementName(effective.target)+' · '+effective.label+' · CPU RAM only';
  return (effective.devices||[]).map(placementName).join(' + ')||effective.label||effective.target;
}
function placementEditor(m){
  const value=normalizedPlacement(m);
  return `<div class="model-placement" data-placement-editor>
    <div class="placement-heading">
      <div class="placement-choice"><span data-placement-icon></span>
        <div><strong data-placement-name></strong><div class="fine" data-placement-kind></div></div>
      </div>
      ${devicePicker(m,value,true)}
    </div>
    <input type="hidden" name="device" value="${esc(value.devices[0]||m.device)}">
    <p class="fine placement-auto" data-placement-auto></p>
    <p class="fine placement-warning" data-reservation-warning></p>
  </div>`;
}
function placementFacts(){
  return `<div class="placement-facts">
    <div><span>Planning budget</span><span data-placement-budget></span></div>
    <div><span>Current placement</span><span data-placement-effective></span></div>
    <p class="placement-reload" data-placement-reload hidden>${UI.icon('info')}Changing placement takes effect on the next load.</p>
  </div>`;
}
function editorStatus(model){
  const actual=modelState(model.id);
  return model.unavailable_reason&&actual==='unloaded'?'Unavailable':actual;
}
function syncPlacementEffective(){
  const element=$('#model-form [data-placement-effective]'),model=state?.models.find(m=>m.id===selectedModel);
  if(!element||!model)return;
  const effective=model.effective_placement||model.placement_info?.effective;
  const current=editorStatus(model),badge=$('#model-form [data-editor-state]');
  if(badge.dataset.state!==current){badge.dataset.state=current;badge.innerHTML=status(current);}
  const caption=effective?loadedPlacement(effective):current==='unloaded'?'Not loaded':current;
  if(element.textContent!==caption)element.textContent=caption;
  element.title=effective?[effective.target,...(effective.notes||[])].filter(Boolean).join('\n'):'';
  $('#model-form [data-placement-reload]').hidden=!effective&&current!=='loaded';
}
function bindPlacementEditor(form,m){
  const container=form.querySelector('[data-placement-editor]');
  let value=normalizedPlacement(m);
  const render=()=>{
    const mtp=form.elements.mtp_enabled?.value==='true';
    const targets=value.devices.map(id=>placementDevices().find(d=>d.id===id)||{id});
    container.querySelector('[data-placement-icon]').innerHTML=UI.icon(value.devices[0]==='CPU'?'chip':'gpu');
    container.querySelector('[data-placement-name]').textContent=targets.map(d=>d.name||d.id).join(' + ')||'No device';
    container.querySelector('[data-placement-kind]').textContent=m.placement_info?.custom_properties?'Managed by runtime properties':
      {auto:'Automatic',single:'Single device',expert_offload:'Expert offload',split:'Split across devices'}[value.mode];
    const budget=form.querySelector('[data-placement-budget]');
    budget.textContent=targets.map(d=>(targets.length>1?d.id+' · ':'')+(d.budget_gib!=null?fmtMemory(d.budget_gib)+' GiB':'Unavailable')).join(' / ')||'Unavailable';
    const note=container.querySelector('[data-placement-auto]');
    note.textContent=placementProblem(m,value,mtp)||(m.long_context?.enabled?
      'K/V offload requires one GPU. Expert weights can be streamed separately.':
      !placementAllowsMultiple(m)?m.placement_info?.reason||'This pipeline uses one device.':
      value.mode==='single'&&value.shared_memory!=='allow'?'':placementSummary(value,mtp));
    note.hidden=!note.textContent;
    const weights=m.placement_info?.reservation_floor_gib,warning=container.querySelector('[data-reservation-warning]');
    warning.textContent=!['split','expert_offload'].includes(value.mode)&&weights!=null&&weights>Number(form.elements.memory_gib.value)?`The reservation is below the stored language weights (${fmtMemory(weights)} GiB). Full-GPU loads reserve at least this amount; cache and buffers need extra headroom.`:'';
    warning.hidden=!warning.textContent;
  };
  const device=form.elements.device;
  const streaming=form.elements.experimental_expert_percent;
  if(streaming)streaming.addEventListener('input',()=>{
    const percent=streaming.valueAsNumber;
    if(!Number.isInteger(percent)||percent<0||percent>100)return;
    value=normalizedPlacement(m,{mode:percent?'expert_offload':'single',devices:[device.value],expert_offload_percent:percent});
    container.querySelector('[data-device-picker]').dispatchEvent(new CustomEvent('placement-default',{detail:value}));
    render();
  });
  const statefulSplit=()=>String(value.mode==='split'&&value.devices.includes('CPU')&&value.devices.some(id=>id.startsWith('GPU')));
  device.dataset.statefulSplit=statefulSplit();
  bindDevicePicker(container,m,value,next=>{
    const previousDevice=device.value,previousSplit=device.dataset.statefulSplit;
    value=normalizedPlacement(m,next);
    device.value=value.devices[0];
    device.dataset.statefulSplit=statefulSplit();
    if(previousDevice!==device.value)device.dispatchEvent(new Event('change'));
    else if(previousSplit!==device.dataset.statefulSplit)form.elements.scheduler_config?.dispatchEvent(new Event('input'));
    render();
    form.dispatchEvent(new Event('placement-applied'));
    toast('Device selection updated. Select Save model settings to apply it.');
  });
  render();
  form.elements.memory_gib.addEventListener('input',render);form.elements.mtp_enabled?.addEventListener('change',render);
  const read=()=>{
    if(m.placement_info?.custom_properties)return undefined;
    // A replacement path is validated by the server, not the old export's metadata.
    const relinking=form.elements.path.value.trim()!==m.path;
    const problem=placementProblem(m,value,form.elements.mtp_enabled?.value==='true',relinking);
    if(problem)throw new Error(problem);
    return placementPayload(value);
  };
  read.reset=defaults=>{
    if(m.placement_info?.custom_properties)throw new Error('Clear custom device properties first.');
    const previous=device.value;
    value=normalizedPlacement(m,defaults);
    device.value=value.devices[0];
    device.dataset.statefulSplit=statefulSplit();
    container.querySelector('[data-device-picker]').dispatchEvent(new CustomEvent('placement-default',{detail:value}));
    if(previous!==device.value)device.dispatchEvent(new Event('change'));
    else form.elements.scheduler_config?.dispatchEvent(new Event('input'));
    form.dispatchEvent(new Event('placement-applied'));
    render();
  };
  return read;
}
document.addEventListener('click',event=>{for(const picker of document.querySelectorAll('[data-device-picker][open]'))if(!picker.contains(event.target))picker.open=false;});
let deviceMenuFrame = 0;
function queueDeviceMenuPosition(event) {
  if (deviceMenuFrame) return;
  const picker = document.querySelector('[data-device-picker][open]');
  if (!picker || (event.target instanceof Node && picker.contains(event.target))) return;
  deviceMenuFrame = requestAnimationFrame(() => {
    deviceMenuFrame = 0;
    if (picker.isConnected) positionDeviceMenu(picker);
  });
}
window.addEventListener('resize', queueDeviceMenuPosition);
document.addEventListener('scroll', queueDeviceMenuPosition, true);
window.visualViewport?.addEventListener('resize', queueDeviceMenuPosition);
window.visualViewport?.addEventListener('scroll', queueDeviceMenuPosition);
function updateMemoryDefault(form, apply=false){
  const device=state?.scheduler.devices.find(d=>d.id===form.elements.device.value);
  const input=form.elements.memory_gib, button=form.querySelector('[data-memory-default]');
  const budget=Number(device?.budget_gib), valid=Number.isFinite(budget)&&budget>0;
  if(apply)input.value=valid?String(budget):'';
  button.disabled=!valid;
  button.title=valid?`Use ${device.id} device budget (${fmtMemory(budget)} GiB)`:'Select a configured device first';
}
function bindMemoryDefault(form, apply=false){
  form.elements.device.onchange=()=>updateMemoryDefault(form,true);
  form.querySelector('[data-memory-default]').onclick=()=>updateMemoryDefault(form,true);
  updateMemoryDefault(form,apply);
}
function modelOptions(task){return state.models.filter(m=>m.task===task&&m.enabled!==false).map(m=>`<option value="${esc(m.id)}">${esc(m.id)}</option>`).join('');}
// The section below the header owns the scrollbar. Chat uses its own edge
// scroller, so carry the section gutter across when changing views.
const workspace=$('.shell');
function measurePageGutter(){
  if(document.body.classList.contains('chat-open'))return;
  document.body.style.setProperty('--page-gutter',(workspace.offsetWidth-workspace.clientWidth)+'px');
}
new ResizeObserver(measurePageGutter).observe(workspace);
function show(name){
  if(!views.includes(name))name='models';
  if(name!==view)workspace.scrollTop=0;
  if(name==='chat')measurePageGutter();
  if(view==='downloads' && name!=='downloads')resetImportHistory();
  window.Help?.hide();view=name;$('#view-label').textContent={models:'Models',devices:'Devices',server:'API & server',downloads:'Imports',chat:'Chat'}[name];
  try{sessionStorage.setItem('lazyrig.view',name);}catch{}
  if(name!=='devices' && location.hash==='#devices')history.replaceState(null,'',location.pathname+location.search);
  for(const v of views)$(`#${v}-view`).hidden=v!==name;
  $$('nav [data-view]').forEach(b=>{b.classList.toggle('active',b.dataset.view===name);b.setAttribute('aria-current',b.dataset.view===name?'page':'false');});
  if(name==='models')renderModels();
  if(name==='devices'){
    renderDevices();
    if(!state?.device_memory) setTimeout(()=>{if(view==='devices')refresh();},0);
  }
  if(name==='server')renderServer();
  if(name==='downloads')renderDownloads();
  document.body.classList.toggle('chat-open',name==='chat');
  if(name==='chat')window.Chat?.show();else window.Chat?.hide();
  window.ModelActivity?.show(name==='models');
  $('#server-activity').hidden=name!=='models';
  window.Help?.install();
}
function modelState(id){return state.jobs.some(j=>!done(j.status)&&j.reload_models?.includes(id))?'reloading':state.scheduler.states[id]||'unloaded';}
function settingsNotice(result){
  if(result.settings_effects?.warning)return result.settings_effects.warning;
  return result.settings_effects?.reload_job_id?'Settings saved. Reloading the affected model automatically…':'Settings saved and applied.';
}
// A successful settings POST contains the server's normalized model list.
// Publish it before a second editor can open, and ignore a poll that started
// before the write. The existing post-save refresh still updates the full view.
let savedModelsRevision=0;
async function saveModelSettings(body){
  const result=await api('/api/settings',body);
  if(Array.isArray(result?.models)){
    savedModelsRevision++;
    state.models=result.models;
    // Publish the updated picker while the editor is still open. A quick
    // click after Save must never open the preceding placement contract.
    if(view==='models')renderModels();
  }
  return result;
}
async function refresh(full=false){
  if(pendingRefresh && full)await pendingRefresh;
  if(!pendingRefresh)pendingRefresh=refreshState(full).finally(()=>{pendingRefresh=null;});
  return pendingRefresh;
}
async function refreshState(full){
  try{
    const requestedAt=performance.now(),revision=savedModelsRevision;
    const next=await api('/api/state?summary=dashboard'+(view==='devices'?'&device_memory=1':''), undefined, 12000);
    if(revision!==savedModelsRevision)return;
    state=next;
    clearTimeout(deviceMemoryTimer);
    deviceMemoryExpires=requestedAt+(state.device_memory?.valid_for_ms || 0);
    if(state.device_memory) deviceMemoryTimer=setTimeout(()=>{if(view==='devices')renderDevices();},Math.max(0,deviceMemoryExpires-performance.now())+5);
    importStatusConnected = true;
    if(!dashboardAuthenticated){dashboardAuthenticated=true;window.Chat?.resumeAuthenticated();}
    if(toastKind==='authentication')hideToast();
    $('#connection').textContent='Server online';
    const versionLabel='v'+state.version.replace(/(alpha|beta)(-test)?$/, ' $1$2');
    $('#version').textContent=versionLabel;
    window.AppUpdates?.status(true,state.server_update_available);
    document.title='LazyRig · '+versionLabel;
    const {openvino_version, genai_version, note} = state.hardware;
    $('#backend-version').textContent = [openvino_version || note, genai_version && 'GenAI ' + genai_version].filter(Boolean).join('\n');
    $('#base-url').textContent=location.origin+'/v1';
    $('#registered-count').textContent=state.models.length;
    $('#loaded-count').textContent=Object.values(state.scheduler.states).filter(s=>s==='loaded').length;
    const active=state.jobs.filter(j=>!done(j.status) && j.status!=='queued').length;
    $('#job-count').textContent=active+' / '+state.jobs.filter(j=>j.status==='queued').length;
    $('#runtime-banner').hidden=state.hardware.available;
    $('#runtime-banner').textContent=state.hardware.note;
    if(full)show(view);
    else if(view==='models')renderModels();
    else if(view==='downloads')renderDownloads();
    else if(view==='devices')renderDevices();
    else if(view==='server'){renderConnections();exampleModels();}
    syncPlacementEffective();
    renderActivity();
    window.Chat?.updateModels();
    window.Help?.install();
  }catch(error){
    $('#connection').textContent=runtimeUpdatePending?'Updating runtime…':'Disconnected';
    window.AppUpdates?.status(false);
    importStatusConnected = false;
    window.ModelActivity?.disconnect();
    if (view === 'downloads' && state) renderDownloads();
    if (view === 'devices' && state) {deviceMemoryExpires=0; renderDevices();}
    if(full)toast(error.message,error.status===401?'authentication':'');
  }
}

function createModelRow(id){
  const row=document.createElement('tr'), alias=esc(id);
  row.dataset.modelRow=id;
  row.innerHTML=`<td><div class="model-identity"><span class="model-avatar"></span><div>
    <button class="model-name" data-edit="${alias}"></button>
    <div class="model-details"><small class="model-alias">${alias}</small><div class="model-meta"></div></div>
    <div data-model-warning class="fine placement-warning" hidden></div></div></div></td>
    <td data-model-device="${alias}"></td><td data-model-status="${alias}"></td>
    <td><div class="controls">
      ${UI.button('play','Load '+id,`data-load="${alias}"`,'load-model')}
      ${UI.button('stop','Unload '+id,`data-unload="${alias}"`,'unload-model')}
      ${UI.button('pulse','Show model activity for '+id,`data-lram-toggle="${alias}" aria-pressed="false" aria-controls="model-activity"`)}
      ${UI.button('folder','Inspect model folder',`data-inspect-model="${alias}"`)}
      ${UI.button('gear','Settings for '+id,`data-edit="${alias}"`)}
    </div></td>`;
  for(const button of row.querySelectorAll('[data-edit]'))button.onclick=()=>editModel(id);
  row.querySelector('[data-load]').onclick=()=>control(id,'load');
  row.querySelector('[data-unload]').onclick=()=>control(id,'unload');
  row.querySelector('[data-inspect-model]').onclick=()=>inspectModel(id);
  row.querySelector('[data-lram-toggle]').onclick=()=>window.ModelActivity?.toggle(id);
  return row;
}

function updateModelRow(row,model,deviceChoices){
  const image=model.task==='text-to-image';
  if(row.dataset.task!==model.task){
    row.dataset.task=model.task;
    const avatar=row.querySelector('.model-avatar');
    avatar.classList.toggle('image-avatar',image);
    avatar.innerHTML=UI.icon(image?'image':'spark');
  }
  const name=row.querySelector('.model-name'), label=model.name||model.id;
  if(name.textContent!==label)name.textContent=label;
  const lc=model.long_context;
  const type=image?'Image generation':(model.capabilities?.vision??['vlm','vlm-text'].includes(model.pipeline))?'Chat & vision':'Text generation';
  const profile=lc?.enabled?(lc.blocked?' | K/V offload blocked':lc.adaptive!==false?' | '+kvLiveLabel(model.kv_live):' | '+lc.banks+'/'+lc.bank_total+' K/V banks set to RAM'):'';
  const d=lc?.enabled?lc.d11:null;
  const expert=lc?.enabled&&lc.expert_percent?' · Expert offload '+lc.expert_percent+'%':'';
  const plan=lc?.enabled?kvBudget(lc,{memory_gib:model.memory_gib,limit:model.context_limit,banks:lc.banks,
    precision:model.plugin_config?.KV_CACHE_PRECISION||'u4',expert_percent:lc.expert_percent}):null;
  const caption=type+profile+expert+(d?' · K/V offload (Experimental) · '+d.status:'')+(plan?.warning?' · Check memory budget':'')+(model.enabled===false?' · API disabled':'');
  const load=row.querySelector('[data-load]');
  const verb=!d||d.passed||d.status==='Verified'?'Load':d.status==='Incompatible'?'Retry experimental':'Try experimental';
  const warning=row.querySelector('[data-model-warning]'), reason=model.unavailable_reason||'';
  if(warning.textContent!==reason){
    warning.textContent=reason;
    warning.hidden=!reason;
  }
  load.title=reason||[verb+' '+model.id,d?.message,plan?.summary,plan?.warning].filter(Boolean).join(' · ');
  load.setAttribute('aria-label',verb+' '+model.id);
  const details=row.querySelector('.model-meta');
  details.title=lc?.adaptive!==false?kvLiveDetail(model.kv_live):'';
  if(selectedModel===model.id)updateKvState(document.getElementById('model-form'),model);
  const defaultTool=Boolean(model.default_image_tool);
  if(details.dataset.caption!==caption || Boolean(details.querySelector('.default-tool'))!==defaultTool){
    details.dataset.caption=caption;
    details.textContent=caption;
    if(defaultTool)details.insertAdjacentHTML('beforeend',`<span class="default-tool" title="Default image tool">${UI.icon('image')} Default tool</span>`);
  }

  const actual=modelState(model.id), statusCell=row.querySelector('[data-model-status]');
  const current=reason&&actual==='unloaded'?'Unavailable':actual;
  if(statusCell.dataset.state!==current){
    statusCell.dataset.state=current;
    statusCell.innerHTML=status(current);
  }
  const cell=row.querySelector('[data-model-device]'), placement=normalizedPlacement(model);
  const info=model.placement_info||{};
  cell.removeAttribute('title');
  const signature=JSON.stringify([deviceChoices,placement,model.task,model.mtp?.enabled,
    lc?.enabled,lc?.blocked,lc?.adaptive,lc?.targets,
    info.multi_device_supported,info.custom_properties,info.expert_offload_supported,info.reason]);
  if(cell.dataset.choices===signature || cell.querySelector('details[open]'))return;
  const restoreFocus=cell.contains(document.activeElement);
  cell.innerHTML=devicePicker(model,placement);
  cell.dataset.choices=signature;
  bindDevicePicker(cell,model,placement,async value=>{
    const result=await saveModelSettings(lc?.enabled
      ?{model:model.id,experimental_long_context:true,experimental_device:value.devices[0],expected_experimental_device:model.device}
      :{model:model.id,device:value.devices[0],placement:placementPayload(value)});
    toast(settingsNotice(result));
    await refresh(true);
    if(selectedModel===model.id && $('#model-editor').open)editModel(model.id);
  });
  if(restoreFocus)cell.querySelector('summary').focus({preventScroll:true});
}

function renderModels(){
  const hardware=$('#detected-devices');
  const devicesLabel=state.hardware.devices.map(deviceLabel);
  const detected=JSON.stringify(devicesLabel);
  if(hardware.dataset.devices!==detected){
    hardware.innerHTML=devicesLabel.map(label=>'<span>'+esc(label)+'</span>').join('')||'None';
    hardware.dataset.devices=detected;
  }
  $('#models-empty').hidden=!!state.models.length;
  const table=$('#models-table'), ids=new Set(state.models.map(m=>m.id));
  const existing=new Map();
  let restoreListFocus=false;
  for(const row of Array.from(table.rows)){
    if(ids.has(row.dataset.modelRow))existing.set(row.dataset.modelRow,row);
    else{
      if(row.contains(document.activeElement))restoreListFocus=true;
      row.remove();
    }
  }
  const devices=placementDevices().map(d=>[d.id,deviceLabel(d),d.device_type,d.support_level]);
  state.models.forEach((model,index)=>{
    const row=existing.get(model.id)||createModelRow(model.id);
    if(table.rows[index]!==row)table.insertBefore(row,table.rows[index]||null);
    updateModelRow(row,model,devices);
  });
  const editor=$('#model-editor');
  if(selectedModel && !ids.has(selectedModel)){
    if(editor.open){
      if($('#lora-preset-dialog').open)UI.close($('#lora-preset-dialog'));
      UI.close(editor);
      restoreListFocus=true;
    }
    selectedModel=null;
  }
  const inspection=$('#model-inspection-dialog');
  if(inspection.open && !ids.has(inspection.dataset.model)){UI.close(inspection);restoreListFocus=true;}
  filterModels();syncLoadControls();syncModelEditorTriggers();
  window.ModelActivity?.setModels(state.models,state.scheduler.states,true);
  if(restoreListFocus && !document.querySelector('dialog[open]'))$('#model-search').focus({preventScroll:true});
}
async function inspectModel(id){
  const model=state.models.find(m=>m.id===id);if(!model)return;
  const dialog=$('#model-inspection-dialog');dialog.dataset.model=id;
  dialog.innerHTML=`<div class="modal-heading"><div><h2 id="inspection-title">Model files</h2><p class="fine">${esc(model.name||id)}</p></div>${UI.button('x','Close model inspection','data-modal-close')}</div><div class="settings-scroll"><p class="fine inspection-path">${esc(model.path)}</p><div id="model-inspection-content" role="status">Inspecting exported model…</div></div><div class="settings-footer"><button type="button" class="primary" data-modal-close>Done</button></div>`;
  UI.open(dialog);
  try{
    const result=await api('/api/models/inspect',{path:model.path});
    if(!dialog.open||dialog.dataset.model!==id)return;
    $('#model-inspection-content').innerHTML=`<div class="grid two"><div><div class="eyebrow">ARCHITECTURE</div><p>${esc(result.architecture)}</p></div><div><div class="eyebrow">PIPELINE</div><p>${esc(result.pipeline)}</p></div><div><div class="eyebrow">${result.format==='gguf'?'GGUF FILES':'IR COMPONENTS'}</div><p>${esc(result.gguf_parts??result.ir_components)}</p></div><div><div class="eyebrow">SIZE ON DISK</div><p>${fmtMemory(Number(result.size_bytes||0)/1024**3)} GiB</p></div></div><p class="fine">${esc(result.validation)}</p>`;
  }catch(error){if(dialog.open&&dialog.dataset.model===id){$('#model-inspection-content').textContent=error.message;}}
}
function filterModels(){
  const query=$('#model-search').value.trim().toLowerCase();let visible=0;
  for(const row of $$('[data-model-row]')){row.hidden=(modelFilter!=='all'&&row.dataset.task!==modelFilter)||(query&&!row.querySelector('.model-identity').textContent.toLowerCase().includes(query));if(!row.hidden)visible++;}
  $('#model-no-matches').hidden=!state?.models.length||visible>0;
  $$('[data-model-filter]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.modelFilter===modelFilter)));
}
function syncLoadControls(){
  for(const row of $$('[data-model-row]')){
    const current=state.scheduler.states[row.dataset.modelRow]||'unloaded',loaded=current==='loaded',busy=['loading','unloading'].includes(current);
    const load=row.querySelector('[data-load]'),unload=row.querySelector('[data-unload]');
    load.hidden=loaded;unload.hidden=!loaded;load.disabled=busy;unload.disabled=busy;
  }
}
async function control(id,action){try{const j=await api(`/api/models/${encodeURIComponent(id)}/${action}`,{});toast(`${action==='load'?'Loading':'Unloading'} ${id} · job ${j.id.slice(0,8)}`);await refresh();}catch(e){toast(e.message);}}
function runtimeControl(c,m){
  const value=(m[c.scope]||{})[c.key], name='runtime_'+c.key;
  const cpuThreads=c.key==='INFERENCE_NUM_THREADS',defaultLabel=cpuThreads?'Device default':c.default_label||'Runtime default';
  const attrs=`name="${name}" data-runtime-key="${esc(c.key)}" data-runtime-scope="${c.scope}" data-runtime-kind="${c.kind}"`;
  let input;
  if(c.kind==='select'||c.kind==='boolean'){
    const options=c.kind==='boolean'?[['true','Enabled'],['false','Disabled']]:c.options;
    const selected=value===undefined?'':String(value);
    const choices=[['','Runtime default'],...options];
    if(!choices.some(([v])=>v===selected))choices.push([selected,selected+' · custom']);
    input=`<select ${attrs}>${choices.map(([v,label])=>`<option value="${esc(v)}" ${v===selected?'selected':''}>${esc(label)}</option>`).join('')}</select>`;
  }else{
    input=`<input ${attrs} type="${c.kind==='integer'?'number':'text'}" value="${esc(value??'')}" placeholder="${esc(defaultLabel)}" ${c.kind==='integer'?`min="${c.minimum??0}" max="2147483647" step="1"`:''}>`;
  }
  const help=cpuThreads?'Blank uses the CPU inference threads setting under Devices. A value here overrides that default for this model.':c.help||'';
  return `<label data-help="${esc(help)}">${esc(c.label)}${input}</label>`;
}
function runtimeSection(section,m){return (state.runtime_controls||[]).filter(c=>c.section===section).map(c=>runtimeControl(c,m)).join('');}
function sparsePrefillSection(){
  const number=(key,label,limits,help)=>{
    const value=state.hardware?.sparse_prefill_defaults?.[key];
    const fallback=Number.isFinite(value)?' · '+(Number.isInteger(value)?value:Number(value.toPrecision(7))):'';
    return `<label data-help="${help}">${label}<input type="number" data-sparse-key="${key}" ${limits} placeholder="Runtime default${fallback}"></label>`;
  };
  return `<div data-sparse-prefill>
    <h2>Sparse attention</h2>
    <label data-help="Optional sparse prefill can speed up long prompts. Off leaves the model attention unchanged.">Sparse prefill<select id="sparse-prefill-mode"><option value="">Off</option><option value="TRISHAPE">Tri-shape</option><option value="XATTENTION">XAttention</option></select></label>
    <p class="fine placement-warning" role="status" data-xattention-cache-warning hidden>On this Intel GPU runtime, XAttention requires an INT8 or FP16 KV cache. Automatic precision can select unsupported INT4 on an INT4 model. Choose INT8 · u8 or FP16.</p>
    <details data-sparse-options hidden><summary>Advanced sparse settings</summary><div class="grid three">
      <div data-sparse-for="both" hidden>${number('num_last_dense_tokens_in_prefill','Final dense tokens','min="0" step="1"','Process the end of the prompt with full attention. The runtime rounds to its working block or chunk size.')}</div>
      <div data-sparse-for="TRISHAPE" hidden>${number('num_retained_start_tokens_in_cache','Retained start tokens','min="0" step="1"','Keep this many tokens from the beginning of the prompt visible during sparse prefill.')}</div>
      <div data-sparse-for="TRISHAPE" hidden>${number('num_retained_recent_tokens_in_cache','Retained recent tokens','min="0" step="1"','Keep this many recently processed tokens visible during sparse prefill.')}</div>
      <div data-sparse-for="XATTENTION" hidden>${number('xattention_threshold','Attention threshold','min="0" max="1" step="any"','Fraction of estimated attention to retain. Higher values generally select more blocks.')}</div>
      <div data-sparse-for="XATTENTION" hidden>${number('xattention_block_size','Attention scoring block size','min="1" step="1"','Size in tokens of each block scored during prefill. Checkpoint spacing uses the KV cache block size.')}</div>
      <div data-sparse-for="XATTENTION" hidden>${number('xattention_stride','Stride','min="1" step="1"','Spacing used when sampling attention scores within a block.')}</div>
    </div></details></div>`;
}
function sparsePrefillMode(values){
  return values.use_sparse_attention===true?(values.sparse_attention_config?.mode??'TRISHAPE'):'';
}
function syncMtpControls(form,values){
  if(form.dataset.d10Runtime==='true')return;
  const mtp=form.elements.mtp_enabled,active=mtp.value==='true';
  const sparse=form.querySelector('#sparse-prefill-mode');
  const xattention=sparsePrefillMode(values)==='XATTENTION';
  const prefix=form.elements.runtime_enable_prefix_caching;
  const saved=values.enable_prefix_caching;
  const mtpCache=state.hardware?.mtp_prefix_caching_supported;
  const device=form.elements.device;
  const stateful=device.dataset.statefulSplit==='true'||form.elements.plugin_config.dataset.stateful==='true';
  const unavailable=device.value.startsWith('NPU')||stateful;
  const paused=active&&mtpCache===false;
  const zeroInterval=values.cache_interval_multiplier===0||values.checkpoint_spacing_tokens===0;
  // An older registry may contain both. Keep a way to switch either one off.
  mtp.disabled=xattention&&!active;
  form.elements.mtp_device.disabled=xattention;
  form.elements.mtp_num_assistant_tokens.disabled=xattention;
  sparse.querySelector('option[value="XATTENTION"]').disabled=active;
  mtp.dataset.help=xattention
    ?'XAttention is selected. The OpenVINO MTP graph lacks the input XAttention needs. Choose Off or Tri-shape under Sparse prefill to enable MTP.'
    :mtpCache===false?'This GenAI build pauses prefix caching during MTP. Choose Off or Tri-shape for sparse prefill.'
    :'MTP uses the exported draft head. Sampling with prompt reuse can be incompatible with linear attention. If rejected, disable reuse or set temperature to 0.';
  sparse.dataset.help=active
    ?'MTP is enabled. Turn it off to select XAttention. Tri-shape uses a different prefill method.'
    :'Off leaves the model attention unchanged. Tri-shape and XAttention are optional prefill modes. Selecting XAttention disables the MTP control.';
  if(active&&xattention){
    const conflict='This model has MTP and XAttention selected. Switch MTP off or choose Off or Tri-shape under Sparse prefill before saving.';
    mtp.dataset.help=conflict;
    sparse.dataset.help=conflict;
  }
  prefix.disabled=unavailable||paused;
  const defaults=state.hardware?.scheduler_defaults||{};
  const defaultLabel='LazyRig default · '+(zeroInterval||unavailable||paused||(active&&mtpCache==null)?'Disabled':'Enabled');
  prefix.options[0].text=defaultLabel;
  prefix.value=prefix.disabled?'false':saved===undefined?'':String(saved);
  const preference=saved===undefined?'LazyRig default':saved?'Enabled':'Disabled';
  prefix.dataset.help=unavailable?'Cross-request prefix caching requires a paged-attention CPU or GPU worker. Your saved preference applies when the model uses one.'
    :paused?`This GenAI build pauses prefix caching during MTP. Switching MTP off restores your saved choice (${preference}).`
    :active&&mtpCache==null?'This GenAI build does not report MTP cache compatibility. Enable explicitly to try shared prefix caching.'
    :'LazyRig enables shared prompt prefixes on paged-attention workers. Choose Disabled to opt out for this model. Reloading the worker clears its cache.';
  const batch=form.elements.runtime_max_num_batched_tokens;
  const customScheduler=active||Object.keys(values).some(key=>key!=='sparse_attention_config'&&(key!=='use_sparse_attention'||values.use_sparse_attention));
  if(unavailable)batch.placeholder='Unused on this placement';
  else if(batch.dataset.qwenDefault)batch.placeholder=batch.dataset.qwenDefault;
  else if(!customScheduler)batch.placeholder='Auto (no cap on paged attention)';
  else batch.placeholder=Number.isSafeInteger(defaults.max_num_batched_tokens)?'Runtime default · '+defaults.max_num_batched_tokens:'Runtime default';
  const step=values.max_num_batched_tokens??defaults.max_num_batched_tokens;
  const spacing=form.elements.runtime_checkpoint_spacing_tokens.valueAsNumber;
  const onDemand=!values.cache_size&&!values.num_kv_blocks&&!values.num_linear_attention_blocks;
  const note=form.querySelector('[data-prefix-cache-status]');
  let status='';
  if(unavailable)status='This placement uses a stateful text pipeline. Shared prompt prefixes require paged attention on CPU or GPU.';
  else if(paused)status='This GenAI build pauses prefix caching during MTP. Switch MTP off or select a runtime with MTP prefix-cache support.';
  else if(saved===false)status='Prompt prefix reuse is disabled. Enable it to reuse checkpoints across requests.';
  else if(zeroInterval)status='A zero checkpoint interval disables the default prefix reuse. Enter a positive interval or clear it to use adaptive spacing.';
  else if(onDemand&&step>0&&spacing>0&&step%spacing!==0){
    const effect=step<spacing?'can yield zero cache hits':'can restore only part of a shared prefix';
    status=`With on-demand cache allocation, ${spacing}-token checkpoints and a ${step}-token scheduler step ${effect} on hybrid models. Try a step of ${spacing} tokens or set an initial attention cache.`;
  }
  note.textContent=status;
  note.hidden=!note.textContent;
}
function bindCheckpointControls(form,write){
  const multiplier=form.elements.runtime_cache_interval_multiplier;
  const spacing=form.elements.runtime_checkpoint_spacing_tokens;
  const layouts=state.runtime_controls.find(c=>c.key==='checkpoint_spacing_tokens').block_tokens;
  const device=form.elements.device;
  const multiplierKey=multiplier.dataset.runtimeKey,spacingKey=spacing.dataset.runtimeKey;
  function blockSize(mode){
    const layout=layouts[device.value.split('.')[0]];
    return layout?.[mode]??layout?.default;
  }
  function sync(values){
    const mode=sparsePrefillMode(values),xattention=mode==='XATTENTION',block=blockSize(mode);
    const modeName=mode==='TRISHAPE'?'Tri-shape':xattention?'XAttention':'dense attention';
    const raw=values[multiplierKey],fixed=values[spacingKey];
    const tokens=fixed??(raw!=null&&block?raw*block:null);
    const blocks=raw??(tokens!=null&&block&&tokens%block===0?tokens/block:null);
    multiplier.readOnly=xattention;
    spacing.readOnly=!xattention;
    for(const [input,value] of [[multiplier,blocks],[spacing,tokens]]){
      const display=value==null?'':String(value);
      if(input.value!==display)input.value=display;
      input.placeholder=block||!input.readOnly?'Runtime default · adaptive':'Unavailable for this device';
      input.setCustomValidity('');
    }
    if(fixed!=null&&blocks==null&&block)multiplier.placeholder='Requires whole cache blocks';
    spacing.step=String(block||1);
    spacing.max=String(Number(multiplier.max)*(block||1));
    let problem='';
    if(raw!=null&&fixed!=null)problem='Choose one checkpoint setting in the scheduler JSON.';
    else if(fixed!=null&&!block)problem='Fixed checkpoint spacing needs a paged-attention CPU or GPU placement.';
    else if(fixed!=null&&fixed%block!==0)problem=`Enter a multiple of ${block} tokens for ${device.value}, or clear the setting for adaptive spacing.`;
    else if(tokens===0&&values.enable_prefix_caching===true)problem='Checkpoint spacing must be positive when prefix caching is enabled.';
    (xattention?spacing:multiplier).setCustomValidity(problem);
    const pageSize=block?`${block} tokens per KV cache block on ${device.value}`:'the KV cache block size of the selected device';
    multiplier.dataset.help=xattention
      ?`Read-only with XAttention. LazyRig divides token spacing by ${pageSize} to get this multiplier.`
      :`With ${modeName}, enter the number of KV cache blocks between checkpoints. Clear it for the runtime default. XAttention calculates the multiplier from token spacing.`;
    spacing.dataset.help=xattention
      ?`With XAttention, set the spacing${block?` in multiples of ${block} tokens per KV cache block on ${device.value}`:''}. LazyRig calculates the multiplier. Clear this field for adaptive spacing.`
      :`Read-only with ${modeName}. Spacing is the multiplier times ${pageSize}. Select XAttention to edit spacing directly.`;
  }
  for(const [input,other] of [[multiplier,spacing],[spacing,multiplier]]){
    input.addEventListener('input',()=>write(values=>{
      delete values[other.dataset.runtimeKey];
      if(input.value==='')delete values[input.dataset.runtimeKey];
      else values[input.dataset.runtimeKey]=input.valueAsNumber;
    }));
  }
  function switchMode(values,nextMode){
    const oldMode=sparsePrefillMode(values);
    if((oldMode==='XATTENTION')===(nextMode==='XATTENTION'))return;
    const oldBlock=blockSize(oldMode),newBlock=blockSize(nextMode);
    const raw=values[multiplierKey];
    const tokens=values[spacingKey]??(raw!=null&&oldBlock?raw*oldBlock:null);
    if(tokens==null)return;
    if(nextMode!=='XATTENTION'&&newBlock&&tokens%newBlock===0){
      values[multiplierKey]=tokens/newBlock;
      delete values[spacingKey];
    }else{
      values[spacingKey]=tokens;
      delete values[multiplierKey];
    }
  }
  return {sync,switchMode};
}
function bindSparsePrefill(form,readObject){
  const section=form.querySelector('[data-sparse-prefill]');
  if(!section)return;
  const mode=section.querySelector('#sparse-prefill-mode'),field=form.elements.scheduler_config;
  const inputs=[...section.querySelectorAll('[data-sparse-key]')];
  const options=section.querySelector('[data-sparse-options]');
  const cacheWarning=section.querySelector('[data-xattention-cache-warning]');
  const checkpoints=bindCheckpointControls(form,write);
  function showCacheWarning(){
    const device=placementDevices().find(d=>d.id===form.elements.device.value);
    cacheWarning.hidden=mode.value!=='XATTENTION'||!state.hardware?.xattention_gpu_int4_limited||
      !device||device.detected===false||!/^GPU(?:\.\d+)*$/.test(device.id)||device.support_level!=='supported';
  }
  form.elements.device.addEventListener('change',()=>{
    showCacheWarning();
    try{
      const values=readObject(field);
      checkpoints.sync(values);
      syncMtpControls(form,values);
    }catch(error){field.setCustomValidity(error.message);}
  });
  let lastMode='';
  function showMode(value){
    mode.value=value;options.hidden=!value;
    for(const group of section.querySelectorAll('[data-sparse-for]')){
      group.hidden=!value||(group.dataset.sparseFor!=='both'&&group.dataset.sparseFor!==value);
      const input=group.querySelector('input');
      if(input)input.disabled=group.hidden;
    }
    showCacheWarning();
    lastMode=value;
  }
  function fromJSON(values){
    const active=values.use_sparse_attention===true;
    const config=active?(values.sparse_attention_config||{}):{};
    for(const input of inputs)input.value=config[input.dataset.sparseKey]??'';
    showMode(sparsePrefillMode(values));
    checkpoints.sync(values);
    syncMtpControls(form,values);
  }
  function write(change){
    try{
      const values=readObject(field);
      change(values);
      field.value=JSON.stringify(values,null,2);
      field.setCustomValidity('');
      checkpoints.sync(values);
      syncMtpControls(form,values);
    }catch(error){
      showMode(lastMode);
      field.setCustomValidity(error.message);
      UI.reveal(field);
      field.reportValidity();
    }
  }
  mode.addEventListener('change',()=>write(values=>{
    checkpoints.switchMode(values,mode.value);
    showMode(mode.value);
    if(!mode.value){
      delete values.use_sparse_attention;
      delete values.sparse_attention_config;
      for(const input of inputs)input.value='';
      return;
    }
    const config={mode:mode.value};
    for(const input of inputs){
      if(!input.disabled&&input.value!=='')config[input.dataset.sparseKey]=Number(input.value);
    }
    values.use_sparse_attention=true;
    values.sparse_attention_config=config;
  }));
  for(const input of inputs)input.addEventListener('input',()=>write(values=>{
    const config=values.sparse_attention_config??{mode:mode.value};
    if(typeof config!=='object'||Array.isArray(config))throw new Error('sparse_attention_config must be a JSON object');
    if(input.value==='')delete config[input.dataset.sparseKey];
    else config[input.dataset.sparseKey]=Number(input.value);
    values.sparse_attention_config=config;
  }));
  form.elements.mtp_enabled.addEventListener('change',()=>{
    try{syncMtpControls(form,readObject(field));}
    catch(error){field.setCustomValidity(error.message);}
  });
  fromJSON(readObject(field));
  return fromJSON;
}
function bindRuntimeControls(form){
  const object=field=>{const value=JSON.parse(field.value);if(!value||typeof value!=='object'||Array.isArray(value))throw new Error('Settings must be a JSON object');return value;};
  const plugin=form.elements.plugin_config;
  plugin.dataset.stateful=String(object(plugin).ATTENTION_BACKEND==='SDPA');
  const syncSparse=bindSparsePrefill(form,object);
  const controls=[...form.querySelectorAll('[data-runtime-key]')].filter(input=>!input.closest('[data-checkpoint-controls]'));
  for(const scope of ['plugin_config','scheduler_config']){
    const field=form.elements[scope];if(!field)continue;
    field.oninput=()=>{
      try{
        const values=object(field);field.setCustomValidity('');
        for(const input of controls.filter(c=>c.dataset.runtimeScope===scope)){
          const v=values[input.dataset.runtimeKey];
          if(input.tagName==='SELECT'&&v!==undefined&&![...input.options].some(o=>o.value===String(v)))input.add(new Option(String(v)+' · custom',String(v)));
          input.value=v===undefined?'':String(v);input.setCustomValidity('');
        }
        if(scope==='scheduler_config')syncSparse?.(values);
        else if(syncSparse){
          plugin.dataset.stateful=String(values.ATTENTION_BACKEND==='SDPA');
          syncMtpControls(form,object(form.elements.scheduler_config));
        }
      }catch(e){field.setCustomValidity(e.message);}
    };
  }
  for(const input of controls){
    input.oninput=input.onchange=()=>{
      const field=form.elements[input.dataset.runtimeScope];
      try{
        const values=object(field),value=input.value.trim(),kind=input.dataset.runtimeKind,k=input.dataset.runtimeKey;
        if(value==='')delete values[k];
        else values[k]=kind==='integer'?Number(value):kind==='boolean'?value==='true':kind==='streams'&&/^\d+$/.test(value)?Number(value):value;
        field.value=JSON.stringify(values,null,2);field.setCustomValidity('');input.setCustomValidity('');
        if(['enable_prefix_caching','max_num_batched_tokens','cache_size'].includes(k))syncSparse?.(values);
      }catch(e){input.setCustomValidity('Fix the advanced '+input.dataset.runtimeScope+' JSON first: '+e.message);}
    };
  }
}
function imageSchedulerSection(m){
  const info=m.diffusion_scheduler_info||{},saved=m.diffusion_scheduler||{},overrides=saved.config||{};
  const turbo=info.qwen_generation_defaults?.guidance_scale===1;
  const controls=(info.controls||[]).map(c=>{
    const value=overrides[c.key],fallback=info.export_config?.[c.key],attributes=`data-diffusion-key="${esc(c.key)}" data-kind="${c.kind}"`;
    const input=c.kind==='boolean'?`<select ${attributes}><option value="">Export default${fallback===undefined?'':` · ${fallback}`}</option><option value="true" ${value===true?'selected':''}>Enabled</option><option value="false" ${value===false?'selected':''}>Disabled</option></select>`:`<input ${attributes} type="number" step="${c.kind==='integer'?'1':'any'}" value="${esc(value??'')}" placeholder="Export default${fallback===undefined?'':` · ${fallback}`}">`;
    return `<label>${esc(c.label)}${input}</label>`;
  }).join('');
  return `<h2>Diffusion scheduler</h2>
    <label>Sampler<select name="image_scheduler_type">${(info.types||['AUTO']).map(type=>`<option value="${type}" ${(saved.type||'AUTO')===type?'selected':''}>${type==='AUTO'?'Export default (recommended)':type}</option>`).join('')}</select></label>
    ${controls?`<div class="grid three">${controls}</div>`:''}
    <details><summary>Scheduler overrides and effective configuration</summary><label>Overrides · JSON<textarea name="image_scheduler_json" class="json" rows="5">${esc(JSON.stringify(overrides,null,2))}</textarea></label><pre>${esc(JSON.stringify(info.effective_config||{},null,2))}</pre></details>
    ${turbo?'<p class="fine">OpenVINO GenAI computes its own noise schedule for the selected step count. Results can differ from the official Turbo examples.</p>':''}
    <div class="actions"><button type="button" id="reset-image-scheduler" class="secondary">Use export scheduler defaults</button>${info.qwen_reference?`<button type="button" id="qwen-reference-settings" class="secondary">${turbo?'Use Qwen Turbo defaults':'Use Qwen official defaults'}</button>`:''}</div>
    `;
}
function bindImageScheduler(form,m){
  const field=form.elements.image_scheduler_json,type=form.elements.image_scheduler_type,controls=[...form.querySelectorAll('[data-diffusion-key]')];
  const read=()=>{const v=JSON.parse(field.value);if(!v||Array.isArray(v)||typeof v!=='object')throw new Error('Scheduler overrides must be a JSON object');return v;};
  const sync=()=>{try{const values=read();for(const c of controls)c.value=values[c.dataset.diffusionKey]==null?'':String(values[c.dataset.diffusionKey]);field.setCustomValidity('');}catch(e){field.setCustomValidity(e.message);}};
  field.oninput=sync;
  for(const input of controls)input.onchange=input.oninput=()=>{try{const v=read(),k=input.dataset.diffusionKey;if(input.value==='')delete v[k];else v[k]=input.dataset.kind==='boolean'?input.value==='true':Number(input.value);field.value=JSON.stringify(v,null,2);field.setCustomValidity('');}catch(e){field.setCustomValidity(e.message);}};
  $('#reset-image-scheduler').onclick=()=>{type.value='AUTO';field.value='{}';sync();};
  const kleinDefaults=m.diffusion_scheduler_info?.klein_generation_defaults;
  if(kleinDefaults)form.querySelector('[data-klein-defaults]').onclick=()=>{
    for(const [key,val] of Object.entries(kleinDefaults))form.elements['gen_'+key].value=String(val);
    form.elements.gen_steps.dispatchEvent(new Event('input',{bubbles:true}));
  };
  if(m.diffusion_scheduler_info?.qwen_reference)$('#qwen-reference-settings').onclick=()=>{
    type.value='AUTO';field.value='{}';sync();
    form.elements.gen_guidance_scale.value='';
    for(const [k,v]of Object.entries(m.diffusion_scheduler_info.qwen_generation_defaults))form.elements['gen_'+k].value=String(v);
    for(const axis of ['width','height'])form.elements['max_'+axis].value='2752';
    form.elements.image_negative_prompt_enabled.checked=false;form.elements.image_negative_prompt_enabled.onchange();
    form.elements.gen_max_sequence_length.value='';
    form.elements.gen_width.dispatchEvent(new Event('input',{bubbles:true}));
  };
}
function syncModelEditorTriggers(){
  for(const button of $$('[data-edit]')){
    button.setAttribute('aria-controls','model-editor');
    button.setAttribute('aria-haspopup','dialog');
    button.setAttribute('aria-expanded',String(button.dataset.edit===selectedModel&&$('#model-editor').open));
  }
}
function openLoraPreset(model){
  const dialog=$('#lora-preset-dialog'), form=$('#lora-preset-form');
  form.reset();
  $('#lora-base-name').textContent='Base model · '+model.id;
  form.onsubmit=async event=>{
    event.preventDefault();
    const button=event.submitter||form.querySelector('[type="submit"]');
    button.disabled=true;
    try{
      const fields=form.elements;
      const preset=await api('/api/models',{id:fields.namedItem('id').value.trim(),base_model:model.id,
        lora:{path:fields.path.value.trim(),strength:fields.strength.valueAsNumber}});
      UI.close(dialog);
      await refresh(true);
      toast('LoRA preset created · '+preset.id);
    }catch(error){toast(error.message);}
    finally{button.disabled=false;}
  };
  UI.open(dialog);
}
// Report only acknowledged current-worker values. A saved Manual slider
// value is a preference, never the source of Automatic residency.
function kvLiveLabel(data) {
  if(!data)return 'Automatic';
  if(data.poisoned)return 'Automatic · cache stopped';
  if(!data.allocated)return 'Automatic · awaiting first allocation';
  return 'Automatic · '+data.gpu_banks+' GPU / '+data.host_banks+' RAM';
}
function kvLiveDetail(data) {
  if(!data)return '';
  if(data.poisoned)return 'The worker could not verify its cache bindings. Unload before retrying.';
  const mib=n=>(Number(n)/1048576).toFixed(1)+' MiB';
  const ms=n=>(Number(n)/1000).toFixed(2)+' ms';
  const text=[kvLiveLabel(data),data.reason];
  if(data.allocated){
    text.push(Number(data.pages).toLocaleString()+' of '+Number(data.ceiling_pages).toLocaleString()+' physical pages',
      mib(data.actual_host_bytes)+' host cache including index data',
      mib(data.available_gpu)+' GPU headroom before '+mib(data.reserve_bytes)+' reserve',
      data.demotions+' to RAM / '+data.promotions+' to GPU',
      'Total move stalls '+ms(data.total_stall_us)+', resizing '+ms(data.total_resize_stall_us));
    if(data.last_bank!=null){
      text.push('Last bank '+(data.last_bank+1)+' '+data.last_result+' in '+ms(data.last_stall_us));
      if(data.last_result==='committed')text.push('Observed drops at last move: adapter '+mib(data.adapter_drop_bytes)+
        ', process '+mib(data.process_drop_bytes)+', allocator '+mib(data.plugin_drop_bytes)+'. Negative means increased use.');
    }
  }
  return text.filter(Boolean).join(' · ');
}
function updateKvState(form,model){
  const slot=form?.querySelector('#kv-live-state');
  if(!slot)return;
  const current=model?.long_context?.enabled&&model.long_context.adaptive!==false?model.kv_live:null;
  const text=kvLiveDetail(current);
  if(slot.textContent!==text)slot.textContent=text;
  slot.hidden=!text;
}

function kvBudget(lc,record) {
  if(!lc?.planning||lc.blocked)return null;
  const get=id=>state.scheduler.devices.find(d=>d.id===id);
  const gpu=get(lc.device), b=Number(gpu?.budget_gib), total=Number(gpu?.total_memory_gib);
  const model=Number(record.memory_gib);
  const required=Math.max(model,lc.planning.minimum_gib,record.expert_percent>0?0:lc.planning.weight_floor_gib);
  if(!Number.isFinite(model)||model<=0||!Number.isFinite(b)||b<=0)return null;
  const format=x=>Number(x.toFixed(4)).toString();
  const summary=[lc.device+' · model '+format(model)+' GiB · scheduler '+format(Math.max(b,required))+' GiB / '+format(b)+' GiB budget'];
  const warnings=[];
  let adjust=lc.device;
  if(total>0&&required>total){
    warnings.push('The reservation exceeds reported device capacity. Review the model settings or use a larger GPU.');
  }else if(required>b){
    warnings.push('Load needs a planning budget of at least '+format(Math.ceil(required*10)/10)+' GiB on '+lc.device+'.');
  }
  const p=lc.planning, rate=record.expert_percent, cpu=get('CPU'), bytes=p.pair_bytes?.[record.precision];
  if(rate>0&&cpu&&bytes&&record.limit>0){
    const pages=Math.ceil(record.limit/p.page_tokens)+p.reserve_pages;
    const host=Math.ceil((p.language_bytes+p.ngram_bytes+pages*(p.host_index_bytes+(lc.adaptive!==false?lc.bank_total:record.banks)*bytes))/1024**3);
    summary.push('CPU RAM · '+host+' GiB for mapped files and host K/V / '+format(Number(cpu.budget_gib))+' GiB budget');
    if(host>Number(cpu.budget_gib)){
      if(!warnings.length)adjust='CPU';
      warnings.push('Mapped files and host K/V exceed the CPU planning budget.');
    }
    const floor=(Math.ceil(p.language_bytes*(100-rate)/100)+(lc.adaptive!==false?Math.min(pages,64)*lc.bank_total:pages*(lc.bank_total-record.banks))*bytes)/1024**3;
    if(model<floor)warnings.push('Raise the GPU reservation, increase offload or reduce context before loading.');
  }
  return {summary:summary.join(' · '),warning:warnings.join(' '),adjust};
}
function experimentalControls(lc,on,banks) {
  if(!lc)return '';
  const d=lc.d11||{};
  const trial=(d.status==='Incompatible'?'Retry with Load after fixing the dependency, or switch off for stock.':
               d.passed||d.status==='Verified'?'':'Try experimental on your next Load. A failed check leaves this model unloaded.');
  if(lc.blocked)return '<div class="r4b-control"><label class="checkbox"><input id="long-context-switch" role="switch" type="checkbox" '+(on?'checked':'')+'>K/V offload (Experimental)</label><p class="fine" role="alert">'+esc(lc.blocked)+'</p><p id="r4b-save-note" class="fine" role="status">Turn off experimental mode and save to restore stock settings.</p></div>';
  const nativeNote=lc.native_gguf?'Native GGUF. Enabling K/V verifies the decoder graph and reads the whole file.':'';
  const bankCount=Number.isInteger(banks)?banks:0;
  const dense=lc.bank_kind==='dense';
  return '<div class="r4b-control">'+
    '<label class="checkbox"><input id="long-context-switch" role="switch" type="checkbox" aria-describedby="d11-compatibility" '+(on?'checked':'')+'>K/V offload (Experimental)</label>'+
    '<p class="fine" id="d11-compatibility" role="status">'+esc([d.reference,d.status,d.message,trial,nativeNote].filter(Boolean).join(' · '))+'</p>'+
    (on?'<label class="kv-placement-switch" for="kv-placement-auto"><span>Automatic K/V placement</span>'+
      '<input type="checkbox" role="switch" class="switch-track" id="kv-placement-auto" name="kv_adaptive" aria-describedby="kv-mode-help kv-mode-warning" '+(lc.adaptive!==false?'checked':'')+'></label>'+
      '<p class="fine" id="kv-mode-help"></p><p class="fine placement-warning" id="kv-mode-warning" role="status" hidden></p>'+
      '<p class="fine" id="kv-live-state" hidden></p>':'')+
    '<div id="kv-manual" '+(!on||lc.adaptive!==false?'hidden':'')+'>'+
    '<label for="kv-ram-offload">'+(dense?'Dense K/V banks in RAM':'Packed K/V banks in RAM')+'<input class="d10-bank-slider" type="range" id="kv-ram-offload" name="kv_ram_offload_banks" min="0" max="'+lc.bank_total+'" step="1" value="'+bankCount+'" '+(on?'':'disabled')+' aria-describedby="kv-ram-help" aria-valuetext="'+bankCount+' of '+lc.bank_total+' banks in RAM"></label>'+
    '<div class="d10-bank-scale"><span>0</span><output id="d10-bank-value" for="kv-ram-offload">'+bankCount+' of '+lc.bank_total+' banks</output><span>'+lc.bank_total+'</span></div>'+
    '<p class="fine" id="kv-ram-help">'+(dense?'Dense K/V supports U4, U8, FP16 and BF16. More RAM banks can save VRAM but slow deep-context decode.':'Applies only to packed K/V pairs. Attention index data also uses RAM. Fewer offloaded banks need more VRAM; lower the context limit if the model cannot load.')+'</p></div>'+
    (on?'<p class="fine" id="d11-allocation"></p><p class="fine placement-warning" id="d11-budget-note" role="status" hidden></p><button type="button" class="secondary" id="d11-budget-edit" hidden>Device settings</button>':'')+
    (on&&lc.shares_system_memory?'<p class="fine">This integrated GPU shares system RAM. The slider changes allocation placement, not the physical amount of RAM available.</p>':'')+
    '<p id="r4b-save-note" class="fine" role="status">'+(on&&!lc.verified?'The first save verifies the export. ':'')+'Changes to the runtime may unload the model. Click Load when ready.</p>'+
    '</div>';
}

function expertControls(lc,on){
  if(!lc||lc.blocked||!on)return '';
  return (on&&lc.expert_available?'<label for="d11-expert-percent">Expert offload (%)<input id="d11-expert-percent" name="experimental_expert_percent" type="number" min="0" max="100" step="1" required value="'+esc(lc.expert_percent)+'" aria-describedby="d11-expert-help d11-expert-state"></label>'+
      '<p class="fine" id="d11-expert-help">0 keeps expert weights on the GPU. 1–100 streams eligible weights from the mapped file. The same GPU runs all expert math. Stock settings stay separate.</p>'+
      '<p class="fine" id="d11-expert-state" role="status"></p>':'');
}
function bindExperimental(form,id,lc,on) {
  if(!lc)return;
  const slider=form.elements.kv_ram_offload_banks;
  const updateBanks=()=>{
    const n=slider.valueAsNumber, max=Number(slider.max);
    slider.style.setProperty('--bank-share',String(n/Math.max(1,max)*100)+'%');
    slider.setAttribute('aria-valuetext',n+' of '+max+' banks in RAM');
    form.querySelector('#d10-bank-value').value=n+' of '+max+' banks';
  };
  if(slider)updateBanks();
  const restoring=lc.enabled&&!on;
  if(!on&&!restoring)return;
  const lock=(control,reason)=>{
    if(!control)return;
    control.disabled=true;
    control.dataset.d10Lock='true';
    control.dataset.help=reason;
    control.title=reason;
    const label=control.closest('label');
    if(label)label.dataset.help=reason;
    const reset=control.closest('.model-field-with-reset')?.querySelector('[data-reset-field]');
    if(reset){reset.disabled=true;reset.dataset.d10Lock='true';reset.title=reason;}
  };
  if(restoring)form.dataset.restoring='true';
  if(restoring||lc.blocked){
    if(lc.blocked&&on)form.querySelector('[type=submit]').disabled=true;
    // Registration removal is independent of the unavailable export and its settings.
    form.querySelectorAll('section :is(input,select,button,textarea):not(#long-context-switch):not(#remove-model):not(#d10-preset):not([data-save-preset]):not([data-delete-preset])').forEach(
      el=>lock(el,'Save the mode change to restore and edit the stock preferences.'));
    return;
  }
  form.dataset.d10Runtime='true';
  const fields=form.elements, max=lc.context_limit, dense=lc.bank_kind==='dense', generic=!lc.tiled_indexed;
  const contextHelp=document.createElement('p');
  contextHelp.className='fine d10-context-note';
  contextHelp.id='d10-context-note';
  contextHelp.textContent='Model context limit: '+max.toLocaleString()+' tokens. Input (including images) and output share your configured context. Saving does not reserve memory. Larger configurations may not fit.';
  fields.context_limit.closest('label').after(contextHelp);
  fields.context_limit.setAttribute('aria-describedby',contextHelp.id);
  fields.context_limit.closest('label').dataset.help=contextHelp.textContent;
  function fitLimits(){
    fields.gen_max_tokens.max=String(fields.context_limit.valueAsNumber||max);
  }
  for(const [field,min,limit] of [[fields.context_limit,128,max],[fields.gen_max_tokens,1,max]]){
    field.required=field===fields.context_limit;field.min=min;field.max=limit;field.step=1;
  }
  const draft=fields.mtp_num_assistant_tokens;
  draft.max=String(lc.mtp_draft_max);
  function updateMtp(){
    draft.disabled=fields.mtp_enabled.value!=='true';
    draft.required=!draft.disabled;
    fitLimits();
  }
  fields.mtp_enabled.addEventListener('change',updateMtp);
  fields.context_limit.addEventListener('input',fitLimits);
  updateMtp();
  fields.mtp_device.disabled=fields.mtp_enabled.value!=='true';
  fields.mtp_enabled.addEventListener('change',()=>{fields.mtp_device.disabled=fields.mtp_enabled.value!=='true';});
  const note=(section,help)=>{
    const p=document.createElement('p');
    p.className='fine r4b-note';p.textContent=help;
    form.querySelector('[data-settings-section="'+section+'"]').prepend(p);
  };
  fields.device.onchange=()=>updateMemoryDefault(form,false);
  if(generic){
    const message=fields.pipeline.value!=='vlm'?'':lc.vision_input?'Images use the vision encoder and count toward the context limit. Each request processes its full history.':'This export has no supported image input path with K/V offload. Turn it off for stock vision.';
    const draftNote=fields.mtp_enabled.querySelector('[value="true"]').disabled?'':'Turn off K/V offload to use MTP on this layout.';
    if(message||draftNote)note('generation',[message,draftNote].filter(Boolean).join(' '));
  }else{
    if(fields.pipeline.value==='vlm'&&!lc.vision_input)note('generation','The vision components do not match this K/V route. Use stock mode for images.');
    note('generation','MTP requires Expert offload at 0% and prompt reuse off. Draft placement is separate.');
  }
  if(generic){
    // A carried unsupported choice must remain visible and removable.
    fields.mtp_enabled.querySelector('[value="true"]').disabled=fields.mtp_enabled.value!=='true';
    if(fields.mtp_enabled.value!=='true')lock(fields.mtp_enabled,'MTP is unavailable on this cache layout.');
  }
  note('runtime',lc.cold_only?'This K/V route supports one sequence and processes every request from scratch.':dense?'One sequence. Prompt reuse uses complete K/V pages. Recurrent checkpoint spacing does not apply.':'K/V offload uses one sequence. Blank checkpoint spacing uses 32,768 tokens when prompt reuse is on.');
  note('advanced','The JSON editors and the simple controls edit the same settings. Only settings required by this cache layout or unsupported by the runtime are locked.');
  const reasons=lc.runtime_locks, precision=fields.runtime_KV_CACHE_PRECISION;
  if(precision&&lc.kv_cache_precisions?.length){
    for(const option of precision.options){
      const available=!option.value||lc.kv_cache_precisions.includes(option.value);
      option.disabled=!available;
      if(!available)option.title='Unavailable with this cache layout';
    }
    precision.title='K/V offload supports U4, U8, FP16 and BF16. Blank uses U4. This sets primary K/V storage only.';
  }
  for(const [key,reason] of Object.entries(reasons)){
    const field=fields['runtime_'+key];
    if(lc.cold_only&&key==='enable_prefix_caching'&&field?.value==='true')continue;
    // Keep an inherited conflict repairable without editing raw JSON.
    if(field?.value&&key!=='max_num_seqs'&&key!=='enable_prefix_caching'&&
       !(key==='cache_size'&&Number(field.value)===0)){
      field.title=reason;
      continue;
    }
    lock(field,reason);
  }
  form.querySelector('[data-memory-default]').onclick=()=>{
    fields.memory_gib.value=String(lc.runtime_defaults.memory_gib);
    fields.memory_gib.dispatchEvent(new Event('input',{bubbles:true}));
  };
  const sparse=form.querySelector('#sparse-prefill-mode');
  if(!sparse.value)lock(sparse,reasons.use_sparse_attention);
  else sparse.title=reasons.use_sparse_attention;
  fields.runtime_cache_size.placeholder='Reserved from context limit';
  fields.runtime_CACHE_DIR.placeholder='Off by default';
  const seqReason='1 sequence required by K/V offload. Your stock preference is kept separately.';
  lock(fields.runtime_max_num_seqs,seqReason);
  const seqLabel=document.createElement('span');
  seqLabel.className='fine';
  seqLabel.id='kv-sequence-limit';
  seqLabel.textContent='1 required by K/V offload';
  fields.runtime_max_num_seqs.closest('label').append(seqLabel);
  fields.runtime_max_num_seqs.setAttribute('aria-describedby',seqLabel.id);
  note('advanced',seqReason);
  const keepOne=()=>{fields.runtime_max_num_seqs.value='1';};
  fields.scheduler_config.addEventListener('input',keepOne);
  fields.scheduler_config.addEventListener('change',()=>{
    try{
      const value=JSON.parse(fields.scheduler_config.value);
      if(value&&typeof value==='object'&&!Array.isArray(value)&&
         (value.max_num_seqs===undefined||Number.isInteger(value.max_num_seqs)&&value.max_num_seqs>1)){
        value.max_num_seqs=1;
        fields.scheduler_config.value=JSON.stringify(value,null,2);
      }
    }catch{} // Ordinary JSON validation reports malformed edits.
    keepOne();
  });
  keepOne();
  fields.runtime_dynamic_split_fuse.closest('label').dataset.help='Off requires the entire prompt to fit within one scheduler step. This does not automatically change your batch size.';
  fields.runtime_NUM_STREAMS.closest('label').dataset.help='GPU decoder execution streams. Enter a positive integer or AUTO. This does not enable concurrent chats.';
  fields.runtime_INFERENCE_NUM_THREADS.closest('label').dataset.help='Limits CPU threads for N-gram embeddings and for a CPU MTP draft, if selected. Does not change the GPU decoder.';
  for(const key of ['SCHEDULING_CORE_TYPE','ENABLE_HYPER_THREADING','ENABLE_CPU_PINNING'])
    fields['runtime_'+key].closest('label').dataset.help='Applies to CPU N-gram embeddings and to a CPU MTP draft, if selected. OS and processor support still apply.';
  fields.runtime_COMPILATION_NUM_THREADS.closest('label').dataset.help='Limits build-time threads for the GPU decoder and GPU draft. Blank uses the runtime default.';
  const prefixStatus=form.querySelector('[data-prefix-cache-status]');
  const updatePrefixStatus=()=>{
    if(lc.cold_only){
      prefixStatus.textContent=lc.runtime_locks.enable_prefix_caching;
      prefixStatus.hidden=false;
      return;
    }
    if(dense){
      const on=fields.runtime_enable_prefix_caching.value==='true';
      prefixStatus.textContent=on?'Matching token prefixes can reuse complete K/V pages.':'Prompt reuse is off. Blank uses the default (off).';
      prefixStatus.hidden=false;
      return;
    }
    const enabled=fields.runtime_enable_prefix_caching.value!=='false';
    const hasMtp=fields.mtp_enabled.value==='true';
    prefixStatus.textContent=enabled&&hasMtp
      ? 'K/V offload (Experimental) supports prompt reuse with MTP off. Turn off one of the two settings before saving.'
      : enabled
        ? 'Prompt reuse is on for matching checkpoints in the previous prompt. Images must match in order. Video starts cold. Checkpoint spacing must align with the batch size.'
        : 'Prompt reuse is off. Enable it to reuse completed checkpoints across requests.';
    prefixStatus.hidden=false;
  };
  fields.runtime_enable_prefix_caching.addEventListener('change', updatePrefixStatus);
  fields.mtp_enabled.addEventListener('change', updatePrefixStatus);
  fields.scheduler_config.addEventListener('input', updatePrefixStatus);
  updatePrefixStatus();
  slider.addEventListener('input',updateBanks);
  slider.addEventListener('change',updateBanks);
  updateKvState(form,state.models.find(m=>m.id===id));
  const expert=fields.experimental_expert_percent;
  const budgetNote=form.querySelector('#d11-budget-note'),budgetEdit=form.querySelector('#d11-budget-edit');
  const autoOption=form.querySelector('#kv-placement-auto');
  const updateBudget=()=>{
    const automatic=autoOption.checked;
    form.querySelector('#kv-manual').hidden=slider.disabled=automatic;
    const help=form.querySelector('#kv-mode-help'),warning=form.querySelector('#kv-mode-warning');
    const gpu=lc.targets?.find(t=>t.id===fields.device.value);
    const shared=gpu?.shared_memory??(fields.device.value===lc.device&&lc.shares_system_memory===true);
    let reason='';
    if(automatic){
      if(shared)reason='This GPU shares system memory. Choose Manual or a dedicated GPU.';
      else if(fields.mtp_enabled.value==='true')reason='MTP uses a separate draft cache. Choose Manual or turn off MTP.';
      else if(fields.runtime_dynamic_split_fuse?.value==='false')reason='Enable dynamic split/fuse for chunked prefill or choose Manual.';
      else if(Number(fields.runtime_max_num_batched_tokens?.value)>4096)reason='Use up to 4096 tokens per scheduler step or choose Manual.';
      else if(Number(fields.runtime_NUM_STREAMS?.value)>1)reason='Use one GPU stream for live placement or choose Manual.';
    }
    help.textContent=automatic?
      'Starts packed banks on the GPU with one execution stream. As the cache grows, moves one bank at a time to RAM and back when headroom returns. '+(lc.tiled_indexed?'Index data also uses RAM. ':'')+
      'Changing mode applies on the next load.':'Manual: use a fixed number of banks in RAM. Changing mode applies on the next load.';
    warning.textContent=reason;
    warning.hidden=!reason;
    // Keep an existing Auto draft selected and invalid until the user resolves it.
    autoOption.disabled=shared&&!automatic;
    if(autoOption.disabled)help.textContent+=' Automatic requires a dedicated GPU.';
    autoOption.setCustomValidity(reason);
    const check=kvBudget({...lc,adaptive:automatic,device:fields.device.value},{memory_gib:fields.memory_gib.valueAsNumber,limit:fields.context_limit.valueAsNumber,
      banks:slider.valueAsNumber,precision:precision?.value||'u4',expert_percent:expert?.valueAsNumber});
    form.querySelector('#d11-allocation').textContent=check?check.summary+'. Planning only. Actual memory use varies.':'';
    budgetNote.textContent=check?.warning||'';
    budgetNote.hidden=budgetEdit.hidden=!check?.warning;
    if(check)budgetEdit.textContent='Open '+check.adjust+' settings';
    budgetEdit.onclick=()=>{if(check)editDevice(check.adjust);};
  };
  for(const event of ['input','change','device-budgets-changed','placement-applied'])form.addEventListener(event,updateBudget);
  updateBudget();
  if(expert){
    const status=form.querySelector('#d11-expert-state');
    const enable=fields.mtp_enabled.querySelector('[value="true"]');
    const draftUnavailable=enable.disabled;
    const updateExpert=()=>{
      const streaming=expert.valueAsNumber>0;
      enable.disabled=draftUnavailable||streaming;
      const reason=streaming?kvDeviceReason(lc,fields.device.value,true):'';
      const conflict=reason||(streaming&&fields.mtp_enabled.value==='true');
      const statusText=reason?reason:conflict?'Disable MTP in Generation or set Expert offload to 0%.':
        streaming?'Experimental combination. Leave GPU streams and performance hint blank. One GPU stream is used. MTP is unavailable.':
        'Expert streaming is off. K/V bank placement stays independent.';
      expert.setCustomValidity(conflict?statusText:'');
      status.textContent=statusText;
    };
    expert.addEventListener('input',updateExpert);
    form.addEventListener('placement-applied',updateExpert);
    fields.mtp_enabled.addEventListener('change',updateExpert);
    updateExpert();
  }
}

function experimentalBody(form,model,on,parse=UI.parseJSON) {
  const payload={model:model.id,experimental_long_context:on};
  if(on){
    const f=form.elements,generation={...model.generation};
    for(const input of form.querySelectorAll('input[name^="gen_"]')){
      const name=input.name.slice(4);
      if(input.value==='')delete generation[name];else generation[name]=input.valueAsNumber;
    }
    payload.experimental_device=f.device.value;
    if(f.experimental_expert_percent)payload.experimental_expert_percent=f.experimental_expert_percent.valueAsNumber;
    Object.assign(payload,{kv_adaptive:f.kv_adaptive.checked,kv_ram_offload_banks:Number(f.kv_ram_offload_banks.value),name:f.namedItem('name').value,enabled:f.enabled.checked,
      idle_timeout_seconds:Number(f.idle_timeout_seconds.value),context_limit:f.context_limit.valueAsNumber,
      memory_gib:f.memory_gib.valueAsNumber,
      generation,mtp:{enabled:f.mtp_enabled.value==='true',num_assistant_tokens:f.mtp_num_assistant_tokens.valueAsNumber||1,
        device:f.mtp_device.value},
      template_context:parse(form,'template_context'),
      plugin_config:parse(form,'plugin_config'),
      scheduler_config:parse(form,'scheduler_config')});
  }
  return payload;
}

// Folder and pipeline changes are registration edits, not preset values.
// Resolve them again on Save. A preview must never serve as proof of identity.
function registrationEdit(form,registered){
  const path=form.elements.path.value.trim(),pipeline=form.elements.pipeline.value;
  if(path===registered.path&&pipeline===registered.pipeline.replace(/-text$/,''))return null;
  return {scope:registered.presets.scope,path,pipeline};
}
function bindExportInspection(form,registered,lc){
  const f=form.elements, note=document.createElement('p');
  note.className='fine';
  note.id='export-inspection';
  note.setAttribute('role','status');
  note.hidden=true;
  f.path.closest('label').after(note);
  const slider=f.kv_ram_offload_banks, max=f.context_limit.max;
  let epoch=0,timer;
  function inspect(){
    const current=++epoch, edit=registrationEdit(form,registered);
    clearTimeout(timer);
    note.hidden=!edit;
    form.toggleAttribute('data-export-draft',!!edit);
    f.context_limit.max=max;
    if(!edit){note.textContent='';return;}
    note.textContent='Checking the selected export. Save verifies its files and settings again.';
    const request={purpose:'kv_registration',model:registered.id,registration_edit:edit,device:f.device.value};
    timer=setTimeout(async()=>{
      if(!form.isConnected||current!==epoch)return;
      try{
        const {layout,mtp_available}=await api('/api/models/inspect',request);
        if(!form.isConnected||current!==epoch)return;
        f.context_limit.max=String(layout.context_limit);
        const warnings=[];
        if(f.pipeline.value==='vlm'&&layout.vision_input===false)warnings.push('Images are unavailable with K/V offload on this export.');
        if(slider.valueAsNumber>layout.bank_total)warnings.push('Reduce the RAM bank count.');
        if(f.experimental_expert_percent?.valueAsNumber>0&&!layout.expert_available)warnings.push('Expert offload is unavailable on this export and device.');
        if(f.mtp_enabled.value==='true'&&(!mtp_available||!layout.tiled_indexed))warnings.push('MTP is unavailable on this export.');
        if(layout.kv_family!==lc.kv_family||layout.bank_total!==lc.bank_total)
          warnings.push('The layout has changed. Save and reopen to see the new bank range and device estimates.');
        note.textContent='Selected export · '+layout.bank_total+' '+layout.bank_kind+' K/V banks · '+
          layout.context_limit.toLocaleString()+' tokens. '+warnings.join(' ')+' Save rechecks all settings before replacing the registration.';
      }catch(error){
        if(form.isConnected&&current===epoch)
          note.textContent=error.message+' Choose a compatible export and pipeline or turn off K/V offload.';
      }
    },200);
  }
  for(const el of [f.path,f.pipeline,f.device])el.addEventListener('change',inspect);
  f.path.addEventListener('input',inspect);
  for(const el of [slider,f.experimental_expert_percent,f.mtp_enabled])el?.addEventListener('change',()=>{
    if(!note.hidden)inspect();
  });
  inspect();
}
async function saveExperimental(form,model,registered,lc) {
  const payload=experimentalBody(form,model,true);
  const edit=registrationEdit(form,registered);
  if(edit)payload.registration_edit=edit;
  const button=form.querySelector('[type="submit"]'),note=form.querySelector('#r4b-save-note');
  if(button.disabled)return;
  const verifying=!lc.verified||!!edit||(lc.native_gguf&&!lc.enabled), idleLabel=button.innerHTML;
  button.disabled=true;
  button.textContent=verifying?'Verifying model files…':'Saving…';
  form.setAttribute('aria-busy','true');
  const locked=[...form.querySelectorAll('section :is(input,select,button,textarea):enabled')];
  locked.forEach(el=>{el.disabled=true;});
  note.textContent=verifying?(lc.native_gguf?'Checking the GGUF graph and file integrity. This can take a few minutes. No inference will run.':
    'Checking the model files. Large exports can take a few minutes. This does not load the model.'):'Saving model settings.';
  try{
    const result=await saveModelSettings(payload);
    if(form.isConnected)UI.close($('#model-editor'));
    await refresh(true);
    toast(result.settings_effects?.warning||(result.settings_effects?.manual_load?'Saved. Click Load when ready.':'Settings saved and applied.'));
  }catch(error){
    note.textContent=error.message;toast(error.message);
  }finally{
    button.disabled=false;button.innerHTML=idleLabel;form.removeAttribute('aria-busy');
    locked.forEach(el=>{el.disabled=false;});
  }
}

function editModel(id,initialTab='general',preview=null){
  const registered=state.models.find(model=>model.id===id);
  if(!registered)return;
  selectedModel=id;
  const draft=preview?.values;
  const on=preview?.on??registered.long_context?.enabled??false;
  const switchStock=!on&&registered.long_context?.enabled;
  const lc=registered.long_context?{...registered.long_context}:null;
  if(switchStock)lc.enabled=false;
  if(lc)lc.adaptive=preview?.automatic??lc.adaptive??true;
  if(on&&draft){
    lc.adaptive=draft.kv_adaptive??true;
    lc.device=draft.experimental_device;
    lc.expert_percent=draft.experimental_expert_percent??0;
    lc.expert_available=!!lc.targets?.find(t=>t.id===lc.device)?.expert;
  }
  const banks=draft?.kv_ram_offload_banks??preview?.banks??lc?.banks;
  const m={...registered,...(lc?{mtp:undefined,...(on?lc.experimental:lc.stock)}:{}),...draft,
    long_context:lc?{...lc,enabled:on}:null};
  if(on&&!lc.blocked){
    // The paired allocator requires a single sequence. The previous stock
    // value stays in its own draft and in the persisted stock settings.
    m.scheduler_config={...m.scheduler_config,max_num_seqs:1};
    m.device=lc.device;
    m.placement=ModelPresets.route(lc.device,lc.expert_percent);
  }
  if(m.lora&&draft?.lora_strength!=null)m.lora={...m.lora,strength:draft.lora_strength};
  const g=m.generation||{},isText=m.task==='text-generation',sizes=m.image_size_constraints,presets=sizes?.presets||[],qwenFamily=(m.is_qwen4||m.inspection?.is_qwen4)?'qwen4':(m.is_qwen38||/qwen3[._]8\b/i.test([m.id,m.name,m.path,m.inspection?.architecture].join(' ')))?'qwen3.8':'', qwenSampling=!!qwenFamily;
  const samplingPresets=(state.sampling_presets||[]).filter(p=>p.id.startsWith(qwenFamily+'-'));
  const field=(name,label,value,type='number')=>`<label>${label}<input name="${name}" type="${type}" value="${esc(value)}" ${type==='number'?'step="any"':''}></label>`;
  // A sampling notice can be inside the form when a context change rebuilds it.
  if($('#model-editor').contains($('#toast')))hideToast();
  $('#model-editor').innerHTML=`<form id="model-form" class="settings-form">
    <div class="panel-heading modal-heading"><span class="modal-symbol">${UI.icon('tune')}</span><div><h2 id="model-settings-title">Model settings</h2><p class="fine">${esc(m.name||m.id)}${m.name&&m.name!==m.id?`<span class="model-subtitle-id"> · ${esc(m.id)}</span>`:''}</p></div><div data-editor-state></div>${UI.button('x','Close model settings','id="close-editor"')}</div>
    <div class="settings-layout">${UI.tabNavigation()}<div class="settings-scroll">${UI.section('general')}${ModelPresets.menu()}${experimentalControls(lc,on,banks)}${!lc&&registered.kv_layout_hint?'<p class="fine">Detected '+esc(registered.kv_layout_hint.bank_total)+' '+esc(registered.kv_layout_hint.family)+' K/V banks. '+esc(registered.kv_layout_hint.note)+'</p>':''}
    <div class="model-availability"><label class="checkbox"><input type="checkbox" name="enabled" ${m.enabled!==false?'checked':''}> Expose this model through the API</label>${!isText?`<label class="checkbox"><input type="checkbox" name="default_image_tool" ${m.default_image_tool?'checked':''}> Use as default image tool</label>`:''}</div>
    <div class="grid three">${field('name','Display name',m.name,'text')}
      ${field('idle_timeout_seconds','Idle unload (seconds)',m.idle_timeout_seconds||0)}
      <label>Pipeline<select name="pipeline"><option value="llm" ${m.pipeline==='llm'?'selected':''}>LLM</option><option value="vlm" ${['vlm','vlm-text'].includes(m.pipeline)?'selected':''}>VLM · text + images</option><option value="image" ${m.pipeline==='image'?'selected':''}>${m.capabilities?.image_editing?'Image generation + editing':'Image generation'}</option></select></label>
      ${isText?field('context_limit','Context limit (tokens)',m.context_limit):field('max_width','Maximum width (px)',m.max_width||1024)}
    </div>
    ${m.lora?`<h3>LoRA preset</h3><p class="fine">Base model · ${esc(m.preset_base||m.inspection?.architecture)}</p>
      <label>Adapter file on the server<div class="input-action"><input id="edit-adapter" name="image_lora_path" value="${esc(m.lora.path)}" required><button type="button" data-browse="edit-adapter" data-file-kind="lora">Browse</button></div></label>
      <label>Adapter strength<input name="image_lora_strength" type="number" step="any" value="${esc(m.lora.strength)}" required></label>`
      :m.inspection?.architecture==='Flux2KleinPipeline'||m.image_editing?.kind==='flux2-klein'?'<div class="field-actions"><button type="button" class="secondary" id="create-lora-preset">Create LoRA preset</button></div>':''}
    ${m.image_editing?.kind==='flux2-klein'?`<label class="checkbox"><input type="checkbox" name="klein_multi_reference" ${m.klein_multi_reference?'checked':''}> Klein multi-reference (preview)</label><p class="fine">Up to four total inputs on compatible distilled Klein 4B and 9B exports. Attach the base image first. On a LoRA preset, set strength to 0 to turn the adapter off for multi-reference edits. Stock single-image edits are unchanged.</p>`:''}
    <label>Model folder or GGUF file<div class="input-action"><input name="path" id="edit-path" value="${esc(m.path)}"><button type="button" data-browse="edit-path">Browse</button></div></label>
    ${!isText?`<h2>Memory after image requests</h2><label>Image model retention<select name="keep_image_model_loaded"><option value="auto" ${(m.keep_image_model_loaded??'auto')==='auto'?'selected':''}>Automatic (default)</option><option value="false" ${m.keep_image_model_loaded===false?'selected':''}>Unload after each request</option><option value="true" ${m.keep_image_model_loaded===true?'selected':''}>Keep loaded between requests</option></select></label><label>Text model after images<select name="restore_text_after_image"><option value="false" ${!m.restore_text_after_image?'selected':''}>Load on next request (default)</option><option value="true" ${m.restore_text_after_image?'selected':''}>Restore previous text models</option></select></label>`:''}
    </section>${UI.section('devices')}<h3>Where your model runs</h3>${placementEditor(m)}${expertControls(lc,on)}
    <label>Memory reservation (GiB)<div class="input-action"><input name="memory_gib" type="number" min="0.1" max="9999" step="any" value="${esc(m.memory_gib)}"><button type="button" class="secondary" data-memory-default>Default</button></div></label>
    ${placementFacts()}</section>${UI.section('generation')}<h2>Default generation settings</h2>
    ${m.diffusion_scheduler_info?.klein_generation_defaults?'<button type="button" data-klein-defaults class="secondary">Use model defaults</button>':''}
    ${isText&&qwenSampling?`<label>${qwenFamily==='qwen4'?'Qwen4':'Qwen3.8'} sampling preset<select id="sampling-preset"><option value="">Custom / keep current settings</option>${samplingPresets.map(p=>`<option value="${esc(p.id)}">${esc(p.label)}</option>`).join('')}</select></label>`:''}
    ${isText&&qwenFamily==='qwen4'?'<div id="qwen4-greedy" hidden><p class="fine">Temperature 0 uses greedy decoding. Save after changing the sampling preset.</p><button type="button" class="secondary" id="reset-qwen4-thinking">Use Qwen4 Thinking</button></div>':''}
    <div class="grid three">${isText?field('gen_max_tokens','Output token budget',g.max_tokens??'')+field('gen_temperature','Temperature',g.temperature??'')+field('gen_top_p','Top P',g.top_p??'')+field('gen_top_k','Top K',g.top_k??'')+field('gen_min_p','Min P',g.min_p??'')+field('gen_presence_penalty','Presence penalty',g.presence_penalty??'')+field('gen_frequency_penalty','Frequency penalty',g.frequency_penalty??'')+field('gen_repetition_penalty','Repetition penalty',g.repetition_penalty??''):field('gen_width','Default width (px)',g.width??512)+field('gen_height','Default height (px)',g.height??512)+field('gen_steps','Inference steps',g.steps??20)+field('gen_guidance_scale','Guidance scale',g.guidance_scale??'')+field('gen_seed','Seed',g.seed??-1)+field('max_height','Maximum height (px)',m.max_height||1024)}</div>
    
    ${!isText?`
    ${presets.length?`<div class="grid two"><label>Qwen-Image-2.1 size preset<select id="image-size-preset"><option value="">Custom / keep current dimensions</option>${presets.map(p=>`<option value="${p.width}x${p.height}">${esc(p.aspect_ratio)} · ${p.width} × ${p.height}</option>`).join('')}</select></label><div class="field-actions"><button type="button" id="allow-image-presets" class="secondary">Allow all listed preset sizes</button></div></div>`:''}
    ${m.image_editing?.supports_negative_prompt!==false?`<label class="checkbox"><input type="checkbox" name="image_negative_prompt_enabled" ${Object.hasOwn(g,'negative_prompt')?'checked':''}> Enable default negative prompt</label>
    <label>Negative prompt<textarea name="gen_negative_prompt" rows="3" placeholder="Details to avoid">${esc(g.negative_prompt??'')}</textarea></label>`:''}
    
    ${presets.length?`<label>Text encoder token limit<input name="gen_max_sequence_length" type="number" min="1" max="1048576" step="1" value="${esc(g.max_sequence_length??'')}" placeholder="Automatic"></label>`:''}`:''}
    ${!isText&&m.image_editing?.supports_strength?`<h2>Image editing</h2>${field('gen_strength','Default edit strength',g.strength??.8)}`:''}
    ${isText?`<h2>Multi-token prediction (MTP)</h2>
      <div class="grid three"><label>MTP decoding<select name="mtp_enabled"><option value="false" ${!m.mtp?.enabled?'selected':''}>Disabled</option><option value="true" ${m.mtp?.enabled?'selected':''} ${!m.capabilities?.mtp_available&&!m.mtp?.enabled?'disabled':''}>Enabled · bundled MTP head</option></select></label>
      <label>MTP device<select name="mtp_device">${mtpDeviceOptions(m.mtp?.device)}</select></label>
      <label>Draft tokens per step<input name="mtp_num_assistant_tokens" type="number" min="1" max="64" step="1" value="${esc(m.mtp?.num_assistant_tokens??2)}"></label></div>
      `:''}
    </section>${UI.section('runtime')}${isText?`<h2>KV cache and context memory</h2>
      
      <div class="grid three">${runtimeSection('kv',m)}</div>
      <div class="field-actions qwen4-runtime-actions"><button type="button" class="secondary" data-qwen4-runtime-defaults hidden>Use Qwen4 runtime defaults</button></div>
      <div class="grid two" data-checkpoint-controls>${runtimeSection('checkpoints',m)}</div>
      <p class="fine" data-prefix-cache-status role="status" hidden></p>
      
      <details><summary>Advanced KV layout</summary><div class="grid three">${runtimeSection('kv_advanced',m)}</div></details>
      ${sparsePrefillSection()}`:''}
    ${!isText?imageSchedulerSection(m):''}
    <h2>OpenVINO runtime</h2><div class="grid three">${runtimeSection('runtime',m)}</div>
    <details class="cpu-runtime"><summary>CPU scheduling</summary><p class="fine">Applies when the main model uses CPU, including CPU offload. Blank values keep runtime defaults; device and OS support still applies.</p><div class="grid three">${runtimeSection('cpu_runtime',m)}</div></details>
    
    </section>${UI.section('advanced')}<details open><summary>Advanced properties and chat template · JSON</summary>
      
      <div class="grid two"><label>OpenVINO plugin properties · JSON<textarea class="json" name="plugin_config">${esc(JSON.stringify(m.plugin_config||{},null,2))}</textarea></label>
        ${isText?`<label>Scheduler / KV cache · JSON<textarea class="json" name="scheduler_config">${esc(JSON.stringify(m.scheduler_config||{},null,2))}</textarea></label>`:''}</div>
      ${isText?`<label>Chat template settings · JSON<textarea class="json" rows="3" name="template_context">${esc(JSON.stringify(m.template_context||{},null,2))}</textarea></label>`:''}
    </details>
    <button class="text-button danger" type="button" id="remove-model">Remove from registry</button></section></div></div>
    <div class="settings-footer"><button type="button" class="secondary" data-modal-close>Cancel</button><button class="primary" type="submit">${UI.icon('check')} Save model settings</button></div></form>`;
  syncModelEditorTriggers();
  $('#close-editor').onclick=()=>UI.close($('#model-editor'));
  UI.tabs($('#model-form'),initialTab);
  syncPlacementEffective();
  const createPreset=$('#create-lora-preset');
  if(createPreset)createPreset.onclick=()=>openLoraPreset(m);
  bindBrowse();bindMemoryDefault($('#model-form'));
  const readPlacement=bindPlacementEditor($('#model-form'),m);
  const editorForm=$('#model-form');
  if(on&&lc)editorForm.dataset.d10Runtime='true';
  if(preview?.pendingPath!=null)editorForm.elements.path.value=preview.pendingPath;
  bindRuntimeControls(editorForm);
  const presetResets=new Set(), runtimeResetButton=editorForm.querySelector('[data-qwen4-runtime-defaults]');
  const resettable=['plugin_config.KV_CACHE_PRECISION','scheduler_config.cache_size',
    'scheduler_config.enable_prefix_caching','scheduler_config.max_num_batched_tokens',
    'scheduler_config.max_num_seqs','scheduler_config.dynamic_split_fuse'];
  let modelDefaults={}, isQwen4=false, defaultEpoch=0;
  function updateOutputHint(){
    const fields=editorForm.elements;
    const context=fields.context_limit.valueAsNumber||modelDefaults.context_limit||m.context_limit;
    const limit=!on&&isQwen4&&Object.hasOwn(g,'max_tokens')?modelDefaults.generation?.max_tokens:m.default_output_limit;
    const tokens=Math.min(limit??m.default_output_tokens,Math.floor(context/2));
    fields.gen_max_tokens.placeholder=on?'Default · '+tokens:String(tokens);
  }
  function refreshQwenDefaults(){
    const epoch=++defaultEpoch;
    const path=editorForm.elements.path.value,device=editorForm.elements.device.value||m.device;
    return api('/api/models/inspect',{path,device}).then(r=>{
      if(!editorForm.isConnected||epoch!==defaultEpoch)return;
      modelDefaults=r.settings_defaults||{};isQwen4=r.is_qwen4===true;
      const expertInput=editorForm.querySelector('[data-expert-percent]');
      if(expertInput){
        const rate=modelDefaults.placement?.expert_offload_percent??70;
        expertInput.dataset.defaultPercent=String(rate);
        expertInput.placeholder=String(rate);
      }
      if(!isText)return;
      editorForm.elements.context_limit.placeholder=modelDefaults.context_limit==null?'':String(modelDefaults.context_limit);
      updateOutputHint();
      for(const field of resettable){
        const [scope,key]=field.split('.'), input=editorForm.elements['runtime_'+key];
        if(!input)continue;
        input.dataset.unpresetPlaceholder??=input.placeholder||'';
        input.dataset.unpresetDefaultLabel??=input.tagName==='SELECT'?input.options[0].text:'';
        const value=modelDefaults[scope]?.[key];
        const control=state.runtime_controls.find(c=>c.key===key);
        const label=control?.options?.find(([v])=>String(v)===String(value))?.[1]??(typeof value==='boolean'?(value?'Enabled':'Disabled'):value);
        const hint=key==='cache_size'&&value===0?(control?.default_label||'Dynamic (runtime default)')
          :value===undefined?'':('LazyRig default · '+label);
        if(input.tagName==='SELECT')input.options[0].text=hint||input.dataset.unpresetDefaultLabel;
        else {input.dataset.qwenDefault=hint;input.placeholder=hint||input.dataset.unpresetPlaceholder;}
      }
      runtimeResetButton.hidden=!Object.keys(modelDefaults.scheduler_config||{}).length;
    }).catch(()=>{});
  }
  let defaultsReady=on||lc?.enabled?Promise.resolve():refreshQwenDefaults();
  editorForm.elements.device.addEventListener('change',()=>{if(!on)defaultsReady=refreshQwenDefaults();});
  editorForm.elements.path.addEventListener('change',()=>{if(!on)defaultsReady=refreshQwenDefaults();});
  if(isText){
    for(const field of resettable){
      const input=editorForm.elements['runtime_'+field.split('.')[1]];
      const track=()=>{if(input.value==='')presetResets.add(field);else presetResets.delete(field);};
      input?.addEventListener('input',track);
      input?.addEventListener('change',track);
    }
    runtimeResetButton.onclick=()=>{
      try{
        for(const scope of ['plugin_config','scheduler_config']){
          const input=editorForm.elements[scope], values=UI.parseJSON(editorForm,scope);
          for(const field of resettable.filter(field=>field.startsWith(scope+'.'))){
            delete values[field.split('.')[1]];presetResets.add(field);
          }
          if(scope==='scheduler_config'){
            delete values.cache_interval_multiplier;delete values.checkpoint_spacing_tokens;
          }
          input.value=JSON.stringify(values,null,2);input.dispatchEvent(new Event('input',{bubbles:true}));
        }
        toast('Qwen4 runtime defaults selected. Save to apply.');
      }catch(error){toast(error.message);}
    };
  }
  const setControl=(input,value)=>{
    if(input.type==='checkbox')input.checked=Boolean(value);
    else input.value=value==null?'':String(value);
    input.dispatchEvent(new Event('input',{bubbles:true}));
    input.dispatchEvent(new Event('change',{bubbles:true}));
  };
  const addFieldReset=(input,label,name,apply)=>{
    const field=input?.closest('label');
    if(!field||input.type==='number')return;
    const group=document.createElement('div');
    group.className='model-field-with-reset';
    if(field.classList.contains('checkbox'))group.classList.add('model-checkbox-with-reset');
    field.before(group);
    group.append(field);
    const reset=document.createElement('button');
    reset.className='model-field-reset';
    reset.type='button';
    reset.dataset.resetField=name;
    reset.setAttribute('aria-label','Reset '+label+' to default');
    reset.title='Reset '+label+' to default';
    reset.innerHTML='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 11a9 9 0 1 1 2.4 6.1M3 5v6h6"/></svg>';
    reset.onclick=async()=>{
      try{await defaultsReady;apply();toast('Default staged. Save model settings to apply.');}
      catch(error){toast(error.message);}
    };
    group.append(reset);
  };
  function offerField(name,label,value){
    const input=editorForm.elements.namedItem(name);
    addFieldReset(input,label,name,()=>setControl(input,value()));
  }
  offerField('name','Display name',()=>id);
  offerField('enabled','API availability',()=>true);
  offerField('idle_timeout_seconds','Idle unload',()=>0);
  offerField('pipeline','Pipeline',()=>modelDefaults.pipeline||m.inspection?.pipeline||m.pipeline);
  offerField('context_limit','Context limit',()=> '');
  for(const axis of ['width','height'])offerField('max_'+axis,'Maximum '+axis,()=>modelDefaults['max_'+axis]??1024);
  offerField('klein_multi_reference','Klein multi-reference',()=>false);
  offerField('default_image_tool','Default image tool',()=>false);
  offerField('keep_image_model_loaded','Image model retention',()=> 'auto');
  offerField('restore_text_after_image','Text model after images',()=> 'false');
  if(!on&&!m.placement_info?.custom_properties)
    addFieldReset(editorForm.querySelector('[data-placement-mode], [data-placement-primary]'),'execution mode and device selection','placement',()=>readPlacement.reset(
      modelDefaults.placement||{mode:'auto',devices:[editorForm.elements.device.value||m.device]}));
  const genLabels={max_tokens:'Output token budget',temperature:'Temperature',top_p:'Top P',top_k:'Top K',
    min_p:'Min P',presence_penalty:'Presence penalty',frequency_penalty:'Frequency penalty',
    repetition_penalty:'Repetition penalty',width:'Default width',height:'Default height',
    steps:'Inference steps',guidance_scale:'Guidance scale',seed:'Seed',max_sequence_length:'Text encoder token limit',
    strength:'Default edit strength'};
  for(const [key,label] of Object.entries(genLabels))
    offerField('gen_'+key,label,()=>key==='max_tokens'?'':(modelDefaults.generation?.[key]??''));
  offerField('image_negative_prompt_enabled','Negative prompt',()=>false);
  offerField('mtp_enabled','MTP decoding',()=> 'false');
  offerField('mtp_device','MTP device',()=> '');
  offerField('mtp_num_assistant_tokens','Draft tokens per step',()=> '');
  for(const c of state.runtime_controls||[])offerField('runtime_'+c.key,c.label,()=> '');
  const sparseMode=editorForm.querySelector('#sparse-prefill-mode');
  if(sparseMode)addFieldReset(sparseMode,'sparse prefill','sparse-prefill',()=>setControl(sparseMode,''));
  offerField('template_context','Chat template overrides',()=> '{}');
  for(const [scope,label] of [['plugin_config','Plugin overrides'],['scheduler_config','Scheduler overrides']]){
    const input=editorForm.elements[scope];
    if(input)addFieldReset(input,label,scope,()=>{
      setControl(input,'{}');
      for(const field of resettable.filter(field=>field.startsWith(scope+'.')))presetResets.add(field);
    });
  }
  if(isText){
    const f=$('#model-form');
    f.elements.context_limit.addEventListener('input',updateOutputHint);
    updateOutputHint();
    const samplingSelect=f.querySelector('#sampling-preset');
    const greedy=f.querySelector('#qwen4-greedy');
    const syncSampling=()=>{
      const fields=f.elements,mtp=fields.mtp_enabled.value==='true';
      if(greedy)greedy.hidden=fields.gen_temperature.valueAsNumber!==0;
      if(samplingSelect)samplingSelect.value='';
      let context;
      try{context=JSON.parse(fields.template_context.value);}catch{} // Incomplete template edit.
      const valid=context&&typeof context==='object'&&!Array.isArray(context);
      const thinking=valid&&context.enable_thinking!==false&&!['none','off'].includes(context.reasoning_effort);
      const recipe=valid&&samplingPresets.find(p=>p.template_context.enable_thinking===thinking);
      const automatic=!mtp&&qwenFamily==='qwen4'&&recipe?.generation;
      for(const key of ['temperature','top_p','top_k','min_p','presence_penalty','frequency_penalty','repetition_penalty']){
        fields['gen_'+key].placeholder=automatic&&key in automatic?'Qwen4 default · '+automatic[key]:
          key==='temperature'?(mtp?'Default · 0 (MTP)':'Default · 0.7'):'Model / runtime default';
      }
      if(!samplingSelect||!recipe)return;
      const matches=Object.entries({...recipe.generation,frequency_penalty:0}).every(([key,want])=>{
        const input=fields['gen_'+key];
        if(input.validity.badInput)return false;
        if(input.value!=='')return input.valueAsNumber===want;
        // Only Qwen4 inherits the model-card recipe when fields are blank.
        return key==='frequency_penalty'||automatic?.[key]===want;
      });
      if(matches)samplingSelect.value=recipe.id;
    };
    syncSampling();
    for(const event of ['input','change'])f.addEventListener(event,e=>{
      if(e.target.name?.startsWith('gen_')||['template_context','mtp_enabled'].includes(e.target.name))syncSampling();
    });
    const applySampling=id=>{
      const preset=samplingPresets.find(p=>p.id===id);if(!preset)return syncSampling();
      try{
        const context=JSON.parse(f.elements.template_context.value);
        if(!context||typeof context!=='object'||Array.isArray(context))throw new Error('Chat template settings must be a JSON object');
        const merged={...context,...preset.template_context};
        if(['none','off'].includes(merged.reasoning_effort))delete merged.reasoning_effort;
        f.elements.template_context.value=JSON.stringify(merged,null,2);
        for(const [key,value] of Object.entries(preset.generation))f.elements['gen_'+key].value=String(value);
        f.elements.gen_frequency_penalty.value='0';
        f.dispatchEvent(new Event('recipe-applied'));
        syncSampling();
        toast('Preset filled. Save model settings to apply.');
      }catch(error){syncSampling();toast(error.message);}
    };
    if(samplingSelect)samplingSelect.onchange=e=>applySampling(e.target.value);
    if(greedy)greedy.querySelector('button').onclick=()=>applySampling('qwen4-thinking');
  }
  if(!isText){
    const f=$('#model-form');
    bindImageScheduler(f,m);
    for(const axis of ['width','height']){
      f.elements['gen_'+axis].min=String(sizes?.minimum||256);
      f.elements['gen_'+axis].step=String(sizes?.multiple_of||64);
      f.elements['max_'+axis].min=String(sizes?.minimum||256);
      f.elements['max_'+axis].step='1';
    }
    const negative=f.elements.image_negative_prompt_enabled;
    if(negative){
      negative.onchange=()=>{f.elements.gen_negative_prompt.disabled=!negative.checked;};
      negative.onchange();
    }
    if(presets.length){
      const size=f.querySelector('#image-size-preset');
      const syncSize=()=>{
        const choice=presets.find(p=>p.width===f.elements.gen_width.valueAsNumber&&p.height===f.elements.gen_height.valueAsNumber);
        size.value=choice?choice.width+'x'+choice.height:'';
      };
      syncSize();
      for(const axis of ['width','height'])for(const type of ['input','change'])
        f.elements['gen_'+axis].addEventListener(type,syncSize);
      size.onchange=e=>{
        const preset=presets.find(p=>`${p.width}x${p.height}`===e.target.value);if(!preset)return syncSize();
        for(const axis of ['width','height']){
          f.elements['gen_'+axis].value=String(preset[axis]);
          f.elements['max_'+axis].value=String(Math.max(Number(f.elements['max_'+axis].value),preset[axis]));
        }
      };
      $('#allow-image-presets').onclick=()=>{
        for(const axis of ['width','height'])f.elements['max_'+axis].value=String(Math.max(Number(f.elements['max_'+axis].value),...presets.map(p=>p[axis])));
      };
    }
  }
  // The preset editor and ordinary Save project the same controls. Building
  // a snapshot never calls the settings endpoint or changes active workers.
  function readForm(parse=UI.parseJSON){
      if(on)return experimentalBody(editorForm,m,true,parse);
      const raw=formObject(editorForm),body={model:id,generation:{...g},enabled:editorForm.elements.enabled.checked};
      if(switchStock)Object.assign(body,{experimental_long_context:false,restore_stock_settings:true});
      for(const[k,v]of Object.entries(raw)){
        if(k.startsWith('runtime_')||k.startsWith('mtp_')||k.startsWith('image_')||k.startsWith('placement_'))continue;
        if(k==='gen_negative_prompt')body.generation.negative_prompt=v;
        else if(k==='gen_max_sequence_length'&&v.trim()==='')delete body.generation.max_sequence_length;
        else if(k.startsWith('gen_')){if(v.trim()==='')delete body.generation[k.slice(4)];else body.generation[k.slice(4)]=Number(v);}
        else if(['plugin_config','scheduler_config','template_context'].includes(k))body[k]=parse(editorForm,k);
        else if(k!=='enabled'&&k!=='default_image_tool'&&k!=='klein_multi_reference')body[k]=v;
      }
      const placement=readPlacement();if(placement){body.placement=placement;body.device=placement.devices[0];}
      if(!isText)body.default_image_tool=editorForm.elements.default_image_tool.checked;
      if(editorForm.elements.klein_multi_reference)body.klein_multi_reference=editorForm.elements.klein_multi_reference.checked;
      if(isText){
        const fields=editorForm.elements;
        body.mtp={enabled:fields.mtp_enabled.value==='true',num_assistant_tokens:fields.mtp_num_assistant_tokens.value===''?2:Number(fields.mtp_num_assistant_tokens.value)};
        if(fields.mtp_device.value)body.mtp.device=fields.mtp_device.value;
      }
      else {body.diffusion_scheduler={type:raw.image_scheduler_type,config:parse(editorForm,'image_scheduler_json')};body.keep_image_model_loaded=raw.keep_image_model_loaded==='auto'?'auto':raw.keep_image_model_loaded==='true';body.restore_text_after_image=raw.restore_text_after_image==='true';if(!editorForm.elements.image_negative_prompt_enabled?.checked)delete body.generation.negative_prompt;}
      if(isQwen4&&modelDefaults.context_limit!==undefined){
        const resets=new Set();
        if(raw.context_limit.trim()===''){delete body.context_limit;resets.add('context_limit');}
        if(raw.gen_max_tokens.trim()===''&&Object.hasOwn(g,'max_tokens'))resets.add('generation.max_tokens');
        for(const field of resettable){
          const [scope,key]=field.split('.');
          if(!Object.hasOwn(body[scope]||{},key)&&(presetResets.has(field)||Object.hasOwn(m[scope]||{},key)))resets.add(field);
        }
        if(resets.size)body.reset_qwen4_defaults=[...resets];
      }else if(isText&&raw.context_limit.trim()===''){
        body.context_limit=modelDefaults.context_limit??m.context_limit;
      }
      if(raw.memory_gib.trim()==='')body.memory_gib=modelDefaults.memory_gib??m.memory_gib;
      if(!isText)for(const [key,value] of Object.entries(modelDefaults.generation||{})){
        if(raw['gen_'+key]?.trim()==='')body.generation[key]=value;
      }
      for(const axis of ['width','height']){
        if(raw['max_'+axis]?.trim()==='')body['max_'+axis]=modelDefaults['max_'+axis]??1024;
      }
      if(raw.idle_timeout_seconds.trim()==='')body.idle_timeout_seconds=0;
      numbers(body,['memory_gib','idle_timeout_seconds','context_limit','max_width','max_height']);
      if(m.lora&&(raw.image_lora_path.trim()!==m.lora.path||Number(raw.image_lora_strength)!==m.lora.strength))
        body.lora={path:raw.image_lora_path.trim(),strength:Number(raw.image_lora_strength)};
      if(body.path===m.path)delete body.path;
      return body;

  }
  function snapshot(switching=false){
    const body=readForm((form,key)=>JSON.parse(form.elements[key].value));
    if(on)body.pipeline=editorForm.elements.pipeline.value;
    if(!switching&&(editorForm.elements.path.value.trim()!==registered.path||body.lora&&body.lora.path!==m.lora.path))
      throw new Error('Save the new model or adapter location before using presets.');
    if(m.lora)body.lora_strength=editorForm.elements.image_lora_strength.valueAsNumber;
    for(const key of ['model','path','lora','restore_stock_settings'])delete body[key];
    if(!on)delete body.experimental_long_context;
    for(const field of body.reset_qwen4_defaults||[]){
      const [scope,key]=field.split('.');
      if(key&&modelDefaults[scope]?.[key]!==undefined)body[scope][key]=modelDefaults[scope][key];
      else if(!key)body[scope]=modelDefaults[scope];
    }
    delete body.reset_qwen4_defaults;
    return body;
  }
  editorForm.onsubmit=async e=>{
    e.preventDefault();
    try{
      if(on)return await saveExperimental(editorForm,m,registered,lc);
      if(isText&&(editorForm.elements.device.value!==m.device||editorForm.elements.path.value!==m.path))defaultsReady=refreshQwenDefaults();
      await defaultsReady;
      if(!editorForm.isConnected)return;
      const body=readForm();
      if(switchStock){
        const edit=registrationEdit(editorForm,registered);
        if(edit)body.registration_edit=edit;
        delete body.path;
      }
      const result=await saveModelSettings(body);UI.close($('#model-editor'));
      await refresh(true);toast(settingsNotice(result));
      $$('[data-edit]').find(button=>button.dataset.edit===id)?.focus({preventScroll:true});
    }catch(e){toast(e.message);}
  };
  $('#remove-model').onclick=async()=>{
    const unload=modelState(id)==='loaded'?' The loaded model will be unloaded.':'';
    const message=`Remove ${id} and its saved presets from the registry?${unload} Model files and chat history will stay intact.`;
    if(!await ModelPresets.confirm('Remove model?',message,'Remove'))return;
    try{const result=await api(`/api/models/${id}/remove`,{});selectedModel=null;UI.close($('#model-editor'));await refresh(true);if(result.warning)toast(result.warning);}catch(e){toast(e.message);}
  };
  bindExperimental(editorForm,id,lc,on);
  if(on&&!lc.blocked)bindExportInspection(editorForm,registered,lc);
  ModelPresets.bind(editorForm,registered,on,snapshot,()=>defaultsReady,preview);
  window.Help.install();UI.open($('#model-editor'));syncModelEditorTriggers();
}
function workerBytes(bytes) {
  if (bytes >= 1024 ** 3) return fmtMemory(bytes / 1024 ** 3) + ' GiB';
  if (bytes >= 1024 ** 2) return fmtMemory(bytes / 1024 ** 2) + ' MiB';
  if (bytes >= 1024) return fmtMemory(bytes / 1024) + ' KiB';
  return fmt(bytes) + ' B';
}

function memoryGauge(device, reading) {
  const source = {openvino_gpu:'OpenVINO GPU buffers', worker_uss:'Private worker RAM (USS)'};
  const measured = reading?.status === 'measured';
  const idle = reading?.status === 'idle';
  const label = measured ? workerBytes(reading.bytes) : idle ? 'Idle' : 'Unavailable';
  const capacity = device.total_memory_gib * 1024 ** 3;
  const arcs = [], legend = [];
  let position = 0;
  for (const part of reading?.models || []) {
    const model = state.models.find(m => m.id === part.id);
    const image = model?.task === 'text-to-image';
    if (capacity > 0) {
      const end = Math.min(100, position + 100 * part.bytes / Math.max(capacity, reading.bytes));
      arcs.push(`${image ? 'var(--image-memory)' : 'var(--amber)'} ${position}% ${end}%`);
      position = end;
    }
    legend.push(`<li class="${image ? 'image-memory' : 'text-memory'}"><span>${esc(model?.name || part.id)}</span> <strong>${esc(workerBytes(part.bytes))}</strong></li>`);
  }
  arcs.push(`var(--quiet-line) ${position}% 100%`);
  const caption = measured ? source[reading.source] : idle ? 'No loaded model' : reading?.reason || 'Waiting for device measurements.';
  const segments = reading?.source === 'openvino_gpu' ?
    `<small class="memory-segments">Host ${esc(workerBytes(reading.host_bytes))} · Shared ${esc(workerBytes(reading.shared_bytes))}</small>` : '';
  return `<figure class="device-memory">
    <div class="device-memory-ring" data-memory-state="${measured ? 'measured' : idle ? 'idle' : 'unavailable'}" data-memory-arcs="${esc(arcs.join(', '))}" role="img" aria-label="${esc(label + '. ' + caption)}">
      <strong>${measured?esc(label).replace(/ (\S+)$/, ' <small>$1</small>'):esc(label)}</strong>
    </div>
    <figcaption title="${reading?.source === 'openvino_gpu' ? 'Last sample after model load or inference. Runtime-tracked buffers, not total physical VRAM usage.' : ''}"><b>${esc(caption)}</b>
      ${idle?'<small>Load a model to see worker memory.</small>':''}
      ${measured&&capacity>0?'<small>'+Math.round(reading.bytes*100/capacity)+'% of '+(device.device_type==='discrete'?'dedicated VRAM':'reported capacity')+'</small>':''}
      ${segments}${measured && capacity > 0 && reading.bytes > capacity ? '<small>Above reported capacity</small>' : ''}</figcaption>
    ${legend.length ? `<ul class="memory-models" aria-label="Measured model workers">${legend.join('')}</ul>` : ''}
  </figure>`;
}

function renderDevices() {
  if (!state) return;
  const grid = $('#devices-grid');
  const valid = deviceMemoryExpires > performance.now();
  const markup = state.scheduler.devices.map(d => {
    let reading = state.device_memory?.devices[d.id];
    if (!valid) reading = {reason:'Waiting for a fresh worker reading.'};
    if (d.detected === false) reading = {reason:'Device is not currently detected.'};
    const cpu = d.device_type === 'cpu' || d.id === 'CPU';
    const kind = cpu ? (d.detected === false ? 'CPU · Not detected' : 'CPU · Runtime available') :
      d.support_level === 'experimental' ? 'Experimental' : d.device_type === 'discrete' ? 'Dedicated graphics' :
      d.device_type === 'integrated' ? 'Integrated / shared graphics' : 'Runtime device';
    const capacity = d.device_type === 'discrete' ? 'Dedicated VRAM' : cpu ? 'System RAM' :
      d.device_type === 'integrated' ? 'Reported shared capacity' : 'Reported capacity';
    return `<article class="panel device-overview" data-device-card="${esc(d.id)}">
      <div class="device-title"><span class="model-avatar">${UI.icon(cpu ? 'chip' : 'gpu')}</span><div><span class="device-id">${esc(d.id)}</span><h2>${esc(d.name)}</h2></div>${UI.button('gear','Settings for '+d.id,`data-edit-device="${esc(d.id)}"`)}</div>
      <p class="fine">${esc(kind)}</p>
      ${memoryGauge(d, reading)}
      <div class="device-numbers"><span>${capacity}</span><strong>${d.total_memory_gib != null ? fmtMemory(d.total_memory_gib)+' GiB' : 'Not reported'}</strong></div>
      <div class="device-numbers"><span title="Configured scheduler limit, not measured memory">Planning budget</span><strong>${fmtMemory(d.budget_gib)} GiB</strong></div>
      <div class="device-numbers"><span title="Capacity claimed by loaded workers against the planning budget, not measured memory">Scheduling reservation</span><strong>${fmtMemory(d.reserved_gib)} GiB</strong></div>
      <div class="device-overview-footer"><span class="fine">Scheduler</span>${status(state.scheduler.busy.includes(d.id) ? 'busy' : 'idle')}</div></article>`;
  }).join('') || '<div class="panel">No devices detected. Install OpenVINO and restart the server.</div>';
  if (markup === deviceCardsMarkup) return;
  const focused = document.activeElement?.dataset.editDevice;
  deviceCardsMarkup = markup;
  grid.innerHTML = markup;
  grid.querySelectorAll('[data-memory-arcs]').forEach(el => el.style.setProperty('--memory-arcs', el.dataset.memoryArcs));
  grid.querySelectorAll('[data-edit-device]').forEach(button => {
    button.onclick = () => editDevice(button.dataset.editDevice);
    if (button.dataset.editDevice === focused) button.focus({preventScroll:true});
  });
}
function editDevice(id){
  const d=state.scheduler.devices.find(device=>device.id===id);if(!d)return;
  $('#device-settings-dialog').innerHTML=`<form class="settings-form device-form" data-device="${esc(d.id)}">
    <div class="modal-heading"><div><h2 id="device-settings-title">Device settings</h2><p class="fine">${esc(d.id)} · ${esc(d.name)}</p></div>${UI.button('x','Close device settings','data-modal-close')}</div><div class="settings-scroll"><div class="device-title"><div><div class="eyebrow">${esc(d.id)}</div><h2>${esc(d.name)}</h2></div>${status(state.scheduler.busy.includes(d.id)?'busy':'idle')}</div>
    ${d.support_level?`<p class="fine device-support"><strong>${d.support_level==='supported'?(d.id.split('.')[0]==='CPU'?'CPU · Runtime available':'Supported target · Intel'):'Experimental'}</strong> · ${esc(d.support_note)}</p>`:''}
    <div class="device-numbers"><span title="Capacity claimed by loaded workers against the planning budget, not measured memory">Scheduling reservation</span><span>${fmtMemory(d.reserved_gib)} / ${fmtMemory(d.budget_gib)} GiB</span></div>
    <div class="memory-track"><div data-width="${Math.min(100,100*d.reserved_gib/d.budget_gib)}"></div></div>
    <div class="grid two"><label>Planning budget (GiB)<input name="budget_gib" type="number" min="0.1" step="0.1" value="${d.budget_gib}"></label>
      <label>Model residency<select name="policy"><option value="exclusive" ${d.policy==='exclusive'?'selected':''}>Unload on switch</option><option value="budget" ${d.policy==='budget'?'selected':''}>Keep within memory budget (default)</option></select></label>
      ${d.device_type==='cpu'||d.id.split('.')[0]==='CPU'?`<div class="device-threads"><label>CPU inference threads<div class="input-action"><input name="inference_threads" type="number" min="1" max="2147483647" step="1" value="${esc(d.inference_threads??'')}" placeholder="Auto" aria-describedby="cpu-threads-note-${esc(d.id)}"><button type="button" class="secondary" data-cpu-threads-auto aria-label="Use automatic CPU thread count">Auto</button></div></label><p class="fine" id="cpu-threads-note-${esc(d.id)}">Auto lets the runtime choose. Applies to CPU inference and CPU offload unless a model overrides it.</p></div>`:''}</div>
    ${d.detected&&Number.isFinite(d.default_budget_gib)?`<button type="button" class="secondary" data-budget-default>Use device default (${d.default_budget_gib} GiB)</button><p class="fine">Save device settings to apply this value.</p>`:''}
    <p class="fine">This budget plans model residency and screens full-GPU loads. It is not a hard memory limit and is not passed to the splitter as a partition size. A budget above dedicated VRAM permits a native shared-memory attempt when the driver supports it.</p><p class="fine">Scheduling reservation is the estimate used for model admission. The Devices gauge shows measured worker memory when available.</p>
    </div><div class="settings-footer"><button type="button" class="secondary" data-modal-close>Cancel</button><button class="primary">${UI.icon('check')} Save device settings</button></div></form>`;
  $$('[data-width]').forEach(el=>el.style.width=el.dataset.width+'%');
  $$('.device-form').forEach(f=>{
    const reset=f.querySelector('[data-budget-default]');
    if(reset)reset.onclick=()=>{f.elements.budget_gib.value=String(d.default_budget_gib);f.elements.budget_gib.focus();};
    const threads=f.elements.inference_threads;
    if(threads)f.querySelector('[data-cpu-threads-auto]').onclick=()=>{threads.value='';threads.focus();};
    f.onsubmit=async e=>{
      e.preventDefault();
      try{
        const body={device:f.dataset.device,...numbers(formObject(f),['budget_gib'])};
        if(threads)body.inference_threads=threads.value.trim()===''?null:Number(threads.value);
        const result=await api('/api/settings',body);UI.close($('#device-settings-dialog'));await refresh(true);
        $('#model-form')?.dispatchEvent(new Event('device-budgets-changed'));
        toast(settingsNotice(result));
      }catch(e){toast(e.message);}
    };
  });
  window.Help.install();UI.open($('#device-settings-dialog'));
}
function renderServer(){window.MCP?.refreshSummary();
  $('#api-origin').textContent=location.origin;
  const endpoints=[['GET','/v1/models'],['POST','/v1/chat/completions'],['POST','/v1/images/generations'],['POST','/v1/images/edits'],['GET','/api/artifacts'],['GET','/api/image/jobs'],['POST','/api/context']];$('#endpoints').innerHTML=endpoints.map(([method,path])=>`<div class="endpoint"><strong class="api-kind ${method}">${method}</strong><code>${esc(path)}</code>${UI.button('copy','Copy URL',`data-copy="${path}"`)}</div>`).join('');$$('[data-copy]').forEach(b=>b.onclick=()=>copy(location.origin+b.dataset.copy));const f=$('#server-form'),s=state.server;for(const k of ['host','port','models_dir','load_timeout_seconds','request_timeout_seconds','download_max_gib','tls_cert','tls_key'])f.elements[k].value=s[k]??({host:'127.0.0.1',port:8765,load_timeout_seconds:900,request_timeout_seconds:3600,download_max_gib:100}[k]||'');f.elements.browser_access.value=s.browser_access||'origins';f.elements.allowed_origins.value=(s.allowed_origins||[]).join('\n');f.elements.terminal_metrics.checked=s.terminal_metrics!==false;
  for (const [name, defaultValue] of Object.entries(InferenceClient.toolLimitDefaults)) {
    const field = f.elements[name];
    field.max = Number.MAX_SAFE_INTEGER;
    field.value = s.chat_tool_limits?.[name] ?? defaultValue;
    field.defaultValue = field.value;
  }
  const c=s.context_compaction||{};f.elements.compaction_enabled.checked=c.enabled!==false;for(const [k,d] of Object.entries({threshold:.75,target_ratio:.2,protect_first_n:3,protect_last_n:20,summary_max_tokens:2048,timeout_seconds:1800}))f.elements['compaction_'+k].value=(c[k]??d)*(['threshold','target_ratio'].includes(k)?100:1);renderConnections();$('#api-key-state').textContent=s.api_key_set?'· configured':'· not configured';$('#restart-note').textContent=s.restart_required?'Restart required for address, port or HTTPS changes':'';exampleModels();bindBrowse();}
function exampleModels(){
  const selector=$('#api-model'),previous=selector.value;
  const task=$('#example-type').value==='chat'?'text-generation':'text-to-image';
  const options=modelOptions(task);
  if(selector.dataset.options!==options){
    selector.dataset.options=options;
    selector.innerHTML=options||'<option value="">No compatible models registered</option>';
    if(Array.from(selector.options).some(option=>option.value===previous))selector.value=previous;
    selector.disabled=!options;
  }
  renderExample();
}
function renderExample(){
  const output=$('#api-example'), model=$('#api-model').value;
  const auth=state.server.api_key_set?'Authorization: Bearer YOUR_API_KEY\n':'';
  if(!model){
    output.textContent=(`GET ${location.origin}/v1/models\n`+auth).trimEnd();
    return;
  }
  const editing=$('#example-type').value==='edit', image=editing||$('#example-type').value==='image';
  const path=editing?'/v1/images/edits':image?'/v1/images/generations':'/v1/chat/completions';
  const body=image?{model,prompt:editing?'Add a red scarf and preserve the subject.':'A calm futuristic workspace',
    size:'auto',response_format:'b64_json',...(editing?{image:'data:image/png;base64,BASE64_ENCODED_PNG'}:{})}:
    {model,messages:[{role:'user',content:'Hello'}],max_tokens:256,stream:false};
  output.textContent=`POST ${location.origin+path}\nContent-Type: application/json\n${auth}\n${JSON.stringify(body,null,2)}`;
}

async function copy(text){try{await navigator.clipboard.writeText(text);toast('Copied');return true;}catch{toast('Clipboard unavailable. Select and copy the text.');return false;}}
function imageTimingsHTML(t,id='',open=false){
  if(!t)return '';
  const duration=ms=>Number.isFinite(ms)?(ms<1000?ms.toFixed(1)+' ms':(ms/1000).toFixed(2)+' s'):'—';
  const worker=t.worker_reused?'Reused':duration(t.worker_load_ms);
  const rows=[['Queue',duration(t.queue_ms)],['Worker load',worker],['Denoising',duration(t.denoising_ms)],['VAE decode',duration(t.vae_decode_ms)],['Total',duration(t.total_ms)]];
  return `<details class="image-timings" data-timing-id="${esc(id)}" ${open?'open':''}><summary>Image timings · ${duration(t.total_ms)}</summary>
    <dl>${rows.map(([label,value])=>`<div><dt>${label}</dt><dd>${value}</dd></div>`).join('')}</dl></details>`;
}
function loadSupportDetails(job){
  const select=(source,fields)=>Object.fromEntries(fields.filter(k=>source?.[k]!==undefined).map(k=>[k,source[k]]));
  const plan=select(job.placement_plan,['mode','preferred_reused','unavailable_devices','plan_id']);
  const attempts=(job.placement_attempts||[]).map(a=>
    select(a,['attempt','target','label','status','reason_code','reason','stage']));
  const cache=select(job.cache_settings,['context_limit','kv_ram_offload_banks','recurrent_rows',
    'cache_size','num_linear_attention_blocks','max_num_seqs','enable_prefix_caching']);
  return {model:job.model,plan,attempts,error_code:job.error_code||null,error:job.error,cache_settings:cache};
}
function renderActivity(){const timingOpen=new Set($$('#activity-list [data-timing-id][open]').map(el=>el.dataset.timingId));const opened=new Set($$('[data-tool-log][open]').map(el=>el.dataset.toolLog)),loads=new Set($$('[data-load-log][open]').map(el=>el.dataset.loadLog));$('#activity-list').innerHTML=state.jobs.slice(0,10).map(j=>`<div class="activity-row"><time>${new Date(j.created*1000).toLocaleTimeString([],{hour12:false})}</time><div><strong>${esc(j.model)}</strong> · ${esc(j.phase||j.status)}${j.error_code?' · <code>'+esc(j.error_code)+'</code>':''}<p class="${j.error?'error':''}">${esc(j.error||j.prompt.slice(0,160))}</p>${j.context?`<p>Input ${fmt(j.context.input_tokens)} · output ${fmt(j.context.generated_tokens)} · context ${fmt(j.context.used_tokens)}/${fmt(j.context.context_limit)} · ${esc(j.context.accuracy)}</p>`:''}${imageTimingsHTML(j.artifacts?.[0]?.inference?.timings,j.id,timingOpen.has(j.id))}${loadAttemptsHTML(j,loads.has(j.id))}${j.tool_attempts?.length?`<details data-tool-log="${esc(j.id)}" ${opened.has(j.id)?'open':''}><summary>LLM image handoff · ${j.tool_attempts.length} attempt(s)</summary><pre>${esc(JSON.stringify(j.tool_attempts,null,2))}</pre></details>`:''}</div><div>${status(j.status)}${j.request?.max_tokens||j.request?.width?`<button class="text-button" data-view-job="${esc(j.id)}">${done(j.status)?'View result':'View progress'}</button>`:''}${!done(j.status)?`<button class="text-button" data-cancel-job="${j.id}">Cancel</button>`:''}</div></div>`).join('')||'';$$('[data-copy-load]').forEach(b=>b.onclick=async()=>{try{const job=await api('/api/jobs/'+b.dataset.copyLoad);await copy(JSON.stringify(loadSupportDetails(job),null,2));}catch(error){toast(error.message);}});$$('[data-view-job]').forEach(b=>b.onclick=()=>{show('chat');window.Chat.recover(b.dataset.viewJob);});$$('[data-cancel-job]').forEach(b=>b.onclick=async()=>{try{await api('/api/jobs/'+b.dataset.cancelJob+'/cancel',{});await refresh();}catch(e){toast(e.message);}});}
function loadAttemptsHTML(job,open){
  if(!job.placement_plan)return '';
  const names={not_attempted:'Not attempted',skipped:'Skipped before loading',loading:'Loading',failed:'Failed',succeeded:'Loaded',cancelled:'Cancelled'},plan=job.placement_plan;
  const reasons={attention_cache_budget_exceeded:'Insufficient memory for the configured cache',weight_budget:'Stored weights exceed planning budget',reservation_budget:'Reservation exceeds planning budget',gpu_kernel_build_failed:'GPU compilation failure',gpu_sparse_layout_unavailable:'GPU PagedAttention layout unavailable',split_inference_failed:'Inference probe failure',host_memory_pressure:'System RAM guard',cleanup_failed:'Worker cleanup failure',native_load_rejected:'Native load failure',load_timeout:'Load deadline exceeded'};
  return `<details class="load-attempts" data-load-log="${esc(job.id)}" ${open?'open':''}><summary>Load plan & attempts</summary><p>${esc({auto:'Automatic',single:'Single device',split:'Split across selected devices',manual:'Legacy manual split'}[plan.mode]||plan.mode)}${plan.preferred_reused?' · Reusing the last successful placement':''}</p><p>${esc(plan.split?.reason||'')}</p>${plan.unavailable_devices?.length?`<p>Not attempted · not detected: ${esc(plan.unavailable_devices.join(', '))}</p>`:''}<ol>${(job.placement_attempts||[]).map(a=>`<li><div><strong>${esc(a.target)}</strong><span>${esc(names[a.status]||a.status)}</span></div><p>${esc(a.label)}${a.sparse_kv_warning||a.worker_diagnostics?.sparse_kv_warning?' · '+esc(a.sparse_kv_warning||a.worker_diagnostics.sparse_kv_warning):''}${a.reason_code?' · '+esc(reasons[a.reason_code]||a.reason_code):''}</p>${a.reason&&a.reason!==job.error?`<pre>${esc(a.reason)}</pre>`:''}</li>`).join('')}</ol><button type="button" class="secondary load-copy" data-copy-load="${esc(job.id)}">${UI.icon('copy')} Copy load details</button></details>`;
}
function openRegister(path=''){$('#register-form').reset();regContextEdited=false;resetRegistrationSource();$('#register-options').open=false;$('#register-device').innerHTML=deviceOptions();bindMemoryDefault($('#register-form'),true);$('#register-path').value=path;$('#inspection-result').textContent='';if(path&&!/^https?:/.test(path)){const name=path.split(/[\\/]/).filter(Boolean).pop();$('#register-id').value=name.replace(/[^A-Za-z0-9_.-]/g,'-').slice(0,80);$('#register-name').value=name;}$('#register-dialog').showModal();if(path)inspectRegistration().catch(e=>toast(e.message));}
let folderRequest = 0;
function bindBrowse(){
  $$('[data-browse]').forEach(button => button.onclick = () => {
    folderTarget = button.dataset.browse;
    folderState = null;
    const fileMode = button.dataset.fileKind === 'lora';
    $('#folder-select').hidden = fileMode;
    const titles = {'register-path':'Choose a model folder or GGUF file','edit-path':'Choose a model folder or GGUF file','download-url':'Choose a source folder or GGUF file','download-destination':'Choose an output folder','models-dir':'Choose the default models folder'};
    $('#folder-title').textContent = fileMode ? 'Choose a LoRA adapter' : titles[folderTarget] || 'Choose a folder';
    const current = $('#'+folderTarget).value.trim().replace(/^"(.*)"$/, '$1');
    const start = /^https?:\/\//i.test(current) ? '' : current;
    listFolders(start || state.server.models_dir, button);
  });
}
async function listFolders(path, opener){
  const request = ++folderRequest;
  const dialog = $('#folder-dialog');
  const current = () => request === folderRequest && (opener ? opener.isConnected && opener.checkVisibility() : dialog.open);
  const query = new URLSearchParams();
  if (path) query.set('path', path);
  if ($('#folder-select').hidden) query.set('kind', 'lora');
  else if (['register-path','edit-path','download-url'].includes(folderTarget)) query.set('kind','model');
  const listing = () => api('/api/folders'+(query.size?'?'+query:''));
  $('#folder-select').disabled = true;
  try {
    let result;
    try {
      result = await listing();
    } catch (error) {
      // A saved path may have moved. Start the picker at the default location instead.
      if (!opener || !query.has('path') || !current()) throw error;
      query.delete('path');
      result = await listing();
    }
    if (!current()) return;
    folderState = result;
    $('#folder-path').value = result.path;
    const folders = result.folders.map(f=>`<button data-folder="${esc(f.path)}">▱ ${esc(f.name)}</button>`);
    const files = (result.files||[]).map(f=>`<button data-adapter-file="${esc(f.path)}">${esc(f.name)}</button>`);
    $('#folder-list').innerHTML = [...folders,...files].join('');
    $('#folder-roots').innerHTML = result.roots.map(p=>`<button class="secondary" data-folder="${esc(p)}">${esc(p)}</button>`).join('');
    if (opener) dialog.showModal();
  } catch (error) {
    if (current()) toast(error.message);
  } finally {
    if (request === folderRequest) $('#folder-select').disabled = !folderState;
  }
}
$('#folder-dialog').addEventListener('close', () => { if (!$('#folder-dialog').open) folderRequest++; });
$('#folder-dialog').addEventListener('click', event => {
  const button = event.target.closest('[data-folder],[data-adapter-file]');
  if (!button) return;
  if (button.hasAttribute('data-adapter-file')) {
    const field = $('#'+folderTarget);
    field.value = button.dataset.adapterFile;
    if (!$('#folder-select').hidden) {
      field.dispatchEvent(new Event('input',{bubbles:true}));
      field.dispatchEvent(new Event('change',{bubbles:true}));
    }
    $('#folder-dialog').close();
  } else listFolders(button.dataset.folder);
});
function renderConnections(){const errors=state.server.connection_errors||[];$('#connection-errors').textContent=errors.length?errors.slice(-5).reverse().map(e=>`${new Date(e.time*1000).toLocaleTimeString()} · ${e.origin} · ${e.path}\n${e.reason}`).join('\n\n'):'No rejected browser origins since startup.';}

$('.sidebar .brand').onclick=e=>{if(e.button!==0||e.ctrlKey||e.metaKey||e.shiftKey||e.altKey||!state)return;e.preventDefault();show('models');};
$$('[data-view]').forEach(b=>b.onclick=()=>show(b.dataset.view));$('#add-model').onclick=()=>openRegister();$('#open-download').onclick=()=>show('downloads');$$('.close-dialog').forEach(b=>b.onclick=()=>b.closest('dialog').close());$('#folder-go').onclick=()=>listFolders($('#folder-path').value);$('#folder-up').onclick=()=>listFolders(folderState.parent);
$('#folder-select').onclick=()=>{
  const field=$('#'+folderTarget);
  field.value=folderState.path;
  field.dispatchEvent(new Event('input',{bubbles:true}));
  field.dispatchEvent(new Event('change',{bubbles:true}));
  $('#folder-dialog').close();
};
$('#register-form').addEventListener('invalid',event=>{const section=event.target.closest('details');if(section)section.open=true;},true);
$('#empty-add-model').onclick=()=>openRegister();
$('#empty-import-model').onclick=()=>$('#open-download').click();
const regForm=$('#register-form'),regPath=$('#register-path'),regFields=$('#register-generic'),regNote=$('#inspection-result');
let regEpoch=0,regTimer,regKey='',regPromise=null,regContextEdited=false;
regForm.elements.context_limit.addEventListener('input',()=>{regContextEdited=true;});
regForm.elements.device.addEventListener('change',()=>inspectRegistration().catch(()=>{}));
function resetRegistrationSource(){
  regEpoch++;clearTimeout(regTimer);regKey='';regPromise=null;regNote.textContent='';
  regFields.hidden=regFields.disabled=false;regForm.querySelector('button[type=submit]').textContent='Register model';
}
function inspectRegistration(force=false){
  clearTimeout(regTimer);
  const path=regPath.value.trim();
  if(!path){resetRegistrationSource();return Promise.resolve(null);}
  const device=regForm.elements.device.value,key=JSON.stringify([path,device]);
  if(!force&&regKey===key&&regPromise)return regPromise;
  const epoch=++regEpoch;regKey=key;
  return regPromise=api('/api/models/inspect',{path,device,purpose:'register'}).then(r=>{
    if(epoch!==regEpoch||path!==regPath.value.trim())return null;
    const importing=r.action==='import';regFields.hidden=regFields.disabled=importing;
    regForm.querySelector('button[type=submit]').textContent=importing?'Continue in Imports':'Register model';
    regNote.textContent=importing?'Import this source to prepare a local export.':r.architecture+' · '+(r.format==='gguf'?'GGUF v'+r.gguf_version+' · '+r.gguf_parts+' file(s)':r.ir_components+' IR components')+' · '+fmtMemory(r.size_bytes/1024**3)+' GiB on disk. '+r.validation;
    if(!importing){
      regForm.elements.pipeline.value=r.pipeline;
      if(!regContextEdited)regForm.elements.context_limit.value=r.default_context_limit??Math.min(32768,r.declared_context_limit||32768);
      if(!regForm.elements.id.value)regForm.elements.id.value=r.path.split(/[\\/]/).pop().replace(/[^A-Za-z0-9_.-]/g,'-').slice(0,80);
    }
    return r;
  }).catch(e=>{if(epoch!==regEpoch)return null;regKey='';regPromise=null;regNote.textContent=e.message;throw e;});
}
regPath.oninput=()=>{resetRegistrationSource();if(regPath.value.trim())regTimer=setTimeout(()=>inspectRegistration().catch(()=>{}),350);};
regPath.onchange=()=>inspectRegistration().catch(()=>{});
$('#inspect-folder').onclick=()=>{if(!regPath.value.trim()){regPath.focus();toast('Choose a model folder, GGUF file or URL first.');return;}inspectRegistration(true).catch(e=>toast(e.message));};
regForm.onsubmit=async e=>{e.preventDefault();try{
  if(!regPath.reportValidity())return;
  const r=await inspectRegistration();if(!r)return;
  if(r.action==='import'){$('#register-dialog').close();show('downloads');$('#download-url').value=regPath.value;updateImportSource();return;}
  if(!regForm.reportValidity())return;
  const body=numbers(formObject(regForm),['memory_gib','context_limit']);if(!body.pipeline)delete body.pipeline;
  await api('/api/models',body);$('#register-dialog').close();show('models');await refresh(true);toast('Model registered. Use Load to validate it with OpenVINO.');
}catch(e){toast(e.message);}};
const importForm = $('#download-form');
const ggufList=$('#gguf-list'), ggufSelect=$('#gguf-file'), ggufNote=$('#gguf-note');
let ggufQuery='', ggufRevision='', ggufEpoch=0;
function importSourceState(){
  const fields=importForm.elements;
  const source=fields.url.value.trim().replace(/^"(.*)"$/, '$1');
  const repository=/^https?:\/\/huggingface\.co\/[^/]+\/[^/]+/i.test(source);
  const direct=repository && /\/(?:resolve|blob)\/[^/]+\/[^?#]+\.gguf(?:[?#]|$)/i.test(source);
  const local=!/^https?:/i.test(source) && /\.gguf$/i.test(source);
  const query=JSON.stringify([source, fields.revision.value, fields.subfolder.value]);
  return {query, repository, direct, local};
}
function syncGGUF(){
  const {query,repository,direct,local}=importSourceState();
  if (ggufQuery!==query) {
    ggufEpoch++;ggufQuery=query;ggufRevision='';ggufList.disabled=false;
    ggufSelect.replaceChildren();ggufSelect.disabled=true;ggufSelect.closest('.field, label').hidden=true;
    ggufNote.textContent='';
  }
  const native=!!ggufSelect.value || direct || local;
  $('#gguf-options').hidden=!repository && !local;
  ggufList.hidden=!repository || direct;
  const fields=importForm.elements;
  for (const name of ['conversion','precision','profile','task']) fields[name].disabled=native;
  fields.conversion.closest('.grid').hidden=native;
  for (const name of ['profile','task']) fields[name].closest('.field, label').hidden=native;
  for (const name of ['destination','register','id','device','memory_gib']) fields[name].disabled=local;
  const submit=importForm.querySelector('[type=submit]');
  if (local && !submit.dataset.local) {
    submit.dataset.local='true';submit.textContent='Continue to registration';
  } else if (!local && submit.dataset.local) {
    delete submit.dataset.local;submit.textContent='Import model';
  }
  if (local) ggufNote.textContent='Register this local GGUF in place. No output folder or import is needed.';
  else if (native) ggufNote.textContent='Native GGUF · text only'+(ggufSelect.value?' · revision '+ggufRevision.slice(0,12):'')+'. Original file preserved. Load to verify GenAI compatibility.';
  else if (ggufSelect.options.length) ggufNote.textContent='Choose one language model. Select original format to use the regular import.';
  updateImportRatio();
}
ggufList.onclick=async()=>{
  const {query}=importSourceState(), ticket=++ggufEpoch;
  const [url,revision,subfolder]=JSON.parse(query);
  ggufList.disabled=true;ggufNote.textContent='Checking files…';
  try {
    const result=await api('/api/models/inspect',{purpose:'gguf_files',url,revision,subfolder});
    if (ticket!==ggufEpoch || query!==importSourceState().query) return;
    ggufRevision=result.revision;
    ggufSelect.replaceChildren(new Option('Original format · OpenVINO or Safetensors',''));
    for (const item of result.files) {
      const size=item.size_bytes?' · '+fmtMemory(item.size_bytes/1024**3)+' GiB':'';
      const parts=item.parts>1?' · '+item.parts+' parts':'';
      const option=new Option(item.file+size+parts+(item.missing?' · missing part':''),item.file);
      option.disabled=!!item.missing;
      ggufSelect.add(option);
    }
    ggufSelect.disabled=ggufSelect.closest('.field, label').hidden=!result.files.length;
    if (result.files.length) {
      syncGGUF();ggufSelect.focus();
    } else ggufNote.textContent='No GGUF files found at this revision and subfolder.';
  } catch(error) {
    if(ticket===ggufEpoch)ggufNote.textContent=error.message;
  } finally { if(ticket===ggufEpoch)ggufList.disabled=false; }
};
ggufSelect.addEventListener('change',updateImportSource);
for(const name of ['revision','subfolder']) importForm.elements[name].addEventListener('input',updateImportSource);
function updateImportRatio() {
  const {precision, conversion, ratio} = importForm.elements;
  ratio.disabled = precision.disabled || precision.value !== 'int4' || conversion.value !== 'auto';
  ratio.closest('.field, label').hidden = ratio.disabled;
  ratio.setCustomValidity(!ratio.disabled && ratio.value !== '' && ratio.valueAsNumber <= 0
    ? 'Enter a ratio greater than 0, or choose INT8 weights.' : '');
}
importForm.elements.precision.addEventListener('change', updateImportRatio);
importForm.elements.conversion.addEventListener('change', updateImportRatio);
importForm.elements.ratio.addEventListener('input', updateImportRatio);
updateImportRatio();
importForm.onsubmit = async event => {
  event.preventDefault();
  try {
    syncGGUF();
    if (importSourceState().local) {openRegister(importForm.elements.url.value.trim().replace(/^"(.*)"$/, '$1'));return;}
    const body = formObject(importForm);
    if (body.gguf_file) body.gguf_revision=ggufRevision;
    else delete body.gguf_file;
    if (!body.ratio) delete body.ratio;
    numbers(body, ['memory_gib', 'ratio']);
    body.register = $('#download-register').checked;
    await api('/api/downloads', body);
    toast('Model import started');
    await refresh();
  } catch (error) { toast(error.message); }
};
function hideApiKey(){$('#server-api-key').type='password';$('#show-api-key').textContent='Show';$('#show-api-key').setAttribute('aria-pressed','false');}
$('#generate-api-key').onclick=async()=>{const button=$('#generate-api-key');button.disabled=true;try{const result=await api('/api/server/api-key',{});$('#server-api-key').value=result.api_key;hideApiKey();toast('New key generated. Copy it, then Save server settings to activate it.');}catch(error){toast(error.message);}finally{button.disabled=false;}};
$('#copy-api-key').onclick=async()=>{const field=$('#server-api-key'),value=field.value||key;if(!value){toast('Generate or enter an API key first.');return;}try{await navigator.clipboard.writeText(value);toast('API key copied');}catch{field.value=value;field.type='text';field.focus();field.select();$('#show-api-key').textContent='Hide';$('#show-api-key').setAttribute('aria-pressed','true');toast('Clipboard unavailable. The key is selected; press Ctrl+C to copy.');}};
$('#show-api-key').onclick=()=>{const field=$('#server-api-key'),show=field.type==='password';field.type=show?'text':'password';$('#show-api-key').textContent=show?'Hide':'Show';$('#show-api-key').setAttribute('aria-pressed',String(show));};
$('#restore-chat-tool-limits').onclick = () => {
  const form = $('#server-form');
  for (const [name, value] of Object.entries(InferenceClient.toolLimitDefaults)) form.elements[name].value = value;
};
$('#server-form').onsubmit=async e=>{e.preventDefault();try{const body=numbers(formObject(e.target),['port','load_timeout_seconds','request_timeout_seconds','download_max_gib']);
  const changedLimits = {};
  for (const name of Object.keys(InferenceClient.toolLimitDefaults)) {
    const field = e.target.elements[name];
    delete body[name];
    if (field.valueAsNumber !== Number(field.defaultValue)) changedLimits[name] = field.valueAsNumber;
  }
  // An unrelated settings save must preserve another browser’s recent edits.
  if (Object.keys(changedLimits).length) body.chat_tool_limits = changedLimits;
  body.terminal_metrics=e.target.elements.terminal_metrics.checked;body.context_compaction={enabled:e.target.elements.compaction_enabled.checked};for(const k of ['threshold','target_ratio','protect_first_n','protect_last_n','summary_max_tokens','timeout_seconds']){body.context_compaction[k]=Number(body['compaction_'+k])/(['threshold','target_ratio'].includes(k)?100:1);delete body['compaction_'+k];}delete body.compaction_enabled;body.allowed_origins=body.allowed_origins.split('\n').map(s=>s.trim()).filter(Boolean);if(!body.api_key)delete body.api_key;await api('/api/server',body);if(body.api_key){key=body.api_key;sessionStorage.setItem('lazyrig.key',key);e.target.elements.api_key.value='';hideApiKey();}UI.close($('#server-settings-dialog'));await refresh(true);toast('Server settings saved');}catch(e){toast(e.message);}};
$('#copy-base-url').onclick=()=>copy(location.origin+'/v1');
$('#copy-origin').onclick=()=>copy(location.origin);
$('#example-type').onchange=exampleModels;$('#api-model').onchange=renderExample;$('#copy-example').onclick=()=>copy($('#api-example').textContent);
$('#set-key').onclick=()=>$('#key-dialog').showModal();$('#key-form').onsubmit=async e=>{e.preventDefault();key=$('#client-key').value.trim();sessionStorage.setItem('lazyrig.key',key);dashboardAuthenticated=false;$('#key-dialog').close();await refresh(true);};bindBrowse();refresh(true);setInterval(()=>{if(!document.hidden)refresh();},2500);

$('#refresh-devices').onclick=async()=>{try{await api('/api/devices/refresh',{});await refresh(true);toast('Device detection refreshed');}catch(e){toast(e.message);}};
$('#download-register').onchange=()=>{$('#download-device').required=$('#download-form').elements.memory_gib.required=$('#download-register').checked;};
function updateImportSource() {
  const form = $('#download-form'), fields = form.elements;
  syncGGUF();
  const source = fields.url.value.trim().replace(/^"(.*)"$/, '$1');
  const local = /^(?:[a-z]:[\\/]|\/|\\\\|~[\\/])/i.test(source);
  let name = '', repository = false;
  if (local) {
    const parts = source.split(/[\\/]/).filter(Boolean);
    name = parts.at(-1) || '';
    const cache = parts.findIndex(part => part.startsWith('models--'));
    if (cache >= 0 && (cache === parts.length-1 ||
        (parts[cache+1] === 'snapshots' && cache+2 === parts.length-1))) {
      name = parts[cache].split('--').slice(2).join('--');
    }
  } else if (/^https?:\/\//i.test(source)) {
    try {
      const url = new URL(source), parts = url.pathname.split('/').filter(Boolean);
      repository = url.hostname.toLowerCase() === 'huggingface.co';
      if (repository) name = decodeURIComponent(parts[1] || '');
      else if (/\.zip$/i.test(url.pathname)) name = decodeURIComponent(parts.at(-1)).slice(0, -4);
    } catch { /* The source may still be incomplete while typing. */ }
  }
  if (ggufSelect.value || importSourceState().direct) {
    const filename=ggufSelect.value || source.split(/[?#]/)[0];
    name=filename.split('/').pop().replace(/(?:-00001-of-\d{5})?\.gguf$/i,'');
  }
  const alias = name.replace(/[^A-Za-z0-9_.-]/g, '-').replace(/^[^A-Za-z0-9]+/, '').slice(0, 80);
  const base = state?.server?.models_dir || 'models';
  const separator = base.includes('\\') ? '\\' : '/';
  const output = alias ? base.replace(/[\\/]+$/, '') + separator + alias + (local ? '-ov' : '') : '';
  for (const [field, value] of [[fields.destination, output], [fields.id, alias]]) {
    if (!field.value || field.value === field.dataset.suggestion) field.value = value;
    field.dataset.suggestion = value;
  }
  fields.revision.disabled = local || (!!name && !repository);
  fields.revision.closest('.field, label').hidden = fields.revision.disabled;
}
$('#download-url').addEventListener('input', updateImportSource);
$('#download-url').addEventListener('change', updateImportSource);

$('#allow-last-origin').onclick=()=>{const origin=[...(state.server.connection_errors||[])].reverse().find(e=>/^https?:\/\//.test(e.origin))?.origin;if(!origin){toast('No HTTP(S) origin found. For a file or sandboxed frontend, use Any frontend with API key.');return;}const field=$('#server-form').elements.allowed_origins;const origins=new Set(field.value.split('\n').filter(Boolean));origins.add(new URL(origin).origin);field.value=[...origins].join('\n');toast('Origin added to the form. Save server settings to apply it.');};



let runtimeSelectedVersion='', runtimeCheckSequence=0;
function renderRuntimeVersions(result){
  const field=$('#runtime-version-field'), select=$('#runtime-version-select');
  field.hidden=!result.choices?.length;
  if(field.hidden){
    if(result.status==='ready')runtimeSelectedVersion='';
    return;
  }
  const choices=result.choices;
  // Retain an explicit choice across checks as long as the channel still offers it.
  if(!choices.some(choice=>choice.version===runtimeSelectedVersion))runtimeSelectedVersion='';
  const installed=choices.find(choice=>runtimeChoiceInstalled(choice,result));
  const selected=runtimeSelectedVersion||(result.can_update?result.target:'')||installed?.version||'';
  select.replaceChildren();
  if(!choices.some(choice=>choice.version===selected)){
    const placeholder=new Option('Choose a version','');
    placeholder.disabled=true;
    select.add(placeholder);
  }
  for(const channel of ['stable','nightly']){
    const group=document.createElement('optgroup');
    group.label=channel==='stable'?'Stable releases':'Nightly builds';
    for(const choice of choices.filter(item=>item.channel===channel)){
      const current=runtimeChoiceInstalled(choice,result)?' · Installed':'';
      const label=channel==='stable'?'Stable':'Nightly';
      group.append(new Option(choice.version+' · '+label+current,choice.version));
    }
    if(group.children.length)select.append(group);
  }
  select.value=selected||'';
}
function runtimeChoiceInstalled(choice,result){
  return choice.installed??(choice.version===result.installed?.['openvino-genai']);
}
function renderRuntimeActions(result){
  const busy=result.status==='checking'||result.status==='updating'||!!runtimeUpdatePending;
  const select=$('#runtime-version-select'), choices=result.choices;
  const choice=choices?.find(item=>item.version===select.value);
  const installed=choice&&runtimeChoiceInstalled(choice,result);
  const canInstall=choices?result.can_select&&choice&&!installed:result.can_update;
  $('#runtime-local-only').disabled=busy;
  $('#runtime-restore-verified').disabled=busy||!result.can_restore_verified;
  $('#runtime-update-install').disabled=busy||!canInstall;
  $('#runtime-update-revert').disabled=busy||!result.can_revert;
  $('#runtime-update-check').disabled=busy;
  $('#runtime-allow-nightly').disabled=busy;
  select.disabled=busy||!choices?.length;

  let message=result.message||'Check for compatible runtime versions.';
  if(!busy&&result.can_select){
    if(!choice)message='Choose the runtime version to install.';
    else if(installed)message='This runtime is installed. Choose another version to switch.';
    else{
      message=`Install and restart will switch the main server runtime to ${choice.version}.`;
      if(choice.qwen_multi_ready===false)message+=' Qwen multi-image editing requires a newer runtime.';
    }
  }
  if(result.catalog_warning&&!message.includes(result.catalog_warning))message+=' '+result.catalog_warning;
  $('#runtime-update-message').textContent=message;
}
function renderRuntimeUpdate(result){
  runtimeUpdateState=result;
  $('#runtime-build').textContent=result.build?'LazyRig'+(state?.version?' v'+state.version:'')+' · Build '+result.build:'';
  const names={'openvino':'OpenVINO™','openvino-genai':'OpenVINO GenAI','openvino-tokenizers':'OpenVINO Tokenizers'};
  const versions=Object.entries(result.installed||{}).map(([name,value])=>`<dt>${esc(names[name]||name)}</dt><dd><code>${esc(result.installed_builds?.[name]||value||'Not installed')}</code></dd>`);
  if(result.latest_release&&!result.choices?.some(choice=>choice.version===result.latest_release))versions.push(`<dt>Latest stable OpenVINO GenAI</dt><dd><code>${esc(result.latest_release)}</code></dd>`);
  $('#runtime-allow-nightly').checked=result.allow_nightly===true;
  if(!Array.isArray(result.choices)&&result.target)versions.push(`<dt>Selected GenAI (${esc(result.target_channel||'stable')})</dt><dd><code>${esc(result.target)}</code></dd>`);
  const info=result.pair||{}, d=info.d11||{}, good=info.last_good;
  const description=$('#runtime-d11-state');
  description.hidden=!info.supported;
  if(info.supported){
    const label=d.status||'Unverified', ids=d.replacements||{};
    versions.push('<dt>K/V offload (Experimental)</dt><dd><code>'+esc(label)+'</code></dd>');
    if(d.custom_builds){
      for(const [title,key,file] of [['GenAI','genai','openvino_genai.dll'],['Intel GPU','gpu','openvino_intel_gpu_plugin.dll']]){
        const hash=ids[file]||'';
        versions.push('<dt>Bundled '+title+'</dt><dd><code title="'+esc(hash)+'">'+esc(d.custom_builds[key]+' · '+hash.slice(0,12))+'</code></dd>');
      }
    }
    description.textContent=[d.reference,d.message,'Runtime updates change the shared dependencies. The two bundled components keep their own versions.'].filter(Boolean).join(' ');
  }
  $('#runtime-update-versions').innerHTML=versions.join('');
  renderRuntimeVersions(result);
  $('#runtime-recovery').hidden=!result.previous_version;
  $('#runtime-revert-label').textContent='Previous stock runtime';
  $('#runtime-previous-version').textContent=result.previous_version||'';
  const restore=$('#runtime-restore-verified');
  restore.hidden=!good||!result.can_restore_verified||result.verified_is_previous;
  if(!restore.hidden)restore.textContent='Restore verified base '+good.version+' and restart';
  const note=$('#runtime-recovery-note');
  const recoveryNotes=[];
  if(result.can_revert)recoveryNotes.push(result.previous_requires_nightly
    ?'Revert restores the saved nightly runtime offline and keeps model settings.'
    :'Revert restores all three saved packages offline and keeps model settings.');
  if(result.previous_qwen_multi_ready===false&&result.qwen_profile?.ready)recoveryNotes.push('Restoring this version disables Qwen multi-image editing.');
  note.textContent=recoveryNotes.join(' ');
  note.hidden=!recoveryNotes.length;
  renderRuntimeActions(result);
  if(state?.qwen_runtime && result.qwen_profile){state.qwen_runtime=result.qwen_profile;window.Chat?.updateModels();}
  const last=result.last_update;
  $('#runtime-update-last').textContent=last?`Last update: ${last.message||last.status}`:'';
}
function scheduleRuntimeUpdatePoll(){clearTimeout(runtimeUpdateTimer);runtimeUpdateTimer=setTimeout(pollRuntimeUpdate,2000);}
async function pollRuntimeUpdate(){
  if(!runtimeUpdatePending&&!$('#runtime-update-dialog').open)return;
  if(runtimeUpdatePolling){scheduleRuntimeUpdatePoll();return;}
  runtimeUpdatePolling=true;
  const sequence=runtimeCheckSequence;
  try{
    const result=await api('/api/runtime/update',undefined,10000), last=result.last_update;
    if(sequence!==runtimeCheckSequence)return;
    const finished=!!runtimeUpdatePending&&last?.id===runtimeUpdatePending&&last.status!=='updating';
    if(finished){
      runtimeUpdatePending='';sessionStorage.removeItem('lazyrig.runtime-update');
      runtimeSelectedVersion='';
      toast(last.message||'Runtime update finished');await refresh();
    }
    if(runtimeUpdatePending&&result.status==='ready'&&result.check_id===runtimeUpdatePending&&last?.id!==runtimeUpdatePending){
      runtimeUpdatePending='';sessionStorage.removeItem('lazyrig.runtime-update');
      result.can_update=result.can_select=result.can_revert=result.can_restore_verified=false;result.message='The update was not accepted by the server. Check again before retrying.';
    }
    if(runtimeUpdatePending&&result.status!=='updating')result.message='Runtime update is in progress. Waiting for the server to restart…';
    renderRuntimeUpdate(result);
    if(finished&&result.status==='idle'&&$('#runtime-update-dialog').open)await checkRuntimeUpdate();
    else if(result.status==='checking'||runtimeUpdatePending)scheduleRuntimeUpdatePoll();
  }catch(error){
    if(sequence!==runtimeCheckSequence)return;
    $('#runtime-update-message').textContent=runtimeUpdatePending
      ?'Waiting for LazyRig to restart. Check the updater console or logs/runtime-update.log for progress. If it reports failure, repair the environment and start LazyRig again.'
      :error.message;
    if(runtimeUpdatePending)scheduleRuntimeUpdatePoll();
  }finally{runtimeUpdatePolling=false;}
}
async function checkRuntimeUpdate(allowNightly){
  const sequence=++runtimeCheckSequence;
  clearTimeout(runtimeUpdateTimer);
  $('#runtime-update-install').disabled=$('#runtime-update-revert').disabled=$('#runtime-restore-verified').disabled=true;
  $('#runtime-update-check').disabled=$('#runtime-version-select').disabled=$('#runtime-allow-nightly').disabled=true;
  $('#runtime-update-message').textContent='Checking compatible runtime builds…';
  try{
    const query={offline:$('#runtime-local-only').checked};
    if(typeof allowNightly==='boolean')query.allow_nightly=allowNightly;
    const result=await api('/api/runtime/check',query,10000);
    if(sequence!==runtimeCheckSequence)return;
    renderRuntimeUpdate(result);
    if(result.status==='checking'||runtimeUpdatePending)scheduleRuntimeUpdatePoll();
  }catch(error){
    if(sequence!==runtimeCheckSequence)return;
    $('#runtime-update-message').textContent=error.message;
    $('#runtime-update-check').disabled=$('#runtime-allow-nightly').disabled=false;
  }
}
$('#runtime-update-open').onclick=()=>{
  runtimeSelectedVersion='';
  $('#runtime-update-dialog').showModal();
  if(runtimeUpdatePending)pollRuntimeUpdate();else checkRuntimeUpdate();
};
$('#runtime-update-check').onclick=()=>checkRuntimeUpdate();
$('#runtime-allow-nightly').onchange=e=>checkRuntimeUpdate(e.target.checked);
$('#runtime-local-only').onchange=()=>checkRuntimeUpdate();
$('#chat-qwen-settings').onclick=()=>$('#runtime-update-open').click();
$('#runtime-version-select').onchange=event=>{
  runtimeSelectedVersion=event.target.value;
  renderRuntimeActions(runtimeUpdateState);
};
async function applyRuntimeVersion(revert,restoreVerified=false){
  const button=$(restoreVerified?'#runtime-restore-verified':revert?'#runtime-update-revert':'#runtime-update-install');
  if(button.disabled||runtimeUpdatePending||!runtimeUpdateState?.check_id)return;
  const request={check_id:runtimeUpdateState.check_id};
  if(restoreVerified)request.restore_verified=true;
  else if(revert)request.revert=true;
  else if(Array.isArray(runtimeUpdateState.choices))request.target=$('#runtime-version-select').value;
  ++runtimeCheckSequence;
  clearTimeout(runtimeUpdateTimer);
  runtimeUpdatePending=request.check_id;
  sessionStorage.setItem('lazyrig.runtime-update',runtimeUpdatePending);
  renderRuntimeActions(runtimeUpdateState);
  try{renderRuntimeUpdate(await api('/api/runtime/update',request,10000));}
  catch(error){
    if(error.status){
      runtimeUpdatePending='';sessionStorage.removeItem('lazyrig.runtime-update');
      renderRuntimeActions(runtimeUpdateState);
      $('#runtime-update-message').textContent=error.message;
      return;
    }
    $('#runtime-update-message').textContent='Waiting for the update receipt or server restart. Check the updater console for progress.';
  }
  scheduleRuntimeUpdatePoll();
}
$('#runtime-update-install').onclick=()=>applyRuntimeVersion(false);
$('#runtime-update-revert').onclick=()=>applyRuntimeVersion(true);
$('#runtime-restore-verified').onclick=()=>applyRuntimeVersion(false,true);
if(runtimeUpdatePending)pollRuntimeUpdate();

$('#server-settings-open').onclick=()=>{renderServer();window.Help.install();UI.open($('#server-settings-dialog'));};
$('#server-settings-dialog').addEventListener('close',()=>{$('#server-api-key').value='';hideApiKey();});
$('#model-editor').addEventListener('close',syncModelEditorTriggers);
$('#model-search').oninput=filterModels;
$$('[data-model-filter]').forEach(button=>button.onclick=()=>{modelFilter=button.dataset.modelFilter;filterModels();});
