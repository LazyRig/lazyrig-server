'use strict';

// Recipes are values. Only an explicit selection replaces the editor draft,
// and only the editor's Save operation can apply it to a model.
window.ModelPresets=(()=>{
  const apiPath='/api/model-presets';
  const route=(device,rate)=>({
    mode:rate?'expert_offload':'single',devices:[device],allow_fallback:false,
    shared_memory:'budget',shares:{},...(rate?{expert_offload_percent:rate}:{})
  });
  function menu(){
    return `<div class="model-recipes">
      <label>Preset<span class="model-recipe-choice">
        <select id="d10-preset"></select>
        <span id="model-preset-custom" hidden>Custom</span>
      </span></label>
      <div class="model-recipe-actions">
        <button type="button" class="secondary" data-save-preset>Save preset…</button>
        <button type="button" class="text-button danger" data-delete-preset hidden>Delete preset</button>
      </div>
    </div>
    <p class="fine" id="model-preset-device-note" hidden></p>`;
  }
  let nextId=0;
  function dialog(title,description,fields,action){
    const id='model-preset-'+(++nextId);
    const modal=document.createElement('dialog');
    modal.className='model-preset-dialog';
    modal.setAttribute('aria-labelledby',id+'-title');
    modal.setAttribute('aria-describedby',id+'-description');
    if(!fields)modal.setAttribute('role','alertdialog');
    modal.innerHTML=`<form method="dialog">
      <div class="modal-heading"><span class="modal-symbol">${UI.icon('tune')}</span><h2 id="${id}-title">${esc(title)}</h2></div>
      <div class="recipe-body"><p class="fine" id="${id}-description">${esc(description)}</p>${fields}
        <p role="alert" data-recipe-error hidden></p></div>
      <div class="settings-footer"><button type="button" class="secondary" data-recipe-cancel>Cancel</button>
      <button type="submit" class="primary" data-recipe-ok>${esc(action)}</button></div></form>`;
    document.body.append(modal);
    const cancel=modal.querySelector('[data-recipe-cancel]');
    cancel.onclick=()=>modal.close();
    (fields?modal.querySelector('input'):cancel).autofocus=true;
    UI.open(modal);
    return modal;
  }
  function confirm(title,description,action,{centerMessage=false}={}){
    const modal=dialog(title,description,'',action);
    if(centerMessage)modal.classList.add('center-recipe-message');
    return new Promise(resolve=>{
      modal.querySelector('form').onsubmit=e=>{e.preventDefault();modal.close('ok');};
      modal.onclose=()=>{modal.remove();resolve(modal.returnValue==='ok');};
    });
  }

  function builtins(model){
    const recipes=[],lc=model.long_context,stock=model.stock_context_preset;
    if(stock)recipes.push({id:'stock',name:stock.label,on:false,settings:stock.settings});
    for(const p of (lc?.context_presets||[])){
      const d=lc.runtime_defaults;
      const automatic=p.adaptive===true;
      recipes.push({id:automatic?'1':'0',name:p.label,on:true,automatic,banks:p.banks,settings:{
        context_limit:p.context,memory_gib:d.memory_gib,pipeline:d.pipeline,
        generation:{max_tokens:p.max_tokens},mtp:{enabled:p.mtp,num_assistant_tokens:p.draft},
        plugin_config:d.plugin_config,
        scheduler_config:{...d.scheduler_config,max_num_batched_tokens:p.batch,enable_prefix_caching:p.reuse}
      }});
    }
    for(const p of model.diffusion_scheduler_info?.klein_presets||[])
      recipes.push({id:p.id,name:p.label,image:true,settings:p.generation});
    return recipes;
  }
  function canonical(raw,model){
    const v=structuredClone(raw);
    if(v.experimental_long_context){
      const defaults=model.long_context?.runtime_defaults;
      v.scheduler_config={...defaults?.scheduler_config,...v.scheduler_config,max_num_seqs:1};
      v.plugin_config={...defaults?.plugin_config,...v.plugin_config};
      v.experimental_expert_percent??=0;
      v.kv_adaptive??=true;
      v.pipeline??=model.pipeline; // Snapshots saved before pipeline editing.
    }
    if(v.mtp&&!v.mtp.device)delete v.mtp.device;
    const sc=v.scheduler_config;
    if(sc&&'checkpoint_spacing_tokens' in sc&&!sc.use_sparse_attention){
      const devices=v.experimental_device?[v.experimental_device]:(v.placement?.devices||[v.device]);
      const kind=devices.every(id=>id?.startsWith('GPU'))?'GPU':'CPU';
      const block=state.runtime_controls.find(c=>c.key==='checkpoint_spacing_tokens')?.block_tokens?.[kind]?.default;
      if(block&&Number.isInteger(sc.checkpoint_spacing_tokens)&&!('cache_interval_multiplier' in raw.scheduler_config)){
        sc.cache_interval_multiplier=sc.checkpoint_spacing_tokens/block;
        delete sc.checkpoint_spacing_tokens;
      }
    }
    return v;
  }
  function same(a,b){
    if(a===b)return true;
    if(!a||!b||typeof a!=='object'||typeof b!=='object'||Array.isArray(a)!==Array.isArray(b))return false;
    const keys=Object.keys(a);
    return keys.length===Object.keys(b).length&&keys.every(k=>Object.hasOwn(b,k)&&same(a[k],b[k]));
  }
  // Compare individual leaves. A change to temperature, name or weight
  // placement is independent of a change to the output budget.
  function overwritten(base,current,next){
    if(same(current,next)||same(base,current))return false;
    if(current&&typeof current==='object'&&!Array.isArray(current)&&next&&typeof next==='object'){
      return [...new Set([...Object.keys(base||{}),...Object.keys(current)])].some(
        k=>overwritten(base?.[k],current[k],next[k]));
    }
    return true;
  }
  function matches(v,p,model){
    const w=p.settings, cfg=v.scheduler_config;
    if(p.image)return Object.entries(w).every(([key,val])=>v.generation?.[key]===val);
    if(p.on!==!!v.experimental_long_context||v.context_limit!==w.context_limit||v.memory_gib!==w.memory_gib||
        (v.pipeline??model.pipeline)!==w.pipeline||v.mtp?.enabled!==w.mtp.enabled||
        v.generation.max_tokens!==w.generation.max_tokens)return false;
    if(p.on&&(v.kv_adaptive!==p.automatic||(!p.automatic&&v.kv_ram_offload_banks!==p.banks)))return false;
    if(v.plugin_config?.ATTENTION_BACKEND==='SDPA'||cfg?.use_sparse_attention===true)return false;
    return v.plugin_config?.KV_CACHE_PRECISION===w.plugin_config.KV_CACHE_PRECISION&&
      cfg?.cache_interval_multiplier===w.scheduler_config.cache_interval_multiplier&&
      Object.entries(w.scheduler_config).every(([key,val])=>cfg?.[key]===val);
  }

  // The switch only changes how the *current* draft is routed. Never
  // substitute a previous draft or a recipe when changing cache placement.
  function routed(v,on,banks,stockPlacement,automatic){
    const next=structuredClone(v);
    if(!!v.experimental_long_context===on)return next;
    if(on){
      const p=v.placement;
      if(p&&(p.devices.length!==1||p.mode==='split'||p.allow_fallback||p.shared_memory==='allow'))
        throw new Error('Choose one GPU without split placement or fallback before enabling K/V offload.');
      delete next.device;
      delete next.placement;
      Object.assign(next,{experimental_long_context:true,experimental_device:v.device,kv_adaptive:automatic,
        kv_ram_offload_banks:banks,experimental_expert_percent:p?.mode==='expert_offload'?p.expert_offload_percent:0});
    }else{
      const device=v.experimental_device, rate=v.experimental_expert_percent??0;
      const stock=stockPlacement?.devices?.length===1&&stockPlacement.devices[0]===device&&
        !stockPlacement.allow_fallback&&stockPlacement.shared_memory!=='allow'&&
        (stockPlacement.mode==='expert_offload'?stockPlacement.expert_offload_percent:0)===rate;
      next.device=device;
      next.placement=stock?structuredClone(stockPlacement):route(device,rate);
      for(const key of ['experimental_long_context','experimental_device','kv_ram_offload_banks','kv_adaptive','experimental_expert_percent'])
        delete next[key];
    }
    return next;
  }
  function toRecipe(p,v,stockPlacement,automatic,banks){
    if(p.image){
      const next=structuredClone(v);
      Object.assign(next.generation,p.settings);
      return next;
    }
    const s=p.settings, next=routed(v,p.on,banks,stockPlacement,automatic);
    next.context_limit=s.context_limit;
    next.memory_gib=s.memory_gib;
    next.mtp={...v.mtp,enabled:s.mtp.enabled};
    next.generation.max_tokens=s.generation.max_tokens;
    Object.assign(next.plugin_config,s.plugin_config);
    if(p.on){
      next.kv_adaptive=p.automatic;
      if(!p.automatic)next.kv_ram_offload_banks=p.banks;
    }
    delete next.scheduler_config.checkpoint_spacing_tokens;
    delete next.scheduler_config.num_kv_blocks;
    delete next.scheduler_config.num_linear_attention_blocks;
    delete next.scheduler_config.cache_interval_multiplier;
    delete next.scheduler_config.use_sparse_attention;
    delete next.scheduler_config.sparse_attention_config;
    if(next.plugin_config.ATTENTION_BACKEND==='SDPA')delete next.plugin_config.ATTENTION_BACKEND;
    Object.assign(next.scheduler_config,s.scheduler_config);
    return next;
  }

  function bind(form,model,on,read,defaultsReady,preview){
    const menu=form.querySelector('#d10-preset'),save=form.querySelector('[data-save-preset]');
    const del=form.querySelector('[data-delete-preset]'),toggle=form.querySelector('#long-context-switch');
    // Base-select renders a flex item for the selected label. Give it a
    // shrinkable text box so long names never displace the arrow or buttons.
    if(window.HTMLSelectedContentElement&&CSS.supports('appearance','base-select')){
      const display=document.createElement('button');
      display.type='button';
      display.append(document.createElement('selectedcontent'));
      menu.prepend(display);
    }
    const built=builtins(model),lc=model.long_context;
    const automaticRecipe=built.find(p=>p.automatic);
    const send=body=>api(apiPath,{model:model.id,scope:model.presets?.scope,...body});
    const custom=form.querySelector('#model-preset-custom'),deviceNote=form.querySelector('#model-preset-device-note');
    const autoDeviceReason=id=>lc?.targets?.find(row=>row.id===id)?.shared_memory
      ?'512K Auto requires a dedicated GPU. Select a dedicated GPU or use 512K Manual.' : '';
    const stockPlacement=preview?.stockPlacement??lc?.stock?.placement;
    const baselines=preview?.baselines??{};
    const openingBanks=form.elements.kv_ram_offload_banks?.valueAsNumber??lc?.banks;
    const openingMode=preview?.automatic??lc?.adaptive??true;
    let items=preview?.items||[],match;
    let listed=!!preview?.items||!model.presets?.scope;
    function options(){
      menu.length=0;
      const names=new Set(built.map(p=>p.name.toLowerCase()));
      for(const p of built)menu.add(new Option(p.name,p.id));
      for(const p of items){
        const duplicate=names.has(p.name.toLowerCase());
        menu.add(new Option(duplicate?p.name+' (saved)':p.name,p.id));
      }
      menu.disabled=!menu.length;
    }
    function sync(){
      if(!form.isConnected)return;
      match=null;
      try{
        const now=canonical(read(),model);
        // User snapshots are more specific than built-ins. The earliest saved
        // definition wins a tie across equivalent recipes, even after restart.
        match=items.find(p=>same(now,canonical(p.values,model)))||built.find(p=>matches(now,p,model));
      }catch{} // An incomplete field is custom until valid.
      // Re-evaluate for the current device draft, without hiding recipes on other targets.
      const autoOption=automaticRecipe&&Array.from(menu.options).find(option=>option.value===automaticRecipe.id);
      const reason=autoOption?autoDeviceReason(form.elements.device.value):'';
      if(autoOption){
        autoOption.disabled=!!reason;
        autoOption.title=reason;
      }
      deviceNote.textContent=reason;
      deviceNote.hidden=!reason;
      // Custom describes an unmatched draft. It is never a menu command.
      if(match)menu.value=match.id;
      else menu.selectedIndex=-1;
      custom.hidden=!!match;
      const descriptions=[!match&&custom.id,reason&&deviceNote.id].filter(Boolean);
      if(descriptions.length)menu.setAttribute('aria-describedby',descriptions.join(' '));
      else menu.removeAttribute('aria-describedby');
      del.hidden=!match?.values;
    }
    function replace(itemsFromServer){
      items=itemsFromServer;
      listed=true;
      options();
      sync();
    }
    function focusEditor(id){
      document.getElementById(id)?.focus({preventScroll:true});
    }
    function checkTarget(v){
      const devices=v.placement?.devices||[v.experimental_device??v.device];
      if(devices.some(d=>!placementDevices().some(row=>row.id===d)))
        throw new Error('A device saved in this preset is unavailable. Check Devices before applying.');
      if(v.experimental_long_context){
        if(!lc||lc.blocked)throw new Error(lc?.blocked||'K/V offload is unavailable on this registration. Check Devices.');
        const reason=kvDeviceReason(lc,v.experimental_device,v.experimental_expert_percent>0);
        if(reason)throw new Error(reason);
        if(v.kv_ram_offload_banks>lc.bank_total)throw new Error('The saved K/V bank count exceeds the current model layout.');
      }
      if(v.mtp?.enabled&&v.mtp.device&&!placementDevices().some(row=>row.id===v.mtp.device))
        throw new Error('The saved MTP device is unavailable. Check Devices.');
    }
    async function choose(p,switching=false){
      const origin=switching?toggle:menu;
      if(toggle)toggle.checked=on;
      sync();
      if(!p)return;
      try{
        if(p.automatic){
          const reason=autoDeviceReason(form.elements.device.value);
          if(reason)throw new Error(reason);
        }
        if(!switching&&match?.id===p.id)return;
        if(lc?.blocked&&switching){
          editModel(model.id,'general',{on:p.on,items});focusEditor(origin.id);return;
        }
        const current=read(switching);
        const banks=form.elements.kv_ram_offload_banks?.valueAsNumber??lc?.banks;
        const stock=current.placement??stockPlacement;
        const stockSequences=on
          ? (preview?.stockSequences!==undefined?preview.stockSequences:lc.stock?.scheduler_config?.max_num_seqs??null)
          : current.scheduler_config?.max_num_seqs??null;
        const automatic=current.kv_adaptive??openingMode;
        const next=switching?routed(current,p.on,banks,stock,automatic):p.values??toRecipe(p,current,stock,automatic,banks);
        if(switching&&!p.on){
          if(stockSequences===null)delete next.scheduler_config.max_num_seqs;
          else next.scheduler_config.max_num_seqs=stockSequences;
        }
        if((!switching||p.on)&&!p.image)checkTarget(next);
        // Compare the saved draft in the same transport format. A new
        // scheduler default or a placement wrapper is not an unsaved edit.
        const baseline=baselines[on];
        if(switching&&baseline&&!baselines[p.on]){
          const base=routed(baseline,p.on,openingBanks,stockPlacement,openingMode);
          if(!p.on){
            if(stockSequences===null)delete base.scheduler_config.max_num_seqs;
            else base.scheduler_config.max_num_seqs=stockSequences;
          }
          baselines[p.on]=base;
        }
        const before=canonical(current,model);
        const target=canonical(next,model);
        if(!switching&&!match&&baseline&&overwritten(canonical(baseline,model),before,target)){
          const ok=await confirm('Replace unsaved changes?',
            'This will replace unsaved custom settings. The saved model stays unchanged until you save the form.',
            'Replace changes',{centerMessage:true});
          if(!ok){sync();origin.focus();return;}
        }
        if(!form.isConnected)return;
        editModel(model.id,'general',{on:!!next.experimental_long_context,values:next,items:listed?items:undefined,banks,
          stockPlacement:stock,stockSequences,automatic:next.kv_adaptive??automatic,baselines:switching?baselines:undefined,
          pendingPath:switching?form.elements.path.value:undefined});
        focusEditor(origin.id);
      }catch(error){sync();toast(error.message,'error');}
    }
    async function removeUser(p){
      if(!p?.values||!await confirm('Delete preset?',`Delete “${p.name}” from this model? The current settings will stay exactly as they are.`,'Delete preset'))return false;
      try{
        const data=await send({action:'delete',id:p.id,revision:p.revision});
        if(!form.isConnected)return false;
        replace(data.presets);
        toast('Preset deleted. Model settings are unchanged.');
        return true;
      }catch(e){toast(e.message,'error');return false;}
    }
    function manage(values){
      const fields=`${items.length?'<label>Save as<select name="destination"><option value="">New preset</option>'+
        items.map(p=>'<option value="'+esc(p.id)+'">Replace '+esc(p.name)+'</option>').join('')+'</select></label><button type="button" class="text-button danger" data-delete-saved hidden>Delete selected preset</button>':''}
        <label>Preset name<input type="text" name="preset_name" autocomplete="off" required maxlength="64" placeholder="My settings"></label>`;
      const modal=dialog('Save model preset','Save this draft across all tabs for this model. File locations stay with the registration. The model itself stays unchanged.',fields,'Save preset');
      const inner=modal.querySelector('form'), name=inner.elements.preset_name, target=inner.elements.destination;
      const ok=inner.querySelector('[data-recipe-ok]'),error=inner.querySelector('[data-recipe-error]');
      // Also allow deletion without applying a snapshot. This covers
      // identical snapshots and a device that is no longer installed.
      const remove=inner.querySelector('[data-delete-saved]');
      if(remove)remove.onclick=async()=>{
        if(await removeUser(items.find(p=>p.id===target.value)))modal.close();
      };
      if(target)target.onchange=()=>{
        remove.hidden=!target.value;
        name.value=items.find(p=>p.id===target.value)?.name||'';
        ok.textContent=target.value?'Replace preset':'Save preset';
        name.focus();name.select();
      };
      modal.onclose=()=>{modal.remove();save.focus();};
      inner.onsubmit=async e=>{
        e.preventDefault();
        if(ok.disabled)return;
        const current=items.find(p=>p.id===target?.value);
        if(current&&!await confirm('Replace saved preset?',`Replace “${current.name}” with the current draft? Other presets and applied settings will stay unchanged.`,'Replace preset'))return;
        ok.disabled=true;
        try{
          const data=await send({action:'save',name:name.value,values,...(current?{id:current.id,revision:current.revision}:{})});
          if(!form.isConnected)return;
          replace(data.presets);
          modal.close();
          toast('Preset saved for this model. Save model settings to apply it.');
        }catch(e){error.textContent=e.message;error.hidden=false;}
        finally{ok.disabled=false;}
      };
    }
    save.onclick=async()=>{
      if(!form.reportValidity())return;
      try{await defaultsReady();if(form.isConnected)manage(read());}catch(e){toast(e.message,'error');}
    };
    del.onclick=async()=>{if(await removeUser(match))menu.focus();};
    if(toggle)toggle.onchange=()=>choose({on:toggle.checked},true);
    menu.onchange=()=>choose([...items,...built].find(p=>p.id===menu.value));
    for(const event of ['input','change','placement-applied','recipe-applied','click'])form.addEventListener(event,e=>{
      if(e.target===menu||e.target===toggle)return;
      if(event==='click'&&!e.target.closest('button'))return;
      sync();
    });
    options();
    try{baselines[on]??=read(true);}catch{}
    sync();
    defaultsReady().then(sync);
    // Fetch on every fresh open, including after saving a definition
    // without saving the model. A list from another tab may be newer.
    if(!listed){
      menu.disabled=save.disabled=true;
      send({action:'list'}).then(data=>{if(form.isConnected)replace(data.presets);})
        .catch(e=>{if(form.isConnected)toast(e.message,'error');})
        .finally(()=>{if(form.isConnected){menu.disabled=!menu.length;save.disabled=false;}});
    }
  }
  return {bind,menu,confirm,route};
})();
