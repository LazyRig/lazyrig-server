'use strict';
// Connection configuration is owner-managed. The chat supplies only saved IDs.
window.MCP = (() => {
  const el = id => document.getElementById(id);
  const object = value => value && typeof value === 'object' && !Array.isArray(value);
  const html = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const labels = {stdio:'Local command','streamable-http':'HTTP',sse:'Legacy SSE'};
  const manager = el('mcp-dialog'), picker = el('mcp-chat-dialog'), form = el('mcp-editor-form');
  let data = {available:null, servers:[]}, mode = 'list', loading = null, mutation = false, timer = null;
  let importType='bundle',bundle=null,bundleController=null,bundleEpoch=0,bundleFieldSequence=0;
  let selected = new Set(), selection = {servers:[],busy:false,task:'chat'}, removeId = null, expanded = false;
  let savingSelection=false, selectionError='', pickerLoadError='';
  const connectingFromChat=new Set(), chatConnectionErrors=new Map();

  function notice(id, text, warning = false) {
    const target = el(id); target.textContent = text || ''; target.hidden = !text;
    target.classList.toggle('warning', warning);
  }
  function failure(error, id = 'mcp-notice') { notice(id, error?.message || 'The MCP request could not be completed.', true); }
  function isConnected(server) { return server.status === 'connected'; }
  // Keep this browser's consent outside conversation records, drafts and exports.
  const grantKey = (threadId, serverId) => 'lazyrig.mcp-auto.' + threadId + '.' + serverId;
  function chatAllows(threadId, serverId) {
    try { return Boolean(threadId && serverId && localStorage.getItem(grantKey(threadId, serverId)) === '1'); }
    catch { return false; }
  }
  function allowForChat(threadId, serverId) { localStorage.setItem(grantKey(threadId, serverId), '1'); }
  function clearChatGrants(threadIds) {
    // Include any grants left behind by servers no longer in the picker.
    const prefix = 'lazyrig.mcp-auto.';
    // Storage can reorder its keys on each removal. Snapshot the names first.
    for(const key of Object.keys(localStorage)) {
      if(key.startsWith(prefix) && threadIds.has(key.slice(prefix.length, key.lastIndexOf('.')))) {
        localStorage.removeItem(key);
      }
    }
  }

  function revokeForChat(threadId, serverId) { localStorage.removeItem(grantKey(threadId, serverId)); }
  function statusText(server, chatGrant = false) {
    if (isConnected(server)) return (server.tool_count || 0) + ' tools · ' + (server.approval === 'auto' ? 'Automatic' : chatGrant ? 'Automatic in this chat' : 'Ask each time');
    return ({connecting:'Connecting…',disconnecting:'Disconnecting…',error:'Connection failed'}[server.status] || 'Disconnected');
  }
  function summary() {
    const ready = data.servers.filter(isConnected), count = el('mcp-connection-count');
    el('mcp-summary').textContent = data.available === false ? 'External Chat tools are unavailable.' : ready.length ? 'Ready to use in Chat.' : data.servers.length ? 'Choose a connection to use in Chat.' : 'Connect apps and tools to Chat.';
    count.hidden = !data.servers.length; count.textContent = ready.length + ' connected';
    updateChat(selection);
  }
  async function refresh(quiet = false) {
    if (loading) return loading;
    loading = (async () => {
      try {
        const result = await api('/api/mcp');
        if (!Array.isArray(result.servers)) throw new Error('The MCP server returned an invalid connection list.');
        const changed = JSON.stringify(result) !== JSON.stringify(data)||Boolean(pickerLoadError);
        pickerLoadError='';
        if (data.available === false && result.available === true && mode === 'list') notice('mcp-notice', '');
        data = result; summary();
        if (changed && manager.open && mode === 'list') renderList();
        if (changed && picker.open) renderPicker();
        return data;
      } catch (error) {
        if (!quiet) failure(error, picker.open && !manager.open ? 'mcp-chat-notice' : 'mcp-notice');
        throw error;
      } finally { loading = null; }
    })();
    return loading;
  }
  function refreshSummary() { refresh(true).catch(() => {}); }
  function setMode(next, title) {
    mode = next;
    for (const [id, value] of Object.entries({'mcp-list-view':'list','mcp-editor-form':'edit','mcp-import-view':'import','mcp-tools-view':'tools','mcp-remove-view':'remove'})) el(id).hidden = next !== value;
    el('mcp-dialog-title').textContent = title || 'MCP connections';
    el('mcp-dialog-subtitle').textContent = ({list:'Connect apps and make their tools available in Chat.',edit:'Use the connection settings supplied by your MCP server.',import:'Add a bundle file or an existing MCP configuration.',tools:'Tools advertised by this connection.',remove:'Remove a saved connection.'}[next]);
    el('mcp-back').hidden = next === 'list'; el('mcp-done').hidden = next !== 'list';
    el('mcp-save').hidden = next !== 'edit'; el('mcp-remove-confirm').hidden = next !== 'remove'; importActions();
    el('mcp-footer-note').hidden = next !== 'list';
    notice('mcp-notice', ''); manager.querySelector('.settings-scroll').scrollTop = 0;
    if (next === 'list') renderList();
    UI.decorate(manager);
  }
  function renderList() {
    el('mcp-list-count').textContent = data.servers.length + (data.servers.length === 1 ? ' connection' : ' connections');
    el('mcp-add').disabled = mutation; el('mcp-import-open').disabled = mutation;
    if (data.available === false) notice('mcp-notice', data.dependency_error || 'External Chat tools are unavailable.', true);
    el('mcp-server-list').innerHTML = data.servers.length ? data.servers.map(server => {
      const connected = isConnected(server), pending = ['connecting','disconnecting'].includes(server.status);
      const name = html(server.name), id = html(server.id);
      return '<article class="mcp-server-row" data-mcp-server="' + id + '"><span class="mcp-server-symbol" aria-hidden="true">' + UI.icon(server.transport === 'stdio' ? 'terminal' : 'link') + '</span><div class="mcp-server-copy"><strong>' + name + '</strong><div class="mcp-server-meta"><span class="mcp-state-dot" data-status="' + html(server.status) + '"></span><span>' + html(statusText(server)) + '</span><span class="mcp-transport-label">' + html(labels[server.transport] || server.transport) + '</span></div>' + (server.error ? '<p class="mcp-inline-error">' + html(server.error) + '</p>' : '') + '</div><div class="mcp-server-actions">' + (connected ? UI.button('code','View tools for '+server.name,'data-mcp-action="tools" data-id="'+id+'"') : '') + UI.button(connected ? 'stop' : 'play', (connected ? 'Disconnect ' : 'Connect ') + server.name, 'data-mcp-action="'+(connected ? 'disconnect':'connect')+'" data-id="'+id+'" '+(pending||mutation||data.available===false?'disabled':''),connected?'':'mcp-connect-button') + UI.button('gear','Edit '+server.name,'data-mcp-action="edit" data-id="'+id+'" '+(pending||mutation?'disabled':'')) + UI.button('trash','Remove '+server.name,'data-mcp-action="remove" data-id="'+id+'" '+(pending||mutation?'disabled':'')) + '</div></article>';
    }).join('') : '<div class="mcp-empty"><span class="mcp-empty-icon" aria-hidden="true">'+UI.icon('plug')+'</span><strong>No connections yet</strong><p>Add an MCP connection to use its tools in Chat.</p><button type="button" class="secondary" data-mcp-add>Add connection</button></div>';
    el('mcp-server-list').querySelector('[data-mcp-add]')?.addEventListener('click', () => edit());
  }
  async function openManager() {
    setMode('list'); UI.open(manager); poll(); await refresh().catch(() => {});
  }
  function transportFields() {
    const local = form.elements.transport.value === 'stdio';
    el('mcp-stdio-fields').hidden = !local; el('mcp-http-fields').hidden = local;
    el('mcp-cwd-field').hidden = !local; el('mcp-env-field').hidden = !local; el('mcp-headers-field').hidden = local;
    form.elements.command.required = local; form.elements.url.required = !local;
  }
  function advanced(value) {
    expanded = value; el('mcp-advanced').hidden = !value;
    el('mcp-advanced-toggle').setAttribute('aria-expanded', String(value));
  }
  function permissionNote() {
    el('mcp-permission-note').textContent = form.elements.approval.value === 'auto' ? 'Allow this trusted connection to run tools when selected in a chat.' : 'Review each tool call in the conversation.';
  }
  function edit(id) {
    const server = data.servers.find(item => item.id === id);
    if (server && isConnected(server)) { notice('mcp-notice','Disconnect '+server.name+' before editing its settings.',true); return; }
    setMode('edit', server ? 'Edit connection' : 'Add connection'); form.reset();
    const values = server || {transport:'stdio',args:[],env:{},headers:{},timeout:60,approval:'ask'};
    for (const name of ['id','name','transport','command','cwd','url','timeout','approval']) form.elements[name].value = values[name] ?? '';
    form.elements.args.value = JSON.stringify(values.args || [],null,2);
    form.elements.env.value = JSON.stringify(values.env || {},null,2);
    form.elements.headers.value = JSON.stringify(values.headers || {},null,2);
    el('mcp-private-command-note').hidden = ![values.command,values.cwd,...(values.args||[])].includes('[configured]');
    advanced(false); transportFields(); permissionNote(); form.elements.name.focus();
  }
  function parse(field, expected) {
    let value; try { value = JSON.parse(field.value.trim() || (expected === 'array' ? '[]' : '{}')); }
    catch { advanced(true); field.focus(); throw new Error('Enter valid JSON in '+(field.name === 'args' ? 'Arguments' : field.name === 'env' ? 'Environment variables' : 'HTTP headers')+'.'); }
    if (expected === 'array' ? !Array.isArray(value)||value.some(item=>typeof item!=='string') : !object(value)||Object.values(value).some(item=>item!==null&&typeof item!=='string')) {
      advanced(true); field.focus(); throw new Error(expected==='array'?'Arguments must be a JSON array of strings.':'Each environment variable or header must be a string; null keeps an existing value.');
    }
    return value;
  }
  async function save(event) {
    event.preventDefault(); if (mutation) return;
    try {
      const body={name:form.elements.name.value.trim(),transport:form.elements.transport.value,approval:form.elements.approval.value,timeout:Number(form.elements.timeout.value)};
      if (form.elements.id.value) body.id=form.elements.id.value;
      if(body.transport==='stdio') Object.assign(body,{command:form.elements.command.value.trim(),args:parse(form.elements.args,'array'),cwd:form.elements.cwd.value.trim(),env:parse(form.elements.env,'object')});
      else Object.assign(body,{url:form.elements.url.value.trim(),headers:parse(form.elements.headers,'object')});
      mutation=true;el('mcp-save').disabled=true;notice('mcp-notice','');
      await api('/api/mcp/servers',body);
      form.reset();setMode('list');await refresh();notice('mcp-notice','Connection saved. Select it in Chat to connect.');
    } catch(error) { failure(error); }
    finally {mutation=false;el('mcp-save').disabled=false;if(mode==='list')renderList();}
  }
  async function connectionAction(action,id) {
    const server=data.servers.find(item=>item.id===id);if(!server||mutation)return;
    if(action==='edit'){edit(id);return;}
    if(action==='remove') {removeId=id;setMode('remove','Remove '+server.name+'?');el('mcp-remove-message').textContent='Remove '+server.name+' from your saved MCP connections?';return;}
    if(action==='tools') {
      setMode('tools',server.name+' tools');el('mcp-tools-view').textContent='Loading tools…';
      try {const result=await catalog([id]);const tools=result.tools||[];el('mcp-tools-view').innerHTML=tools.map(tool=>{const f=tool.function,b=result.bindings?.[f.name];return '<div class="mcp-tool-summary"><strong>'+html(b?.tool_name||f.name)+'</strong><p>'+html(f.description||'No description supplied.')+'</p></div>';}).join('')||'<p class="fine">This connection has no tools.</p>';}catch(error){failure(error);}
      return;
    }
    mutation=true;renderList();notice('mcp-notice','');
    try {await api('/api/mcp/servers/'+encodeURIComponent(id)+'/'+action,{});await refresh();}
    catch(error){failure(error);}
    finally {mutation=false;if(mode==='list')renderList();poll();}
  }
  async function remove() {
    if(!removeId||mutation)return;mutation=true;el('mcp-remove-confirm').disabled=true;
    try {await api('/api/mcp/servers/'+encodeURIComponent(removeId)+'/remove',{});removeId=null;setMode('list');await refresh();}
    catch(error){failure(error);}
    finally {mutation=false;el('mcp-remove-confirm').disabled=false;if(mode==='list')renderList();}
  }
  function importTab(type, focus = false) {
    importType = type;
    for (const value of ['bundle','json']) {
      const tab = el('mcp-import-'+value+'-tab'), active = value === type;
      tab.setAttribute('aria-selected',String(active)); tab.tabIndex = active ? 0 : -1;
      if (active && focus) tab.focus();
    }
    el('mcp-bundle-panel').hidden = type !== 'bundle'; el('mcp-import-form').hidden = type !== 'json';
    importActions();
  }
  function importActions() {
    el('mcp-import-save').hidden = mode !== 'import' || importType !== 'json';
    el('mcp-bundle-install').hidden = mode !== 'import' || importType !== 'bundle' || !bundle;
    el('mcp-bundle-install').disabled = mutation || !bundle?.can_install;
    el('mcp-bundle-picker').disabled = mutation; el('mcp-bundle-panel').setAttribute('aria-busy',String(mutation));
    for (const value of ['bundle','json']) el('mcp-import-'+value+'-tab').disabled = mutation;
  }
  function bundlePicker(filename) {
    const target = el('mcp-bundle-picker'); target.classList.toggle('has-file',!!filename);
    target.innerHTML = '<span class="mcp-bundle-upload-icon" aria-hidden="true">'+UI.icon(filename?'file':'import')+'</span><strong>'+html(filename || 'Choose a .mcpb file')+'</strong><span class="fine">'+(filename?'Choose another file':'or drop it here · up to 64 MB')+'</span>';
  }
  function discardBundle() {
    const id = bundle?.bundle_id; bundle = null;
    if (id) api('/api/mcp/bundles/'+encodeURIComponent(id)+'/discard',{}).catch(()=>{});
  }
  function resetImport() {
    bundleEpoch++; const uploading=!!bundleController; bundleController?.abort(); bundleController = null;
    discardBundle(); if(uploading)mutation=false; el('mcp-bundle-file').value = '';
    el('mcp-bundle-form').reset(); el('mcp-bundle-form').hidden = true;
    el('mcp-bundle-review').replaceChildren(); el('mcp-bundle-config').replaceChildren();
    notice('mcp-bundle-warnings',''); el('mcp-bundle-note').textContent='Install only bundles you trust. Connect runs the local server.'; el('mcp-import-json').value = ''; bundlePicker(); importTab('bundle');
  }
  function openImport() { resetImport(); setMode('import','Import connections'); importTab('bundle'); el('mcp-bundle-picker').focus(); }
  function bundleControl(key, definition, value, index, multiple = false) {
    const type = definition.type, inputType = definition.sensitive ? 'password' : type === 'number' ? 'number' : type === 'boolean' ? 'checkbox' : 'text';
    const input = document.createElement('input'); input.type = inputType; input.dataset.mcpbField = key; input.id = 'mcpb-field-'+index;
    input.autocomplete = 'off'; input.spellcheck = false; input.setAttribute('aria-label',definition.title||key);
    input.required = !!definition.required && !multiple && !(definition.sensitive && definition.has_default) && (type !== 'boolean' || definition.sensitive);
    if(definition.sensitive&&type==='boolean')input.pattern='true|false';
    if(definition.sensitive&&type==='number')input.inputMode='decimal';
    if (type === 'boolean' && !definition.sensitive) input.checked = value === true;
    else if (!definition.sensitive && value !== undefined && value !== null) input.value = String(value);
    if (type === 'number') { input.step='any'; if (typeof definition.min === 'number') input.min=String(definition.min); if(typeof definition.max==='number') input.max=String(definition.max); }
    if (['directory','file'].includes(type)) input.placeholder = type === 'directory' ? 'Folder path on the LazyRig server' : 'File path on the LazyRig server';
    if (definition.sensitive) input.placeholder = type==='boolean'?'Enter true or false':'Enter '+(definition.title || key).toLowerCase();
    return input;
  }
  function addBundleValue(group, definition, value) {
    const row = document.createElement('div'); row.className='mcp-bundle-value';
    const control=bundleControl(group.dataset.mcpbGroup,definition,value,'multi-'+(++bundleFieldSequence),true);
    const remove=document.createElement('button'); remove.type='button';remove.className='icon-button';remove.dataset.mcpbRemove='';remove.setAttribute('aria-label','Remove value');remove.title='Remove value';remove.innerHTML=UI.icon('x');
    remove.onclick=()=>{row.remove();}; row.append(control,remove);group.querySelector('.mcp-bundle-values').append(row);return control;
  }
  function renderBundleFields(fields) {
    const container=el('mcp-bundle-config');container.replaceChildren();
    if(!Object.keys(fields).length)return;
    const heading=document.createElement('h3');heading.className='mcp-bundle-config-heading';heading.textContent='Connection settings';container.append(heading);
    let index=0;
    for(const [key,definition] of Object.entries(fields)) {
      if(!object(definition))continue;
      const title=definition.title||key, value=definition.sensitive?undefined:definition.default;
      const wrapper=document.createElement(definition.multiple?'div':'label');
      wrapper.className='field-label mcp-field mcp-bundle-field'+(definition.type==='boolean'&&!definition.sensitive?' mcp-bundle-checkbox':'');
      const caption=document.createElement('span');caption.className='mcp-bundle-field-label';caption.textContent=title;
      if(definition.required&&!(definition.sensitive&&definition.has_default)){const required=document.createElement('span');required.className='mcp-bundle-required';required.textContent='*';required.setAttribute('aria-label','required');caption.append(required);}
      const description=document.createElement('span');description.className='mcp-bundle-field-note';
      description.textContent=[definition.description||'', ['directory','file'].includes(definition.type)?'Use a path on the LazyRig server.':'',definition.sensitive&&definition.has_default?'Leave blank to use the bundle default.':''].filter(Boolean).join(' ');
      if(definition.multiple){
        wrapper.dataset.mcpbGroup=key;wrapper.append(caption);
        const rows=document.createElement('div');rows.className='mcp-bundle-values';wrapper.append(rows);
        for(const item of Array.isArray(value)&&value.length?value:[''])addBundleValue(wrapper,definition,item);
        const add=document.createElement('button');add.type='button';add.className='text-button mcp-bundle-add-value';add.dataset.mcpbAdd=key;add.innerHTML=UI.icon('plus')+'<span>Add value</span>';add.onclick=()=>addBundleValue(wrapper,definition,'').focus();wrapper.append(add);
        if(description.textContent)wrapper.append(description);
      }else{
        const control=bundleControl(key,definition,value,index++);
        if(definition.type==='boolean'&&!definition.sensitive){const copy=document.createElement('span');copy.append(caption);if(description.textContent)copy.append(description);wrapper.append(control,copy);}
        else{wrapper.append(caption,control);if(description.textContent)wrapper.append(description);}
      }
      container.append(wrapper);
    }
  }
  function bundleWarnings(values) {
    const explained=new Set([
      'Publisher signature has not been verified.',
      'Import saves files and a disconnected connection; Connect explicitly runs its command.',
      'Runtime version requirements are shown but have not been checked. Use a compatible installed runtime.',
      'Connecting a uv bundle may download Python or dependencies. Import does not run uv.'
    ]);
    return [...new Set((values||[]).map(String))].filter(message=>!explained.has(message));
  }
  function renderBundle() {
    const runtime=bundle.runtime||{},author=typeof bundle.author==='string'?bundle.author:bundle.author?.name;
    const runtimeName=({node:'Node.js',python:'Python',binary:'Native binary',uv:'uv'})[runtime.type||bundle.server_type]||runtime.type||bundle.server_type||'Local server';
    const requirements=object(runtime.requirements)?Object.entries(runtime.requirements).map(([name,value])=>name+' '+(typeof value==='string'?value:JSON.stringify(value))).join(' · '):'';
    el('mcp-bundle-review').innerHTML='<div class="mcp-bundle-heading"><h3>'+html(bundle.display_name||bundle.name)+'</h3><span class="mcp-bundle-version">'+html(bundle.version?'v'+bundle.version:'')+'</span></div>'+(author?'<p class="mcp-bundle-meta">By '+html(author)+'</p>':'')+(bundle.description?'<p class="mcp-bundle-description">'+html(bundle.description)+'</p>':'')+'<div class="mcp-bundle-capabilities"><span>'+UI.icon('terminal')+html(runtimeName)+'</span><span>'+html(bundle.files||0)+' files</span><span>Signature not verified</span></div>'+(requirements?'<p class="mcp-bundle-meta">Runtime requirement: '+html(requirements)+' · version not checked</p>':'');
    const warnings=bundleWarnings(bundle.warnings);
    if(!bundle.can_install&&!warnings.length)warnings.push('This bundle cannot be installed. Review its platform and runtime requirements.');
    notice('mcp-bundle-warnings',warnings.join('\n'),true);
    el('mcp-bundle-note').textContent=runtime.managed||bundle.server_type==='uv'?'Install only bundles you trust. Connect may download dependencies and run the server.':'Install only bundles you trust. Connect runs the local server.';
    el('mcp-bundle-form').hidden=false;el('mcp-bundle-name').value=String(bundle.display_name||bundle.name||'My tools').slice(0,80);el('mcp-bundle-approval').value='ask';
    renderBundleFields(object(bundle.user_config)?bundle.user_config:{});importActions();
  }
  async function inspectBundle(file) {
    if(!file||mutation)return;
    if(!/\.mcpb$/i.test(file.name)){failure(new Error('Choose a .mcpb bundle file.'));return;}
    if(!file.size||file.size>64*1024*1024){failure(new Error('Choose a nonempty .mcpb file up to 64 MB.'));return;}
    discardBundle();el('mcp-bundle-form').hidden=true;bundlePicker(file.name);
    const epoch=++bundleEpoch;bundleController=new AbortController();mutation=true;importActions();notice('mcp-notice','Reviewing bundle…');
    try{
      const response=await fetch('/api/mcp/bundles/inspect?filename='+encodeURIComponent(file.name),{method:'POST',headers:{'Content-Type':'application/octet-stream',...(key?{Authorization:'Bearer '+key}:{})},body:file,signal:bundleController.signal});
      const result=await response.json();
      if(!response.ok){if(response.status===401)UI.open(el('key-dialog'));throw new Error(result.error?.message||result.error||'Could not inspect this bundle.');}
      if(epoch!==bundleEpoch)return;
      if(!result.bundle_id)throw new Error('The server returned an invalid bundle preview.');
      bundle=result;notice('mcp-notice','');renderBundle();
    }catch(error){if(epoch===bundleEpoch&&error.name!=='AbortError'){failure(error);bundlePicker();}}
    finally{if(epoch===bundleEpoch){mutation=false;bundleController=null;importActions();}}
  }
  function bundleConfig() {
    const result=Object.create(null);
    for(const [key,definition] of Object.entries(bundle.user_config||{})) {
      const inputs=[...el('mcp-bundle-config').querySelectorAll('[data-mcpb-field]')].filter(input=>input.dataset.mcpbField===key);
      const privateDefault=definition.sensitive&&definition.has_default;
      if(definition.multiple){
        const values=inputs.map(input=>input.value).filter(value=>value!=='');
        if(privateDefault&&!values.length)continue;
        if(definition.required&&!values.length){inputs[0]?.focus();throw new Error('Add at least one value for '+(definition.title||key)+'.');}
        result[key]=values;
      }else{
        const input=inputs[0];if(!input)continue;
        if(definition.type==='boolean'&&!definition.sensitive){result[key]=input.checked;continue;}
        if(input.value===''&&(privateDefault||!definition.required))continue;
        if(definition.type==='number'){
          const number=Number(input.value);if(!Number.isFinite(number)){input.focus();throw new Error('Enter a number for '+(definition.title||key)+'.');}result[key]=number;
        }else if(definition.type==='boolean'){
          if(!['true','false'].includes(input.value)){input.focus();throw new Error('Enter true or false for '+(definition.title||key)+'.');}result[key]=input.value==='true';
        }else result[key]=input.value;
      }
    }
    return result;
  }
  async function installBundle(event) {
    event.preventDefault();if(mutation||!bundle?.can_install)return;
    try{
      const body={bundle_id:bundle.bundle_id,name:el('mcp-bundle-name').value.trim(),approval:el('mcp-bundle-approval').value,user_config:bundleConfig()};
      mutation=true;importActions();notice('mcp-notice','Installing connection…');
      const result=await api('/api/mcp/bundles/install',body);
      bundle=null;resetImport();setMode('list');await refresh();
      notice('mcp-notice',['Connection installed. Use Connect when ready.',...bundleWarnings(result.warnings)].join(' '));
    }catch(error){failure(error);}
    finally{mutation=false;importActions();if(mode==='list')renderList();}
  }
  function importBody(name,value) {
    if(!object(value))throw new Error('Connection '+name+' must be an object.');
    const type=value.transport||value.type||(value.command?'stdio':'streamable-http');
    const transport=({'http':'streamable-http','streamable_http':'streamable-http','streamableHttp':'streamable-http'}[type]||type);
    if(!Object.hasOwn(labels,transport))throw new Error('Unsupported connection type for '+name+'.');
    const body={name,transport,approval:value.approval==='auto'?'auto':'ask',timeout:value.timeout??60};
    if(transport==='stdio') {
      if(typeof value.command!=='string'||!value.command.trim())throw new Error('Connection '+name+' needs a command.');
      if(value.args!==undefined&&(!Array.isArray(value.args)||value.args.some(arg=>typeof arg!=='string')))throw new Error('Arguments for '+name+' must be a string array.');
      Object.assign(body,{command:value.command,args:value.args||[],cwd:value.cwd||'',env:value.env||{}});
    } else {
      if(typeof value.url!=='string'||!value.url.trim())throw new Error('Connection '+name+' needs a server URL.');
      Object.assign(body,{url:value.url,headers:value.headers||{}});
    }
    for(const map of [body.env,body.headers].filter(Boolean))if(!object(map)||Object.values(map).some(v=>typeof v!=='string'))throw new Error('Imported secret values must be strings for '+name+'.');
    return body;
  }
  async function importConfig(event) {
    event.preventDefault();if(mutation)return;
    let remaining,saved=0;
    try {
      const value=JSON.parse(el('mcp-import-json').value);
      if(!object(value)||!object(value.mcpServers)||!Object.keys(value.mcpServers).length)throw new Error('Paste a configuration with a nonempty mcpServers object.');
      const entries=Object.entries(value.mcpServers),limit=data.limits?.servers||16;
      if(entries.length+data.servers.length>limit)throw new Error('This configuration exceeds the '+limit+' connection limit. Remove saved connections or import fewer entries.');
      const bodies=entries.map(([name,config])=>importBody(name,config));remaining={...value.mcpServers};
      mutation=true;el('mcp-import-save').disabled=true;notice('mcp-notice','');
      for(let i=0;i<bodies.length;i++) {await api('/api/mcp/servers',bodies[i]);delete remaining[entries[i][0]];saved++;}
      resetImport();setMode('list');await refresh();notice('mcp-notice',saved+' connection'+(saved===1?'':'s')+' imported. Connect when ready.');
    }catch(error){if(saved&&remaining){el('mcp-import-json').value=JSON.stringify({mcpServers:remaining},null,2);failure(new Error(saved+' imported. Remaining configuration retained: '+error.message));await refresh(true).catch(()=>{});}else failure(error instanceof SyntaxError?new Error('Paste valid JSON configuration.'):error);}
    finally{mutation=false;el('mcp-import-save').disabled=false;if(mode==='list')renderList();}
  }
  function updateChat(value) {
    const wasBusy=Boolean(selection.busy);if(value)selection=value;
    const ids=Array.isArray(selection.servers)?selection.servers:[],button=el('chat-mcp-open'),badge=el('chat-mcp-count');
    badge.hidden=!ids.length;badge.textContent=String(ids.length);
    button.classList.toggle('active',!!ids.length);button.setAttribute('aria-pressed',String(!!ids.length));
    const title='MCP tools'+(ids.length?' · '+ids.length+' connection'+(ids.length===1?'':'s'):'');button.title=title;button.setAttribute('aria-label',title);
    button.disabled=selection.task!=='chat';
    if(picker.open&&wasBusy!==Boolean(selection.busy))renderPicker();
  }
  function renderPicker() {
    const busy=Boolean(selection.busy), known=new Set(data.servers.map(s=>s.id));
    const unavailable=data.available===false, removed=[...selected].filter(id=>!known.has(id));
    const needsSetup=Boolean(pickerLoadError)||unavailable||(data.available!==null&&(!data.servers.length||
      data.servers.some(s=>isConnected(s)?!s.tool_count:s.status==='error'||chatConnectionErrors.has(s.id))));
    const list=el('mcp-chat-list'), focused=document.activeElement?.dataset;
    el('mcp-chat-apply').disabled=savingSelection;
    el('mcp-chat-manage').hidden=!needsSetup;
    if(unavailable)notice('mcp-chat-notice',data.dependency_error || 'External Chat tools are unavailable.',true);
    else if(selectionError||pickerLoadError)notice('mcp-chat-notice',selectionError||pickerLoadError,true);
    else if(busy)notice('mcp-chat-notice','Finish or stop the current response before changing tools.');
    else notice('mcp-chat-notice','');
    list.innerHTML=data.servers.map(server=>{
      const id=server.id, checked=selected.has(id), connected=isConnected(server);
      const pending=connectingFromChat.has(id)||['connecting','disconnecting'].includes(server.status);
      const error=connected||pending?'':chatConnectionErrors.get(id)||server.error;
      const granted=server.approval!=='auto'&&chatAllows(selection.threadId,id);
      const status=connectingFromChat.has(id)?'Connecting.':error?'Connection failed':statusText(server,granted);
      const disabled=busy||mutation||savingSelection||(!checked&&(unavailable||server.status==='disconnecting'));
      const choice='<label class="field-label mcp-choice '+(checked?'selected':'')+'"><input type="checkbox" data-mcp-select="'+html(id)+'" '+(checked?'checked ':'')+(disabled?'disabled':'')+'><span class="mcp-choice-copy"><strong>'+html(server.name)+'</strong><span class="mcp-server-meta"><span class="mcp-state-dot" data-status="'+html(connectingFromChat.has(id)?'connecting':error?'error':server.status)+'"></span>'+html(status)+'</span>'+(error?'<span class="mcp-inline-error">'+html(error)+'</span>':'')+'</span>'+(connected?'<span class="mcp-choice-check" aria-hidden="true">'+UI.icon('check')+'</span>':!checked&&!pending&&!unavailable?'<span class="fine">Connect on selection</span>':'')+'</label>';
      const retry=checked&&!connected&&!pending&&!unavailable?'<button type="button" class="text-button" data-mcp-retry="'+html(id)+'" aria-label="Retry connecting '+html(server.name)+'" '+(disabled?'disabled':'')+'>Retry</button>':'';
      const reset=granted?'<button type="button" class="text-button" data-mcp-revoke="'+html(id)+'" aria-label="Ask each time for '+html(server.name)+' in this chat">Ask each time</button>':'';
      return '<div class="mcp-choice-card '+(checked?'selected':'')+'">'+choice+(retry||reset?'<div class="mcp-choice-actions">'+retry+reset+'</div>':'')+'</div>';
    }).join('')+removed.map(id=>'<label class="field-label mcp-choice selected"><input type="checkbox" data-mcp-select="'+html(id)+'" checked '+(busy||savingSelection?'disabled':'')+'><span class="mcp-choice-copy"><strong>Removed connection</strong><span class="fine">Clear this selection to continue.</span></span></label>').join('');
    if(!data.servers.length&&!selected.size)list.innerHTML=data.available===null?'<p class="fine">Loading connections.</p>':'<div class="mcp-empty"><span class="mcp-empty-icon" aria-hidden="true">'+UI.icon('plug')+'</span><strong>No connections yet</strong><p>Add an MCP connection, then choose it here.</p></div>';
    if(focused?.mcpSelect||focused?.mcpRetry||focused?.mcpRevoke)focusChoice(focused.mcpSelect||focused.mcpRetry||focused.mcpRevoke);
  }
  function focusChoice(id) {
    [...picker.querySelectorAll('[data-mcp-select]')].find(input=>input.dataset.mcpSelect===id&&!input.disabled)?.focus();
  }
  async function connectFromChat(id) {
    const server=data.servers.find(s=>s.id===id);
    if(!server||!selected.has(id)||data.available===false||connectingFromChat.has(id)||
      ['connecting','disconnecting','connected'].includes(server.status))return;
    chatConnectionErrors.delete(id);connectingFromChat.add(id);
    renderPicker();
    try {
      const updated=await api('/api/mcp/servers/'+encodeURIComponent(id)+'/connect',{});
      // This endpoint starts the handshake asynchronously. Show the returned
      // state immediately, then let the regular picker poll observe discovery.
      if(updated?.id===id){
        data={...data,servers:data.servers.map(s=>s.id===id?updated:s)};
        summary();
      }
      await refresh(true).catch(()=>{});
    }catch(error){
      chatConnectionErrors.set(id,error?.message||'The connection could not be started.');
    }finally{
      connectingFromChat.delete(id);if(picker.open)renderPicker();
    }
  }
  async function changeSelection(id, checked) {
    if(selection.busy||savingSelection)return;
    const chat=window.Chat?.mcpSelection?.();
    if(!chat||chat.threadId!==selection.threadId||chat.task!=='chat')return;
    const server=data.servers.find(s=>s.id===id);
    if(checked&&(!server||data.available===false))return;
    if(checked)selected.add(id);else {selected.delete(id);chatConnectionErrors.delete(id);}
    savingSelection=true;selectionError='';renderPicker();
    try {
      // Persist per-chat access separately from the shared connection and
      // its approval policy. Selecting never dispatches a tool call.
      await window.Chat.setMCPServers([...selected]);
    }catch(error) {
      selected=new Set(window.Chat.mcpSelection().servers);
      selectionError=error?.message||'Could not save chat tools.';
    }finally{
      savingSelection=false;if(picker.open){renderPicker();focusChoice(id);}
    }
    if(!selectionError&&checked)void connectFromChat(id);
  }
  async function openChat() {
    updateChat(window.Chat?.mcpSelection?.()||selection);selected=new Set(selection.servers||[]);selectionError='';renderPicker();UI.open(picker);poll();await refresh().catch(error=>{
      if(picker.open){pickerLoadError=error?.message||'Could not load connections.';renderPicker();}
    });
  }
  function poll() {
    clearTimeout(timer);if(!manager.open&&!picker.open)return;
    timer=setTimeout(async()=>{if(document.hidden){poll();return;}await refresh(true).catch(()=>{});poll();},2000);
  }
  async function catalog(ids) {
    if(!Array.isArray(ids)||!ids.length)return {tools:[],bindings:{}};
    return api('/api/mcp/tools?servers='+ids.map(encodeURIComponent).join(','));
  }
  el('mcp-manage-open').onclick=openManager;el('chat-mcp-open').onclick=openChat;
  el('mcp-add').onclick=()=>edit();el('mcp-back').onclick=()=>{form.reset();resetImport();removeId=null;setMode('list');};
  el('mcp-import-open').onclick=openImport;
  for(const type of ['bundle','json']){const tab=el('mcp-import-'+type+'-tab');tab.onclick=()=>importTab(type);tab.onkeydown=event=>{if(['ArrowLeft','ArrowRight','Home','End'].includes(event.key)){event.preventDefault();importTab(event.key==='Home'?'bundle':event.key==='End'?'json':type==='bundle'?'json':'bundle',true);}};}
  el('mcp-bundle-picker').onclick=()=>el('mcp-bundle-file').click();
  el('mcp-bundle-file').onchange=event=>{inspectBundle(event.target.files[0]);event.target.value='';};
  for(const kind of ['dragenter','dragover'])el('mcp-bundle-picker').addEventListener(kind,event=>{event.preventDefault();if(!mutation)el('mcp-bundle-picker').classList.add('dragging');});
  for(const kind of ['dragleave','drop'])el('mcp-bundle-picker').addEventListener(kind,event=>{event.preventDefault();el('mcp-bundle-picker').classList.remove('dragging');if(kind==='drop'){if(event.dataTransfer.files.length!==1)failure(new Error('Drop one .mcpb file at a time.'));else inspectBundle(event.dataTransfer.files[0]);}});
  el('mcp-bundle-form').onsubmit=installBundle;
  el('mcp-server-list').onclick=event=>{const button=event.target.closest('[data-mcp-action]');if(button)connectionAction(button.dataset.mcpAction,button.dataset.id);};
  el('mcp-transport').onchange=transportFields;form.elements.approval.onchange=permissionNote;
  el('mcp-advanced-toggle').onclick=()=>advanced(!expanded);form.onsubmit=save;
  form.addEventListener('invalid',event=>{if(event.target.closest('#mcp-advanced'))advanced(true);},true);
  el('mcp-import-form').onsubmit=importConfig;el('mcp-remove-confirm').onclick=remove;
  el('mcp-chat-list').onchange=event=>{const id=event.target.dataset.mcpSelect;if(id)void changeSelection(id,event.target.checked);};
  el('mcp-chat-list').onclick=event=>{
    const retry=event.target.closest('[data-mcp-retry]');if(retry){void connectFromChat(retry.dataset.mcpRetry);return;}
    const button=event.target.closest('[data-mcp-revoke]');if(!button)return;
    const id=button.dataset.mcpRevoke;
    try{
      revokeForChat(selection.threadId,id);renderPicker();
      const choice=[...picker.querySelectorAll('[data-mcp-select]')].find(input=>input.dataset.mcpSelect===id);
      (choice&&!choice.disabled?choice:picker.querySelector('[data-modal-close]')).focus();
    }catch(error){failure(error,'mcp-chat-notice');}
  };
  window.addEventListener('storage',event=>{
    if(picker.open&&(!event.key||event.key.startsWith(grantKey(selection.threadId,''))))renderPicker();
  });
  el('mcp-chat-apply').onclick=()=>UI.close(picker);
  el('mcp-chat-manage').onclick=async()=>{UI.close(picker);await openManager();};
  manager.addEventListener('close',()=>{form.reset();resetImport();clearTimeout(timer);poll();});
  picker.addEventListener('close',()=>{clearTimeout(timer);poll();});
  return {openManager,openChat,updateChat,catalog,refreshSummary,chatAllows,allowForChat,revokeForChat,clearChatGrants};
})();
