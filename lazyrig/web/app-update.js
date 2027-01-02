'use strict';
// Read the server's shared release hint. Only a manual check enables downloading.
// Resolving or installing an OpenVINO runtime is a separate transaction.
window.AppUpdates=(()=>{
  const dialog=$('#app-release-dialog'),check=$('#app-check'),apply=$('#app-install');
  const buttons=$$('[data-app-release]'),restartTimeout=120000;
  // A polling tab can see another tab's check_id. Only the tab that actually
  // requested installation may follow the restart and perform a navigation.
  let result=null,started=false,timer,waiting=false,online=false;
  let restart=null,notice='',confirmed=false,suggestion=null;
  function paint(){
    const r=result||{},status=r.status,version=r.installed||state?.version;
    const suggested=(!status||status==='idle')&&suggestion;
    const available=['available','downloading','staged'].includes(status);
    const latest=r.version||suggested;
    const busy=['checking','downloading','installing'].includes(status);
    const hint=!online?'Server disconnected':(available||suggested)?'LazyRig Server v'+latest+' available':
      status==='current'?'LazyRig Server is up to date':'LazyRig Server updates';
    for(const button of buttons){
      const label=version?'v'+version:'LazyRig';
      const text=button.querySelector('span');
      if(text.textContent!==label)text.textContent=label;
      button.title=hint;button.setAttribute('aria-label',label+' · '+hint);
      button.classList.toggle('available',!!(available||suggested));
    }
    for(const label of $$('[data-server-status]'))label.textContent=$('#connection').textContent;
    $('#connection').classList.toggle('online',online);
    if(!dialog.open)return;
    const last=r.last_update,active=online&&!waiting&&r.supported&&!busy&&!restart;
    $('#app-build').textContent=r.build?'Build '+r.build:'App updates';
    $('#app-installed').textContent=version?'v'+version:'—';
    $('#app-latest').textContent=status==='checking'?'Checking…':latest?'v'+latest:'Not checked';
    $('#app-latest').classList.toggle('available',!!(available||suggested));
    const messages={
      idle:'Check the official LazyRig release for a newer Server ZIP.',
      current:'LazyRig Server is up to date.',
      checking:'Looking for the latest stable LazyRig Server release…',
      available:'Download and verify the app first. Your OpenVINO runtime and saved settings will stay in place.',
      downloading:'Downloading and verifying the Server ZIP…',
      staged:'Ready to install. Finish requests, imports and tool calls and unload models first. The server will restart.',
      installing:'Restarting LazyRig Server. This tab will reload when the new build is ready.'
    };
    let message=r.message||messages[status]||'Reading the installed version…';
    if(last&&status==='idle'&&r.supported)message=last.message;
    if(suggested&&r.supported)message='A newer Server release is available. Check for updates to verify it before downloading.';
    if(!online)message='Reconnect to the local server to check for updates.';
    if(restart)message=messages.installing;
    $('#app-result').textContent=notice||message;
    check.disabled=waiting||(!restart&&(busy||(online&&r.supported===false)))||(restart&&!notice);
    check.querySelector('span').textContent=restart?'Retry connection':!online?'Reconnect':r.version?'Check again':'Check for updates';
    check.classList.toggle('checking',status==='checking');
    apply.hidden=!confirmed&&(!available||!!restart);
    apply.disabled=confirmed?waiting:!active;
    apply.querySelector('span').textContent=confirmed?'Reload dashboard':status==='staged'?'Install and restart':'Download update';
    $('#app-cancel').textContent=apply.hidden||confirmed?'Done':'Cancel';
  }
  function report(message){
    notice=message;
    if(!dialog.open)UI.open(dialog);
  }
  function expired(){
    if(!restart||Date.now()<restart.until)return false;
    restart.manual=true;
    report('The restart could not be verified in time. Check the launcher window, then retry the connection.');
    return true;
  }
  async function checkRestart(){
    if(expired())return;
    const receipt=result.last_update;
    if(receipt?.check_id!==restart.id)return; // The old process may still respond.
    if(receipt.status==='failed'){
      restart=null;
      report(receipt.message||'Installation failed. Check the launcher window.');
      return;
    }
    const {version,build}=restart;
    if(receipt.status!=='installed'||receipt.version!==version||receipt.build!==build||
       result.installed!==version||result.build!==build)return;
    const health=await api('/api/health',undefined,3000);
    if(expired()||health.ok!==true||health.version!==version||health.build!==build)return;
    const manual=restart.manual;
    restart=null;
    if(manual){
      confirmed=true;
      report('The expected build is ready. Reload the dashboard to use it.');
    }else{
      // All dashboard assets, including the HTML, are served with no-store.
      location.reload();
    }
  }
  async function request(action){
    if(waiting)return;
    clearTimeout(timer);
    waiting=true;
    notice='';
    if(action==='update'){
      // Pin the verified ZIP identity before the connection can be closed.
      restart={id:result.check_id,version:result.version,build:result.target_build,until:Date.now()+restartTimeout};
    }
    paint();
    try{
      const data=action==='check'?{}:action?{check_id:result.check_id}:undefined;
      result=await api('/api/app/'+(action||'update'),data,restart?5000:10000);
      online=true;
      if(restart)await checkRestart();
    }catch(error){
      if(!error.status)online=false;
      if(action==='update'&&error.status)restart=null;
      if(restart)expired();
      else if(action||dialog.open)notice=error.message||'Unable to check the app update.';
    }finally{
      waiting=false;paint();
      if(restart&&!notice)timer=setTimeout(()=>request(),1000);
      else if(!restart&&['checking','downloading'].includes(result?.status))
        timer=setTimeout(()=>request(),online?600:3000);
    }
  }
  function status(up,release=null){
    const changed=online!==up||(up&&suggestion!==release);
    if(up)suggestion=release;
    online=up;
    if(changed||!started)paint();
    if(up&&!started){started=true;request();}
  }
  for(const button of buttons)button.onclick=()=>{
    UI.open(dialog);paint();
    if(!restart&&!confirmed)request();
  };
  check.onclick=()=>{
    if(restart){
      restart.until=Date.now()+restartTimeout;
      request();
    }else request(online?'check':undefined);
  };
  apply.onclick=()=>{
    if(confirmed)location.reload();
    else if(result?.status==='available')request('stage');
    else if(result?.status==='staged'&&result.target_build)request('update');
  };
  $('#dashboard-menu').onclick=()=>{
    $('#system-versions').textContent=$('#backend-version').textContent;
    UI.open($('#system-menu-dialog'));paint();
  };
  return {status};
})();
