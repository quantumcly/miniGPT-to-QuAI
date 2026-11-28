'use strict';
const $ = id => document.getElementById(id);
const svg = name => `<svg aria-hidden="true"><use href="#i-${name}"/></svg>`;
const KEY = 'quai-local-studio-v1';
const newId=()=>typeof crypto.randomUUID==='function'?crypto.randomUUID():Array.from(crypto.getRandomValues(new Uint8Array(16)),x=>x.toString(16).padStart(2,'0')).join('');
async function copyReply(text){
  try{
    if(navigator.clipboard?.writeText)await navigator.clipboard.writeText(text);
    else {const area=document.createElement('textarea');area.value=text;area.setAttribute('aria-hidden','true');area.style.position='fixed';area.style.opacity='0';document.body.append(area);area.select();const copied=document.execCommand('copy');area.remove();if(!copied)throw Error('copy');}
    toast('已复制回答。');
  }catch{toast('复制失败，请直接选择文本。');}
}
let saved = {};
let previousKey=null;
try {
  let raw=localStorage.getItem(KEY);
  if(!raw){previousKey=Object.keys(localStorage).find(k=>k!==KEY&&k.endsWith('-local-studio-v1'));if(previousKey)raw=localStorage.getItem(previousKey);}
  saved=JSON.parse(raw||'{}');
} catch {}
let chats = Array.isArray(saved.chats) ? saved.chats : [];
let currentId = saved.currentId;
let settings = {...{format:'qa', context:true, decoding:'greedy', temperature:.7, max_tokens:256, anti_repeat:true}, ...saved.settings};
let ready = false, busy = false, requestId = null, shutDown = false, toastTimer;
function persist() {
  try { localStorage.setItem(KEY, JSON.stringify({chats, currentId, settings})); if(previousKey){localStorage.removeItem(previousKey);previousKey=null;} }
  catch { toast('浏览器存储已满；本次对话仍可导出。'); }
}
function current() { return chats.find(c => c.id === currentId); }
function toast(text) { $('toast').textContent = text; $('toast').hidden = false; clearTimeout(toastTimer); toastTimer = setTimeout(() => $('toast').hidden = true, 3500); }
function newChat() {
  if (busy) { toast('请先停止当前回答。'); return; }
  const empty = chats.find(c => !c.messages.length);
  if (empty) currentId = empty.id;
  else { const c = {id:newId(), title:'新对话', messages:[], created:Date.now()}; chats.unshift(c); currentId=c.id; }
  $('input').value=''; autoSize(); persist(); render(); closePanels(); $('input').focus();
}
function renderSessions() {
  const root=$('sessions'); root.replaceChildren();
  $('chat-count').textContent=chats.filter(c=>c.messages.length).length;
  for(const c of chats) {
    const row=document.createElement('div'); row.className='session'+(c.id===currentId?' active':'');
    const open=document.createElement('button'); open.innerHTML=svg('chat');
    const title=document.createElement('span'); title.className='session-title'; title.textContent=c.title; open.append(title); open.title=c.title;
    open.onclick=()=>{if(busy){toast('请先停止当前回答。');return;}currentId=c.id;persist();render();closePanels();};
    const del=document.createElement('button'); del.className='delete-session'; del.innerHTML=svg('close'); del.title='删除此对话'; del.setAttribute('aria-label','删除此对话');
    del.onclick=()=>{if(busy)return toast('请先停止当前回答。');if(!confirm('删除这段本地对话？'))return;chats=chats.filter(x=>x.id!==c.id);if(currentId===c.id)currentId=chats[0]?.id;if(!current())newChat();persist();render();};
    row.append(open,del);root.append(row);
  }
}
function addMessageNode(m, index) {
  const node=document.createElement('article'); node.className='message '+m.role;
  if(m.role==='assistant') {const h=document.createElement('div');h.className='assistant-heading';h.innerHTML='<img src="/icon.svg?v=quai" alt="">';h.append(document.createTextNode('QuAI'));node.append(h);}
  const body=document.createElement('div');body.className='message-text';body.textContent=m.content || (m.pending?'正在生成…':'（模型未输出文本）');
  if(m.error) body.classList.add('message-error');
  if(!m.content) body.classList.add('empty');
  node.append(body);
  if(m.role==='assistant'&&!m.pending) {
    const tools=document.createElement('div'); tools.className='message-tools';
    if(m.meta) {const stats=document.createElement('span');stats.className='response-stats'; const reason={eos:'自然结束',length:'达到长度上限',cancelled:'已停止',timeout:'超时停止',repetition:'检测到复读，已停止',turn_boundary:'已到回答边界'}[m.meta.reason]||''; stats.textContent=`${m.meta.tokens} tokens · ${m.meta.tokens_per_second} tok/s · ${m.meta.seconds}s${reason?' · '+reason:''}`;stats.title=m.meta.stop_detail||'';tools.append(stats);}
    const copy=document.createElement('button');copy.innerHTML=svg('copy');copy.append(document.createTextNode('复制'));copy.onclick=()=>copyReply(m.content);tools.append(copy);
    if(index===current().messages.length-1){const retry=document.createElement('button');retry.innerHTML=svg('refresh');retry.append(document.createTextNode('重试'));retry.onclick=()=>retryLast();tools.append(retry);}
    if(m.prompt){const details=document.createElement('details');const summary=document.createElement('summary');summary.textContent='查看实际提示词';const pre=document.createElement('pre');pre.textContent=m.prompt;details.append(summary,pre);tools.append(details);}
    node.append(tools);
  }
  $('messages').append(node);return {node,body};
}
function render(){renderSessions();const c=current();$('welcome').hidden=!!c?.messages.length;$('messages').replaceChildren();c?.messages.forEach(addMessageNode);updateControls();if(c?.messages.length)scrollBottom(true);else $('scroll-area').scrollTop=0;}
function scrollBottom(force=false){const s=$('scroll-area');if(force||s.scrollHeight-s.scrollTop-s.clientHeight<180)s.scrollTop=s.scrollHeight;}
function autoSize(){$('input').style.height='auto';$('input').style.height=Math.min($('input').scrollHeight,180)+'px';}
function updateControls(){
  const send=$('send');send.disabled=busy?false:!ready||!$('input').value.trim();send.classList.toggle('stopping',busy);send.innerHTML=busy?'<span class="stop-square"></span>':svg('arrow');send.setAttribute('aria-label',busy?'停止生成':'发送消息');send.title=busy?'停止生成':'发送消息';
  for(const id of ['format','decoding','temperature','max-tokens','context-toggle','new-chat','anti-repeat'])$(id).disabled=busy;
  $('context-toggle').disabled=busy||settings.format==='raw';$('context-toggle').setAttribute('aria-pressed',String(settings.context&&settings.format!=='raw'));
  $('context-toggle').lastElementChild.textContent=settings.format==='raw'?'仅续写当前输入':settings.context?'携带上下文':'仅当前问题';
  $('temp-section').hidden=settings.decoding!=='sample';
}
async function post(path,data){const response=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json','X-QuAI-Client':'local'},body:JSON.stringify(data)});if(!response.ok){const e=await response.json();throw Error(e.error||'请求失败');}return response;}
async function stop(){if(!requestId)return;try{await post('/api/cancel',{id:requestId});toast('正在停止生成…');}catch(e){toast(e.message);}}
async function retryLast(){if(busy)return;const c=current();if(c.messages.at(-1)?.role!=='assistant')return;c.messages.pop();await generate();}
async function submit(){if(busy)return stop();const text=$('input').value.trim();if(!text||!ready)return;const c=current();c.messages.push({role:'user',content:text});if(c.messages.length===1)c.title=text.slice(0,30);$('input').value='';autoSize();await generate();}
async function generate(){
  if(busy||!ready)return;
  const c=current();const promptMessages=c.messages.filter(m=>!m.error).map(({role,content})=>({role,content}));
  const answer={role:'assistant',content:'',pending:true};c.messages.push(answer);busy=true;requestId=newId();render();persist();
  let {body}={body:$('messages').lastElementChild.querySelector('.message-text')};let ended=false;
  try{
    const response=await post('/api/chat',{id:requestId,messages:promptMessages,...settings});
    const reader=response.body.getReader();const decoder=new TextDecoder();let buffer='';
    const accept=line=>{
      if(!line.trim())return;const event=JSON.parse(line);
      if(event.type==='start'){answer.prompt=event.prompt;answer.prompt_tokens=event.prompt_tokens;if(event.history_dropped)toast(`上下文较长，已省略最早 ${event.history_dropped} 轮。`);}
      if(event.type==='token'||event.type==='done'){
        const atBottom=$('scroll-area').scrollHeight-$('scroll-area').scrollTop-$('scroll-area').clientHeight<180;
        answer.content=event.text;body.textContent=event.text||'（模型未输出文本）';body.classList.toggle('empty',!event.text);if(atBottom)scrollBottom(true);
      }
      if(event.type==='done'){answer.meta=event;ended=true;}
      if(event.type==='error')throw Error(event.error);
    };
    while(true){const {value,done}=await reader.read();buffer+=decoder.decode(value||new Uint8Array(),{stream:!done});let split;while((split=buffer.indexOf('\n'))>=0){accept(buffer.slice(0,split));buffer=buffer.slice(split+1);}if(done)break;}
    if(buffer.trim())accept(buffer);if(!ended)throw Error('连接中断，回答可能不完整。');
  }catch(e){answer.error=true;answer.content=(answer.content?answer.content+'\n\n':'')+'[未完成] '+e.message;toast(e.message);}
  finally{answer.pending=false;busy=false;requestId=null;persist();render();$('input').focus();}
}
function closePanels(){$('settings').hidden=true;$('sidebar').classList.remove('open');$('shade').hidden=true;}
function syncSettings(){for(const [id,key] of [['format','format'],['decoding','decoding'],['temperature','temperature'],['max-tokens','max_tokens']])$(id).value=settings[key];$('anti-repeat').checked=settings.anti_repeat;$('temp-value').value=settings.temperature;$('max-value').value=settings.max_tokens+' tokens';updateControls();}
async function health(){
  if(shutDown)return;
  try{
    const response=await fetch('/api/health');if(response.status===401){window.location.reload();return;}const state=await response.json();ready=state.status==='ready';
    $('shutdown').hidden=state.can_shutdown===false;
    $('health').className='health '+(ready?'':state.status==='error'?'error':'loading');$('health').lastElementChild.textContent=ready?(state.can_shutdown===false?'局域网已连接':'本地已就绪'):state.status==='error'?'加载失败':'加载模型';
    $('device-locality').textContent=state.can_shutdown===false?'在局域网电脑上运行':'在你的电脑上运行';
    $('status-banner').hidden=ready;$('status-banner').textContent=state.detail;$('status-banner').classList.toggle('error',state.status==='error');
    $('device').textContent=state.device?.replace('NVIDIA GeForce ','')||'RTX 5060 · 加载中';
  }catch{ready=false;$('health').className='health error';$('health').lastElementChild.textContent='服务离线';$('status-banner').hidden=false;$('status-banner').textContent='本地服务未连接。请双击「启动 QuAI」后重试。';$('status-banner').classList.add('error');}
  updateControls();setTimeout(health,ready?15000:3000);
}
$('chat-form').addEventListener('submit',e=>{e.preventDefault();submit();});
$('input').addEventListener('input',()=>{autoSize();updateControls();});
$('input').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();submit();}});
$('new-chat').onclick=newChat;
$('format').onchange=e=>{settings.format=e.target.value;persist();updateControls();};
$('context-toggle').onclick=()=>{settings.context=!settings.context;persist();updateControls();};
$('anti-repeat').onchange=e=>{settings.anti_repeat=e.target.checked;persist();};
for(const [id,key]of [['decoding','decoding'],['temperature','temperature'],['max-tokens','max_tokens']])$(id).oninput=e=>{settings[key]=id==='decoding'?e.target.value:Number(e.target.value);persist();syncSettings();};
$('settings-button').onclick=()=>{$('settings').hidden=false;$('shade').hidden=false;};
$('close-settings').onclick=closePanels;$('shade').onclick=closePanels;
$('menu').onclick=()=>{$('sidebar').classList.add('open');$('shade').hidden=false;};
document.addEventListener('keydown',e=>{if(e.key==='Escape')closePanels();});
document.querySelectorAll('[data-prompt]').forEach(b=>b.onclick=()=>{settings.format=b.dataset.format;syncSettings();persist();$('input').value=b.dataset.prompt;autoSize();updateControls();$('input').focus();});
$('clear-history').onclick=()=>{if(busy)return toast('请先停止当前回答。');if(confirm('清空此浏览器中全部对话？此操作不能撤销。')){chats=[];currentId=null;newChat();}};
$('export').onclick=()=>{const c=current();if(!c?.messages.length)return toast('当前还没有可导出的对话。');const text='# '+c.title+'\n\nQuAI · Science SFT Step 164\n\n'+c.messages.map(m=>'## '+(m.role==='user'?'你':'QuAI')+'\n\n'+m.content+'\n').join('\n');const url=URL.createObjectURL(new Blob([text],{type:'text/markdown;charset=utf-8'}));const a=document.createElement('a');a.href=url;a.download='QuAI-'+new Date().toISOString().slice(0,10)+'.md';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
$('shutdown').onclick=async()=>{if(!confirm('关闭本地推理服务并释放显存？之后可以通过启动入口重新打开。'))return;try{await post('/api/shutdown',{});shutDown=true;ready=false;closePanels();$('health').className='health error';$('health').lastElementChild.textContent='服务已关闭';$('status-banner').hidden=false;$('status-banner').textContent='本地服务已关闭。双击启动入口可再次使用。';updateControls();toast('服务已关闭。');}catch(e){toast(e.message);}};
for(const c of chats)for(const m of c.messages)if(m.pending){m.pending=false;m.error=true;m.content=(m.content||'')+'\n[未完成] 上次页面在生成途中关闭。';}
if(!current())newChat();else render();if(previousKey)persist();syncSettings();health();
