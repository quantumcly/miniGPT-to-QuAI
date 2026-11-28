'use strict';
document.getElementById('login-form').addEventListener('submit',async event=>{
  event.preventDefault();
  const button=document.getElementById('login-submit'),error=document.getElementById('login-error');
  button.disabled=true;error.hidden=true;
  try{
    const response=await fetch('/api/login',{method:'POST',headers:{'Content-Type':'application/json','X-QuAI-Client':'local'},body:JSON.stringify({code:document.getElementById('access-code').value.trim()})});
    const result=await response.json();
    if(!response.ok)throw Error(result.error||'连接失败，请重试。');
    window.location.replace('/');
  }catch(exc){error.textContent=exc.message;error.hidden=false;button.disabled=false;}
});
