const $=id=>document.getElementById(id);
let history=[], busy=false, recorder=null, stream=null, chunks=[], timer=null, recording=false;
function add(role,text,result=null){
  const a=document.createElement('article'); a.className=role+(result?.emergency?' urgent':'');
  const title=document.createElement('b'); title.textContent=role==='user'?'You':'MediVision'; a.append(title);
  const p=document.createElement('p'); p.textContent=text; a.append(p);
  if(result){
    if(result.sources?.length){const r=document.createElement('div');r.className='refs';r.textContent='Retrieved references (not clinical validation):';for(const s of result.sources){const link=document.createElement('a');link.href=s.url;link.target='_blank';link.rel='noopener noreferrer';link.textContent=s.title;r.append(link);}a.append(r);}
    const n=document.createElement('p');n.className='hint';n.textContent=result.disclaimer;a.append(n);
    const b=document.createElement('button');b.className='listen';b.textContent='Listen';b.type='button';b.onclick=()=>speak(text+' '+result.disclaimer);a.append(b);
  }
  $('chat').append(a);$('chat').scrollTop=$('chat').scrollHeight;return a;
}
function speak(text){
  if(!('speechSynthesis' in window)){ $('status').textContent='Speech playback unsupported.';return; }
  const synth=window.speechSynthesis;const lang=/[\u0900-\u097f]/.test(text)?'hi':'en';const voices=synth.getVoices().filter(v=>v.localService&&v.lang.toLowerCase().startsWith(lang));
  if(!voices.length){$('status').textContent='No matching local speech voice. Install one in Windows settings.';return;}
  synth.cancel();const u=new SpeechSynthesisUtterance(text);u.voice=voices[0];u.lang=voices[0].lang;synth.speak(u);
}
if('speechSynthesis' in window) window.speechSynthesis.getVoices();
function setBusy(v){busy=v;$('send').disabled=v||recording;$('record').disabled=v;$('clear').disabled=v||recording;}
async function request(url,body){const res=await fetch(url,{method:'POST',body});const data=await res.json();if(!res.ok)throw Error(typeof data.detail==='string'?data.detail:'Request failed. Check your input.');return data;}
$('form').onsubmit=async e=>{e.preventDefault();if(busy||recording)return;const text=$('message').value.trim(),image=$('image').files[0];if(!text){$('status').textContent='Enter a question first.';return;}const body=new FormData();body.append('message',text);body.append('history',JSON.stringify(history.slice(-8)));if(image)body.append('image',image);setBusy(true);$('status').textContent='Running local inference…';try{const result=await request('/api/chat',body);add('user',text+(image?' [image attached]':''));add('assistant',result.answer,result);history.push({role:'user',content:text},{role:'assistant',content:result.answer.slice(0,6000)});history=history.slice(-8);$('message').value='';$('image').value='';$('status').textContent='';}catch(err){$('status').textContent=err.message;}finally{setBusy(false);}};
$('record').onclick=async()=>{
 if(recording){recorder.stop();return;}
 if(busy)return;setBusy(true);try{if(!navigator.mediaDevices?.getUserMedia||!window.MediaRecorder)throw Error('Microphone recording unsupported in this browser.');stream=await navigator.mediaDevices.getUserMedia({audio:true});chunks=[];recorder=new MediaRecorder(stream);recorder.ondataavailable=e=>{if(e.data.size)chunks.push(e.data);};recorder.onstop=async()=>{clearTimeout(timer);stream.getTracks().forEach(t=>t.stop());recording=false;$('record').textContent='Record voice';setBusy(true);$('voiceStatus').textContent='Transcribing locally (first run may download the model)…';try{const blob=new Blob(chunks,{type:recorder.mimeType});const fd=new FormData();fd.append('audio',blob,'recording');fd.append('language',$('lang').value);const data=await request('/api/transcribe',fd);$('message').value=data.text.slice(0,4000);$('voiceStatus').textContent='Review the transcript and press Send.';}catch(e){$('voiceStatus').textContent=e.message;}finally{chunks=[];setBusy(false);}};recorder.start();recording=true;setBusy(false);$('record').textContent='Stop recording';$('voiceStatus').textContent='Recording…';timer=setTimeout(()=>{if(recorder.state==='recording')recorder.stop();},110000);}catch(e){if(stream)stream.getTracks().forEach(t=>t.stop());recording=false;setBusy(false);$('voiceStatus').textContent=e.message;}
};
$('clear').onclick=()=>{if(busy||recording)return;history=[];$('chat').replaceChildren();$('message').value='';$('image').value='';$('status').textContent='Session cleared.';$('voiceStatus').textContent='Review the transcription before sending.';if('speechSynthesis' in window)window.speechSynthesis.cancel();};
