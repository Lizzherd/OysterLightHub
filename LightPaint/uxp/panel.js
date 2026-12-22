'use strict';
// Only display the companion server. No message bridge or access to local files.
const panel=document.getElementById('panel');
const offline=document.getElementById('offline');
function load(){
  offline.style.display='none';
  panel.style.display='flex';
  panel.setAttribute('src','http://127.0.0.1:18464/?panel=1&retry='+Date.now());
}
panel.addEventListener('loaderror',()=>{
  panel.style.display='none';offline.style.display='block';
});
document.getElementById('retry').addEventListener('click',load);
load();
