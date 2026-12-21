/** HDM-10: the ML_Lab owner supplies authorized, local-only XML relation reads. */
(() => {
  const root=document.getElementById('hdm-linked-collection');
  if(!root)return;
  const url=root.dataset.hierarchyUrl;
  const request=async payload=>{
    const response=await fetch(url,{method:'POST',cache:'no-store',
      headers:{Accept:'application/json','Content-Type':'application/json'},body:JSON.stringify(payload)});
    const result=await response.json();
    if(!response.ok)throw Error(result.error||`Hierarchy operation failed (${response.status})`);
    return result;
  };
  const publish=async body=>{
    if(!root.dataset.publishUrl)throw Error('Project publication endpoint is unavailable');
    const response=await fetch(root.dataset.publishUrl,{method:'POST',cache:'no-store',
      headers:{Accept:'application/json','Content-Type':'application/json'},body:JSON.stringify(body)});
    const result=await response.json();
    if(!response.ok)throw Error(result.error||`Publication failed (${response.status})`);
    return result;
  };
  import(root.dataset.sharedViewerUrl).then(async shared=>{
    const viewer=shared.mountLinkedDataMatrixViewer(root,{request,publish});
    await viewer.open();
  }).catch(error=>{const p=document.createElement('p');p.setAttribute('role','alert');
    p.textContent=error.message||String(error);root.replaceChildren(p);});
})();
