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
  const streamDownload=({source,node_id})=>{
    if(!root.dataset.streamUrl || !source?.revision || !node_id)
      throw Error('Stream download is unavailable without an exact source node');
    const url=new URL(root.dataset.streamUrl, document.baseURI);
    url.searchParams.set('node_id',node_id);
    url.searchParams.set('revision',source.revision);
    if(url.origin !== window.location.origin) throw Error('Refusing a non-local hierarchy download URL');
    const a=document.createElement('a');a.href=url.href;a.download='xml-linked-subtree.json';a.click();
  };
  import(root.dataset.sharedViewerUrl).then(async shared=>{
    const viewer=shared.mountLinkedDataMatrixViewer(root,{request,publish,streamDownload});
    await viewer.open();
  }).catch(error=>{const p=document.createElement('p');p.setAttribute('role','alert');
    p.textContent=error.message||String(error);root.replaceChildren(p);});
})();
