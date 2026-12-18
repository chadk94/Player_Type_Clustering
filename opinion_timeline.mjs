// X Publish's public List. The widget runs in an opaque origin with no access
// to the app, its browser storage, the editor, or the private account list.
export const OP_LIST_ID='2133725785760383431';
export const OP_LIST_URL='https://x.com/i/lists/'+OP_LIST_ID;

function publicListDocument() {
    return `<!doctype html><html lang="en"><head>
      <meta charset="utf-8"><meta name="referrer" content="no-referrer">
      <meta name="twitter:dnt" content="on">
      <style>body{margin:0}</style>
      </head><body>
      <a class="twitter-timeline" data-height="560" data-dnt="true"
         href="https://x.com/kalil508/lists/${OP_LIST_ID}?ref_src=twsrc%5Etfw">NBA Prop Opinions</a>
      <script>
        // A loaded script or a zero-height frame is not a rendered timeline.
        // Only report layout readiness. Never read posts or the frame document.
        const check=setInterval(()=>{
          const widget=document.querySelector('iframe.twitter-timeline,iframe[title="Twitter Timeline"]');
          if(widget && widget.offsetHeight>40 && getComputedStyle(widget).visibility==='visible'){
            clearInterval(check);
            parent.postMessage('op-list-ready','*');
          }
        },200);
      </script>
      <script async src="https://platform.x.com/widgets.js" charset="utf-8"
              onerror="parent.postMessage('op-list-error','*')"></script>
    </body></html>`;
}

export function mountOpinionList(q,browser) {
    const slot=q('#x-slot'), status=q('#x-status'), retry=q('#x-retry');
    q('#x-list').href=OP_LIST_URL;
    let frame, timer;
    function clear() {
        browser.clearTimeout(timer);
        browser.removeEventListener('message',receive);
        frame=null;
        slot.classList.remove('ready');
        slot.replaceChildren();
    }
    function unavailable() {
        clear();
        status.textContent='X couldn’t display posts here. View the List in a new tab or retry.';
        retry.textContent='Retry';
        retry.hidden=false;
    }
    function receive(event) {
        if(!frame || event.origin!=='null' || event.source!==frame.contentWindow) return;
        if(event.data==='op-list-error') return unavailable();
        if(event.data!=='op-list-ready') return;
        browser.clearTimeout(timer);
        browser.removeEventListener('message',receive);
        slot.classList.add('ready');
        status.textContent='';
        retry.textContent='Refresh';
        retry.hidden=false;
    }
    function load() {
        clear();
        status.textContent='Loading posts from X…';
        retry.hidden=true;
        frame=slot.ownerDocument.createElement('iframe');
        frame.title='NBA Prop Opinions on X';
        frame.height='560';
        frame.referrerPolicy='no-referrer';
        frame.setAttribute('sandbox','allow-scripts allow-popups allow-popups-to-escape-sandbox');
        frame.srcdoc=publicListDocument();
        browser.addEventListener('message',receive);
        timer=browser.setTimeout(unavailable,10000);
        slot.replaceChildren(frame);
    }
    retry.onclick=load;
    load();
    return ()=>{retry.onclick=null;clear();};
}
