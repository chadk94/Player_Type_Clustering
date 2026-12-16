// A separate Streamlit fragment keeps price checks and sends independent of hovers.
export default function({data,parentElement,setStateValue}) {
    const ui=parentElement.previewUI ??= {};
    if(ui.revision!==data.revision) {
        ui.revision=data.revision;
        ui.cache=new Map();
        ui.waiting=null;
    }
    const reply=data.reply;
    if(ui.waiting && reply?.nonce===ui.waiting.nonce) {
        const pending=ui.waiting;
        ui.waiting=null;
        ui.cache.set(pending.key,{at:Date.now(),cards:reply.cards,issue:reply.issue});
        pending.show(reply.cards,reply.issue);
    }
    function request({detail:{event,game,day,book,show}}) {
        const key=JSON.stringify([event,game,day,book]);
        const cached=ui.cache.get(key);
        if(cached && Date.now()-cached.at<(Object.keys(cached.cards).length?60000:5000)) {
            show(cached.cards,cached.issue);
            return;
        }
        if(ui.waiting?.key===key && Date.now()-ui.waiting.at<8000) {
            ui.waiting.show=show;
            return;
        }
        const nonce=crypto.randomUUID();
        ui.waiting={key,nonce,at:Date.now(),show};
        setStateValue('query',{event,game,day,book,nonce,revision:data.revision});
    }
    window.addEventListener('nba-props:preview-game',request);
    return ()=>window.removeEventListener('nba-props:preview-game',request);
}
