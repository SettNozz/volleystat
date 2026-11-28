const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function page(query = '') {
  const source = fs.readFileSync('action_recognition/annotator/full_video_annotator.py', 'utf8');
  const script = source.match(/<script>([\s\S]*?)<\/script>/)[1];
  const elements = new Map();
  const callbacks = new Map();
  function element(id) {
    if (!elements.has(id)) elements.set(id, {id, style:{}, classList:{toggle(){}},
      innerHTML:'', textContent:'', disabled:false, clientWidth:960, clientHeight:540,
      videoWidth:1920, videoHeight:1080, duration:60, currentTime:0, paused:true,readyState:2,seeking:false,
      querySelectorAll(){return [];}, appendChild(){}, remove(){},
      load(){this.currentTime=0;}, pause(){this.paused=true;}, play(){this.paused=false;},
      addEventListener(name, callback){callbacks.set(name,callback);}});
    return elements.get(id);
  }
  const project = {videos:[{video_id:'one',name:'Set 1',fps:60,sha256:'a'},
                           {video_id:'two',name:'Set 2',fps:60,sha256:'b'}],
                   annotations:[],segments:[],event_presets:{serve:{label:'Serve'}}};
  const posts = [];
  const storage = new Map();
  const document = {getElementById:element,querySelectorAll(){return [];},addEventListener(){},createElement(){return element('new');}};
  const context = {document,console,URLSearchParams,location:{search:query},queueMicrotask,
    alert(message){throw Error(message);},window:{addEventListener(){}},history:{},
    localStorage:{getItem:key=>storage.get(key),setItem:(key,value)=>storage.set(key,value)},
    fetch:async (url, options) => {
      if (options?.method==='POST') {
        const body=JSON.parse(options.body);posts.push({url,body});
        return {ok:true,json:async()=>({ok:true,annotation:{...body,annotation_id:'human_'+posts.length}})};
      }
      return {ok:true,json:async()=>project};
    }};
  for (const match of source.matchAll(/id="([A-Za-z][A-Za-z0-9_]*)"/g)) {
    if (!(match[1] in context)) context[match[1]]=element(match[1]);
  }
  vm.createContext(context);vm.runInContext(script,context);
  return {context,elements,callbacks,project,posts,storage};
}

test('video changes block stale-frame labels and preserve source-specific bookmarks',async()=>{
  const ui=page();await new Promise(resolve=>setImmediate(resolve));
  vm.runInContext("setTeam('team_b');addEvent('serve')",ui.context);
  await new Promise(resolve=>setImmediate(resolve));assert.equal(ui.posts.length,0);
  ui.callbacks.get('loadedmetadata')();
  ui.callbacks.get('loadeddata')();
  ui.elements.get('video').currentTime=12;
  await vm.runInContext("setTeam('team_b');addEvent('serve')",ui.context);
  assert.equal(ui.posts.length,1);assert.equal(ui.posts[0].body.video_id,'one');
  assert.match(ui.elements.get('history').innerHTML,/Serve/);
  vm.runInContext("changeVideo('two');setTeam('team_b');addEvent('serve')",ui.context);
  await new Promise(resolve=>setImmediate(resolve));assert.equal(ui.posts.length,1);
  assert.equal(ui.storage.get('volleystat.full-video.position.one.a'),'12');
  ui.callbacks.get('loadedmetadata')();
  ui.callbacks.get('loadeddata')();
  vm.runInContext("changeVideo('one')",ui.context);ui.callbacks.get('loadedmetadata')();
  assert.equal(ui.elements.get('video').currentTime,12);
});

test('a ball-context URL selects the requested video and native frame without labeling',async()=>{
  const ui=page('?video=two&frame=900');await new Promise(resolve=>setImmediate(resolve));
  assert.equal(ui.elements.get('videoSelect').value,'two');
  ui.callbacks.get('loadedmetadata')();
  assert.equal(ui.elements.get('video').currentTime,15);
  assert.equal(ui.posts.length,0);assert.equal(ui.project.annotations.length,0);
});

test('contacts remain blocked until a seek displays its target frame',async()=>{
  const ui=page();await new Promise(resolve=>setImmediate(resolve));
  ui.callbacks.get('loadedmetadata')();
  await vm.runInContext("setTeam('team_b');addEvent('serve')",ui.context);
  assert.equal(ui.posts.length,0);
  ui.callbacks.get('loadeddata')();
  await vm.runInContext("addEvent('serve')",ui.context);assert.equal(ui.posts.length,1);
  ui.elements.get('video').seeking=true;ui.callbacks.get('seeking')();
  await vm.runInContext("addEvent('serve')",ui.context);assert.equal(ui.posts.length,1);
  ui.elements.get('video').seeking=false;ui.callbacks.get('seeked')();
  await vm.runInContext("addEvent('serve')",ui.context);assert.equal(ui.posts.length,2);
});
