// Offline smoke tests for the panel controls with real rows.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const raw=fs.readFileSync(process.argv[2],'utf8');
const blocks=[...raw.matchAll(/<script type="application\/json" data-viz-chart>(.*?)<\/script>/gs)].map(v=>({textContent:v[1]}));
const cases=raw.match(/<script type="application\/json" data-trials>(.*?)<\/script>/s)[1];
const code=raw.match(/<script type="module">([\s\S]*?)<\/script>/)[1].replace(/import [^;]+;/,'');
function make(){return {textContent:'',kids:[],events:{},add(t){this.kids.push(t)},append(t){this.kids.push(t)},replaceChildren(...t){this.kids=t},setAttribute(k,v){this[k]=v},addEventListener(k,v){this.events[k]=v}}}
const els={},buttons=[make(),make()],win=make();
for(const key of ['summary','select','report','body','end','ball','contact','robot','final','extra','viz-container','trials']){
  assert(raw.includes('data-'+key));
  els['[data-'+key+']']=make();
}
els['[data-trials]'].textContent=cases;
const get=k=>els['[data-'+k+']'];
let chart,stored;
win.openai={setWidgetState(obj){stored=obj;return Promise.resolve()}};
const document={createElement:()=>make(),getElementById(id){assert(raw.includes('id="'+id+'"'));return {querySelector:k=>els[k],querySelectorAll:s=>s==='[data-viz-chart]'?blocks:buttons}}};
const trials=JSON.parse(cases);
vm.runInNewContext(code,{document,window:win,Option:function(text,value){return{text,value}},mountChart:(el,cfg)=>{assert(el===get('viz-container'));chart={config:cfg};return chart}});
assert.equal(get('select').kids.length,100);
assert.equal(get('body').kids.length,trials.filter(q=>q.outcome!=='limit').length);
assert.equal(chart.config.rows.reduce((a,r)=>a+r[1],0),100);
assert(get('end').textContent.includes('№ 23 '));
assert(!stored);
buttons[1].events.click();
assert.equal(chart.config.id,'pong-survival');
for(const [x,c] of chart.config.rows){
 const target=Number(x.replaceAll(' ',''));
 assert.equal(c,trials.filter(q=>q.bounces>=target).length);
}
for(const r of trials){
 get('select').value=r.id.toString();
 get('select').events.change();
 assert(get('end').textContent.includes('№ '+r.id+' '));
 assert.equal(stored.modelContent.series,r.id);
 assert.equal(stored.modelContent.view,1);
}
buttons[0].events.click();
assert.equal(chart.config.id,'pong-counts');
win.events['openai:set_globals']({detail:{globals:{widgetState:{modelContent:{test:'ping100-v1',view:1,series:46}}}}});
assert(get('end').textContent.includes('№ 46 ') && chart.config.id==='pong-survival');
console.log('Verified all 100 series, both views, bins, thresholds and persisted selection.');
