const $ = (id) => document.getElementById(id);
const escapeHtml = (value) => String(value ?? '').replace(/[&<>"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const percent = (value, digits = 1) => Number.isFinite(value) ? `${(value * 100).toFixed(digits)}%` : '—';
const decimal = (value, digits = 1) => Number.isFinite(value) ? value.toFixed(digits) : '—';
const actions = {cruise: '保持巡航', slow: '减速观察', brake: '立即制动'};
const labels = {safe: '低风险', caution: '需谨慎', danger: '高风险'};
const methods = {
  rules: {title: '确定性规则推理', sub: '正向演绎 · 议程索引', kind: 'RULE-BASED', icon: '⌘'},
  bayes: {title: '贝叶斯网络', sub: '训练参数 · 后验推断', kind: 'BAYESIAN', icon: 'ℙ'},
  ds: {title: 'D-S 证据融合', sub: '可靠度折扣 · 冲突修正', kind: 'EVIDENCE THEORY', icon: '⋈'},
  hybrid: {title: '混合推理模型', sub: '规则门控 · 风险融合', kind: 'HYBRID MODEL', icon: '✧'}
};
const algorithmNames = {rule:'确定性规则', bayes_manual:'贝叶斯·专家参数', bayes_learned:'贝叶斯·学习参数', ds:'D-S·经典合成',ds_discounted:'D-S·冲突修正',hybrid:'混合推理'};
const algorithmColors = {rule:'#7baafa',bayes_manual:'#9474c9',bayes_learned:'#bba4ff',ds:'#ac8155',ds_discounted:'#f5bc78',hybrid:'#6eebc7'};
const presets = {
  cruise:{speed:50,distance:85,lead_speed:45,road:'dry',visibility:'clear',signal:'green',pedestrian:false,camera_risk:0.12,radar_risk:0.10,reliability:0.90},
  rain:{speed:65,distance:34,lead_speed:35,road:'wet',visibility:'rain',signal:'green',pedestrian:false,camera_risk:0.63,radar_risk:0.70,reliability:0.78},
  pedestrian:{speed:40,distance:20,lead_speed:0,road:'dry',visibility:'clear',signal:'green',pedestrian:true,camera_risk:0.93,radar_risk:0.84,reliability:0.94},
  red:{speed:45,distance:32,lead_speed:0,road:'dry',visibility:'clear',signal:'red',pedestrian:false,camera_risk:0.85,radar_risk:0.82,reliability:0.95},
  conflict:{speed:55,distance:48,lead_speed:40,road:'wet',visibility:'fog',signal:'green',pedestrian:false,camera_risk:0.92,radar_risk:0.12,reliability:0.55}
};
let state = {scene:{...presets.cruise},result:null,model:null,experiments:null,api:false,view:'lab',playing:true,sensors:true,animationTime:0};
let browserInfer = null, requestId = 0, debounceTimer, toastTimer;

function toast(message) { $('toast').textContent=message; $('toast').classList.add('show');clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').classList.remove('show'),3000); }
function setView(view) {
  if (!['lab','compare','experiments','theory'].includes(view)) view='lab';
  state.view=view;document.querySelectorAll('.view').forEach(el=>el.classList.toggle('active',el.id===`view-${view}`));
  document.querySelectorAll('.nav-item').forEach(el=>{const active=el.dataset.view===view;el.classList.toggle('active',active);el.setAttribute('aria-current',active?'page':'false');});
  $('breadcrumb-current').textContent={lab:'场景实验室',compare:'算法对比',experiments:'批量实验',theory:'模型原理'}[view];
  history.replaceState(null,'',`#${view}`);window.scrollTo({top:0,behavior:'instant'});if(view==='lab')resizeCanvas();
}
document.querySelectorAll('[data-view]').forEach(el=>el.addEventListener('click',()=>setView(el.dataset.view)));
document.querySelectorAll('[data-go]').forEach(el=>el.addEventListener('click',()=>setView(el.dataset.go)));
$('help-button').addEventListener('click',()=>setView('theory'));
window.addEventListener('hashchange',()=>setView(location.hash.slice(1)));

function syncControls() {
  for(const [key,value] of Object.entries(state.scene)) { const el=$(key);if(!el)continue; if(el.type==='checkbox')el.checked=value;else el.value=value; }
  updateControlLabels();
}
function updateControlLabels() {
  ['speed','distance','camera_risk','radar_risk','reliability'].forEach(key=>{
    const el=$(key),value=Number(el.value),out=$(`${key}-value`);
    out.innerHTML=key==='speed'?`${value} <span>km/h</span>`:key==='distance'?`${value} <span>m</span>`:value.toFixed(2);
    const fill=(value-Number(el.min))/(Number(el.max)-Number(el.min))*100;
    el.style.background=`linear-gradient(to right, var(--mint) ${fill}%, #2e3a49 ${fill}%)`;
  });
}
$('scene-form').addEventListener('submit',event=>event.preventDefault());
$('scene-form').addEventListener('input',event=>{
  const el=event.target;if(!el.name)return;
  if(el.type==='number' && el.value==='')return;
  let value=el.type==='checkbox'?el.checked:['range','number'].includes(el.type)?Number(el.value):el.value;
  if(el.type==='number')value=Math.max(Number(el.min),Math.min(Number(el.max),value));
  state.scene[el.name]=value;updateControlLabels();document.querySelectorAll('.preset').forEach(e=>e.classList.remove('active'));
  clearTimeout(debounceTimer);debounceTimer=setTimeout(runInference,70);drawScene();
});
$('scene-form').addEventListener('change',event=>{if(event.target.type==='number'){event.target.value=state.scene[event.target.name];}});
function applyPreset(name) {
  state.scene={...presets[name]};syncControls();document.querySelectorAll('.preset').forEach(el=>el.classList.toggle('active',el.dataset.preset===name));runInference();
}
document.querySelectorAll('[data-preset]').forEach(el=>el.addEventListener('click',()=>applyPreset(el.dataset.preset)));
$('reset-scene').addEventListener('click',()=>{applyPreset('cruise');toast('已重置为晴天巡航场景');});

async function runInference() {
  if(!browserInfer&&!state.api)return;
  const id=++requestId,scene={...state.scene};
  try {
    let result;
    if(state.api){
      const response=await fetch('/api/infer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(scene)});
      if(!response.ok)throw new Error(`推理请求失败（${response.status}）`);
      result=await response.json();
    } else result=browserInfer(scene,state.model);
    if(id!==requestId)return;
    if(!result.methods)throw new Error('推理结果格式不完整');
    state.result=result;renderInference();drawScene();
  }catch(error){
    if(id!==requestId)return;
    $('scene-update').textContent='推理失败，请检查运行环境';toast(error.message);
  }
}
function traceHtml(result){return `<ol class="trace-list">${(result.trace||[]).map(line=>`<li>${escapeHtml(typeof line==='string'?line:JSON.stringify(line))}</li>`).join('')}</ol>`;}
function renderInference(){
  const result=state.result,features=result.features||{},hybrid=result.methods.hybrid;
  $('visual-speed').innerHTML=`${state.scene.speed}<small> km/h</small>`;
  $('visual-distance').innerHTML=`${state.scene.distance}<small> m</small>`;
  $('visual-decision').textContent=actions[hybrid.action]||hybrid.action;
  $('visual-decision').style.color={safe:'var(--mint)',caution:'var(--orange)',danger:'var(--red)'}[hybrid.label]||'var(--mint)';
  $('scene-weather').textContent=`${{clear:'晴朗',rain:'雨天',fog:'雾天'}[state.scene.visibility]} · ${{dry:'干燥路面',wet:'湿滑路面',ice:'结冰路面'}[state.scene.road]}`;
  $('metric-ttc').innerHTML=features.ttc===null||!Number.isFinite(features.ttc)?'∞<small>s</small>':`${decimal(features.ttc)}<small>s</small>`;
  $('ttc-description').textContent=features.ttc===null?'当前无正向接近速度':'距离 ÷ 相对接近速度';
  $('metric-stop').innerHTML=`${decimal(features.stopping_distance)}<small>m</small>`;
  $('metric-margin').innerHTML=`${decimal(features.stopping_margin)}<small>m</small>`;
  $('metric-margin').style.color=features.stopping_margin<0?'var(--red)':'var(--mint)';
  $('margin-description').textContent=features.stopping_margin<0?'余量不足 · 需要关注':'车距 − 预计停车距离';
  $('scene-update').textContent=state.api?'Python 引擎 · 已更新':'浏览器镜像 · 已更新';
  const openKeys=new Set([...document.querySelectorAll('.decision-card details[open]')].map(el=>el.dataset.key));
  $('decision-grid').innerHTML=Object.entries(methods).map(([key,meta])=>{
    const r=result.methods[key];if(!r)return '';
    return `<article class="panel decision-card ${key}"><div class="decision-head"><span class="algorithm-icon">${meta.icon}</span><span class="algorithm-kind">${meta.kind}</span></div><h3>${meta.title}</h3><p class="decision-subtitle">${meta.sub}</p><div class="decision-action"><strong class="action-label ${r.label}">${actions[r.action]||escapeHtml(r.action)}</strong><span class="risk-pill ${r.label}">${labels[r.label]||escapeHtml(r.label)}</span></div><div class="probability-line"><span>综合风险评分</span><strong>${percent(r.risk,0)}</strong></div><div class="risk-track"><div class="risk-fill ${r.label}" style="width:${Math.min(100,Math.max(0,r.risk*100))}%"></div></div><details data-key="${key}" ${openKeys.has(key)?'open':''}><summary>查看推理路径 <span>${r.trace?.length||0} 步</span></summary>${traceHtml(r)}</details></article>`;
  }).join('');
  $('comparison-context').innerHTML=`<span>当前场景</span><span>自车<strong>${state.scene.speed} km/h</strong></span><span>目标距离<strong>${state.scene.distance} m</strong></span><span>交通信号<strong>${{green:'绿灯',yellow:'黄灯',red:'红灯'}[state.scene.signal]}</strong></span><span>证据可靠度<strong>${percent(state.scene.reliability,0)}</strong></span><span>行人横穿<strong>${state.scene.pedestrian?'是':'否'}</strong></span>`;
  $('comparison-grid').innerHTML=Object.entries(methods).map(([key,meta])=>{
    const r=result.methods[key];if(!r)return '';
    return `<article class="panel comparison-card ${key}"><span class="algorithm-icon">${meta.icon}</span><h2>${meta.title}</h2><div class="decision-subtitle">${meta.sub}</div><strong class="action-label ${r.label}">${actions[r.action]||escapeHtml(r.action)}</strong><span class="risk-pill ${r.label}">判定 ${labels[r.label]} · 支持度 ${percent(r.confidence)}</span><div class="distribution">${['safe','caution','danger'].map(label=>`<div class="distribution-row"><span>${{safe:'安全',caution:'谨慎',danger:'危险'}[label]}</span><div><i style="width:${(r.probabilities?.[label]??0)*100}%"></i></div><strong>${percent(r.probabilities?.[label],0)}</strong></div>`).join('')}</div><div class="muted">${key==='rules'?'规则结论采用 one-hot 表示':'模型分布；未校准为事故概率'}</div><h4>完整推理路径</h4>${traceHtml(r)}</article>`;
  }).join('');
}

function download(content,name,type='application/json'){
  const blob=new Blob([content],{type}),url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
$('export-scenario').addEventListener('click',()=>{
  if(!state.result)return toast('推理尚未完成');
  download(JSON.stringify({exported_at:new Date().toISOString(),engine:state.api?'python':'browser',...state.result},null,2),'DriveLab-场景推理.json');toast('已导出场景参数与完整推理路径');
});
$('export-experiments').addEventListener('click',()=>{
  if(!state.experiments)return toast('暂无实验结果可导出');
  const d=state.experiments,headers=['section','algorithm','name','noise','parameter','parameter_value','n','accuracy','accuracy_std','macro_f1','dangerous_miss_rate','false_brake_rate','latency_ms'];
  const rows=[...d.summary.map(r=>({section:'summary',noise:d.meta.noise,...r})),...(d.noise_curve||[]).map(r=>({section:'noise_curve',...r})),...(d.sensitivity||[]).map(r=>({section:'sensitivity',parameter_value:r.value,...r}))];
  const quote=v=>`"${String(v??'').replaceAll('"','""')}"`;
  download('\uFEFF'+[headers.join(','),...rows.map(row=>headers.map(h=>quote(row[h])).join(','))].join('\r\n'),'DriveLab-实验结果.csv','text/csv;charset=utf-8');toast('已导出实际实验数据');
});

function chartSvg(rows,xKey,{xLabel='噪声强度',filter=null}={}){
  rows=rows.filter(r=>Number.isFinite(r.accuracy)&&Number.isFinite(r[xKey])&&(!filter||filter.includes(r.algorithm)));
  if(!rows.length)return '<div class="empty-state">暂无可绘制数据</div>';
  const keys=[...new Set(rows.map(r=>r.algorithm))],xs=[...new Set(rows.map(r=>r[xKey]))].sort((a,b)=>a-b);
  const width=620,height=270,left=46,right=17,top=18,bottom=42,plotW=width-left-right,plotH=height-top-bottom;
  const minX=xs[0],maxX=xs.at(-1),minY=Math.max(0,Math.floor((Math.min(...rows.map(r=>r.accuracy))-.06)*10)/10);
  const px=x=>left+(x-minX)/(maxX-minX||1)*plotW,py=y=>top+(1-y)/(1-minY)*plotH;
  let svg=`<svg viewBox="0 0 ${width} ${height}" class="chart-svg" role="img" aria-label="${escapeHtml(xLabel)}与准确率折线图"><text x="${left}" y="10" fill="#8096ad" font-size="9">准确率</text>`;
  for(let i=0;i<=4;i++){const y=minY+(1-minY)*i/4,yp=py(y);svg+=`<line x1="${left}" x2="${width-right}" y1="${yp}" y2="${yp}" stroke="#273747" stroke-dasharray="3 5"/><text x="${left-10}" y="${yp+3}" fill="#698099" font-size="9" text-anchor="end">${Math.round(y*100)}%</text>`;}
  xs.forEach(x=>svg+=`<text x="${px(x)}" y="${height-23}" fill="#6e859d" font-size="9" text-anchor="middle">${x.toFixed(2)}</text>`);
  svg+=`<text x="${left+plotW/2}" y="${height-3}" fill="#6e859d" font-size="9" text-anchor="middle">${escapeHtml(xLabel)}</text>`;
  keys.forEach(key=>{const points=rows.filter(r=>r.algorithm===key).sort((a,b)=>a[xKey]-b[xKey]),color=algorithmColors[key]||'#9caabe';svg+=`<path d="${points.map((p,i)=>`${i?'L':'M'}${px(p[xKey])},${py(p.accuracy)}`).join(' ')}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round" ${key.includes('manual')||key==='ds'?'stroke-dasharray="4 4"':''}/>`;points.forEach(p=>svg+=`<circle cx="${px(p[xKey])}" cy="${py(p.accuracy)}" r="3" fill="${color}" stroke="#121c28" stroke-width="1.5"><title>${escapeHtml(algorithmNames[key]||key)} · ${xLabel} ${p[xKey]} · ${percent(p.accuracy)} ± ${percent(p.accuracy_std)}</title></circle>`);});
  return svg+'</svg>'+`<div class="chart-legend">${keys.map(k=>`<span><i style="background:${algorithmColors[k]}"></i>${algorithmNames[k]||escapeHtml(k)}</span>`).join('')}</div>`;
}
function renderExperiments(){
  const d=state.experiments;if(!d||!Array.isArray(d.summary))return;
  const meta=d.meta||{},best=[...d.summary].sort((a,b)=>b.accuracy-a.accuracy)[0],opt=(d.rule_optimization||[]).at(-1);
  const variance=meta.replicates?`${meta.replicates} 组独立随机种子`:'单次实验';
  let html=`<div class="experiment-stats"><div class="panel experiment-stat"><span>每组测试样本</span><strong>${Number(meta.n_test||0).toLocaleString()}</strong><small>${variance} · 合成数据</small></div><div class="panel experiment-stat"><span>最高测试准确率</span><strong style="color:var(--mint)">${percent(best.accuracy)}</strong><small>${escapeHtml(best.name||algorithmNames[best.algorithm])} · 本次条件</small></div><div class="panel experiment-stat"><span>观测噪声 σ</span><strong>${decimal(meta.noise,2)}</strong><small>结果仅适用于当前生成分布</small></div><div class="panel experiment-stat"><span>评估算法 / 变体</span><strong>${d.summary.length}<small> METHODS</small></strong><small>基础方法 + 优化 + 混合</small></div></div>`;
  html+=`<div class="experiment-charts"><div class="panel"><div class="panel-heading"><h2>噪声鲁棒性</h2><span class="muted">测试集 · 多种子均值</span></div><div class="chart-wrap">${chartSvg(d.noise_curve||[],'noise')}</div></div><div class="panel"><div class="panel-heading"><h2>规则推理效率优化</h2><span class="pill">AGENDA INDEX</span></div><div class="optimization-body">${opt?`<div class="muted">加入 ${opt.clutter_rules} 条无关规则 · 平均规则检查次数</div><div class="optimization-pair"><div><span>全量扫描</span><strong>${decimal(opt.naive_rule_checks,0)}</strong></div><div><span>议程索引</span><strong>${decimal(opt.agenda_rule_checks,0)}</strong></div></div><p>检查次数减少 <strong class="mint">${percent(opt.check_reduction)}</strong>；实测速度比 <strong class="mint">${decimal(opt.speedup,2)}×</strong>。<br>${opt.equivalent?'两种实现的推导结果一致。':'注意：两种实现存在结果差异。'}<br>速度比小于 1 表示优化版更慢；小规则库中索引开销可能抵消收益。</p>`:'<p>当前结果未包含规则优化实验。</p>'}</div></div></div>`;
  html+=`<div class="panel"><div class="panel-heading"><h2>六种算法的量化结果</h2><span class="muted">均值 ± 种子间标准差</span></div><div class="table-scroll"><table><thead><tr><th>算法</th><th>准确率 ↑</th><th>宏平均 F1 ↑</th><th>危险漏判率 ↓</th><th>误刹率 ↓</th><th>平均延迟 (ms) ↓</th></tr></thead><tbody>${d.summary.map(r=>`<tr><td><span style="color:${algorithmColors[r.algorithm]}">●</span> ${escapeHtml(r.name||algorithmNames[r.algorithm])}</td><td>${percent(r.accuracy)} <span class="muted">± ${percent(r.accuracy_std)}</span></td><td>${decimal(r.macro_f1,3)}</td><td>${percent(r.dangerous_miss_rate)}</td><td>${percent(r.false_brake_rate)}</td><td>${decimal(r.latency_ms,4)}</td></tr>`).join('')}</tbody></table></div></div>`;
  if(d.sensitivity?.length||d.confusion_matrices){html+=`<div class="experiment-charts" style="margin-top:20px"><div class="panel"><div class="panel-heading"><h2>参数敏感性：证据可靠度</h2><span class="muted">验证集</span></div><div class="chart-wrap">${chartSvg((d.sensitivity||[]).filter(r=>r.parameter==='declared_reliability'),'value',{xLabel:'声明可靠度'})}</div></div><div class="panel"><div class="panel-heading"><h2>混淆矩阵</h2><select id="matrix-method" aria-label="混淆矩阵算法" style="width:145px">${Object.keys(d.confusion_matrices||{}).map(k=>`<option value="${k}" ${k==='hybrid'?'selected':''}>${algorithmNames[k]}</option>`).join('')}</select></div><div id="matrix-content" class="chart-wrap"></div></div></div>`;}
  html+=`<div class="experiment-footnote"><strong>实验口径与边界</strong><div>训练样本 ${meta.n_train??'—'} / 组，测试样本 ${meta.n_test??'—'} / 组；基础种子 ${meta.seed??'—'}。${escapeHtml(meta.latency_protocol||'延迟来自实际运行测量。')}</div><ul>${(d.caveats||[]).map(c=>`<li>${escapeHtml(c)}</li>`).join('')}</ul></div>`;
  html+=`<div class="download-bar"><div><strong>带走完整实验</strong><span>源代码、运行说明与原始实验记录</span></div><a class="button secondary" href="./downloads/DriveLab-source.zip" download>↓ 下载完整 Python 项目</a><a class="button secondary" href="./downloads/experiment-results.zip" download>↓ 下载原始实验包</a><button class="button secondary" id="download-json">↓ 实验 JSON</button></div>`;
  $('experiment-results').innerHTML=html;
  if($('matrix-method')){$('matrix-method').addEventListener('change',renderMatrix);renderMatrix();}
  $('download-json').addEventListener('click',()=>download(JSON.stringify(d,null,2),'DriveLab-完整实验结果.json'));
  if(!state.api){$('experiment-n').value=meta.n_test||1000;$('experiment-seed').value=meta.seed||42;const select=$('experiment-noise');if(![...select.options].some(o=>Number(o.value)===meta.noise))select.add(new Option(`${decimal(meta.noise,2)} · 已计算配置`,meta.noise));select.value=meta.noise;}
}
function renderMatrix(){
  const key=$('matrix-method').value,data=state.experiments.confusion_matrices[key];if(!data)return;
  const max=Math.max(...data.matrix.flat(),1),names={safe:'安全',caution:'谨慎',danger:'危险'};
  $('matrix-content').innerHTML=`<div class="matrix-axis">列：预测类别 · 行：参考策略类别</div><div class="matrix-grid"><div></div>${data.labels.map(l=>`<div class="matrix-label">${names[l]||escapeHtml(l)}</div>`).join('')}${data.matrix.map((row,i)=>`<div class="matrix-label">${names[data.labels[i]]}</div>${row.map((v,j)=>`<div class="matrix-cell" style="background:rgba(${i===j?'69,166,132':'191,105,106'},${0.09+v/max*.58})">${v}</div>`).join('')}`).join('')}</div><div class="matrix-axis">三组种子合并计数；颜色越深，样本越多</div>`;
}
async function loadExperiments(refresh=false){
  const response=await fetch('./data/experiments.json',{cache:refresh?'reload':'default'});if(!response.ok)throw new Error('无法读取实验结果文件');state.experiments=await response.json();renderExperiments();
}
$('run-experiments').addEventListener('click',async()=>{
  const button=$('run-experiments');button.disabled=true;
  try{
    if(state.api){
      const n=Number($('experiment-n').value),seed=Number($('experiment-seed').value),noise=Number($('experiment-noise').value);
      if(!Number.isInteger(n)||n<100||n>10000||!Number.isInteger(seed)||seed<0||seed>999999999)throw new Error('请输入 100–10000 个样本与有效的非负整数种子');
      button.textContent='计算中…';$('experiment-feedback').textContent='Python 正在生成场景并执行实验，请稍候。';
      const response=await fetch('/api/experiments',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({n,seed,noise})});
      const data=await response.json();if(!response.ok)throw new Error(data.error||`实验请求失败（${response.status}）`);
      state.experiments=data.results||data;renderExperiments();$('experiment-feedback').textContent='实验已完成。下方展示本次实际运行结果，可导出完整数据。';
    }else{await loadExperiments(true);$('experiment-feedback').textContent='已重新载入 Python 预计算结果。修改配置并重跑请下载项目，在本地启动。';toast('已刷新预计算结果');}
  }catch(error){$('experiment-feedback').textContent=error.message;toast(error.message);}finally{button.disabled=false;button.innerHTML=state.api?'<span>▷</span>运行实验':'↻ 刷新已计算结果';}
});

const canvas=$('scene-canvas'),ctx=canvas.getContext('2d');let canvasWidth=700,canvasHeight=395,lastTime=0;
function resizeCanvas(){
  const box=canvas.getBoundingClientRect();if(!box.width||!box.height)return;
  canvasWidth=box.width;canvasHeight=box.height;const ratio=Math.min(window.devicePixelRatio||1,2);canvas.width=Math.round(box.width*ratio);canvas.height=Math.round(box.height*ratio);ctx.setTransform(ratio,0,0,ratio,0,0);drawScene();
}
new ResizeObserver(resizeCanvas).observe(canvas.parentElement);
function roundedRect(x,y,w,h,r,fill,stroke){ctx.beginPath();ctx.roundRect(x,y,w,h,r);if(fill){ctx.fillStyle=fill;ctx.fill();}if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=1;ctx.stroke();}}
function line(x1,y1,x2,y2,color,width=1,dash=[]){ctx.beginPath();ctx.setLineDash(dash);ctx.strokeStyle=color;ctx.lineWidth=width;ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);ctx.stroke();ctx.setLineDash([]);}
function car(x,y,color,ego=false){
  ctx.save();ctx.translate(x,y);ctx.shadowColor='#0008';ctx.shadowBlur=9;ctx.shadowOffsetY=5;
  roundedRect(-24,-12,48,24,6,color);ctx.shadowBlur=0;ctx.shadowOffsetY=0;
  roundedRect(-7,-9,21,18,4,ego?'#4f9e8c':'#3b5e86');
  ctx.fillStyle='#122c39';ctx.beginPath();ctx.moveTo(8,-8);ctx.lineTo(13,-6);ctx.lineTo(13,6);ctx.lineTo(8,8);ctx.closePath();ctx.fill();
  ctx.fillStyle='#173840';ctx.beginPath();ctx.moveTo(-8,-8);ctx.lineTo(-12,-7);ctx.lineTo(-12,7);ctx.lineTo(-8,8);ctx.closePath();ctx.fill();
  line(-4,-10,7,-10,ego?'#c3ffe5':'#a2caff',1);line(-4,10,7,10,ego?'#c3ffe5':'#a2caff',1);
  roundedRect(20,-8,4,5,1,'#efffed');roundedRect(20,3,4,5,1,'#efffed');roundedRect(-24,-8,3,5,1,'#de6f75');roundedRect(-24,3,3,5,1,'#de6f75');
  roundedRect(-13,-15,7,3,1,'#09131c');roundedRect(9,-15,7,3,1,'#09131c');roundedRect(-13,12,7,3,1,'#09131c');roundedRect(9,12,7,3,1,'#09131c');
  if(ego){ctx.fillStyle='#aaffdc';ctx.font='600 7px sans-serif';ctx.textAlign='center';ctx.fillText('EGO',0,3);}ctx.restore();
}
function tree(x,y,r=12){ctx.fillStyle='#162c2b';ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fill();ctx.strokeStyle='#254139';ctx.lineWidth=1;ctx.stroke();ctx.fillStyle='#1b3530';ctx.beginPath();ctx.arc(x-2,y-3,r*.6,0,Math.PI*2);ctx.fill();}
function drawScene(){
  const w=canvasWidth,h=canvasHeight,s=state.scene,t=state.animationTime;ctx.clearRect(0,0,w,h);
  ctx.fillStyle=s.visibility==='fog'?'#18252c':'#111e27';ctx.fillRect(0,0,w,h);
  for(let x=0;x<w;x+=28)line(x,0,x,h,'#192a334d');for(let y=0;y<h;y+=28)line(0,y,w,y,'#192a334d');
  const roadY=Math.max(112,(h-78)*.46),roadH=119,laneY=roadY+87,crossX=w*.76;
  roundedRect(22,50,w*.35,roadY-75,8,'#15252e','#22343e');roundedRect(34,60,w*.35-24,roadY-95,4,'#182a33');
  ctx.fillStyle='#324550';ctx.font='7px sans-serif';ctx.textAlign='left';ctx.fillText('URBAN BLOCK / 01',38,72);
  for(let i=0;i<5;i++)line(42+i*27,82,42+i*27,roadY-36,'#2a3e49');
  roundedRect(w*.45,47,w*.18,roadY-68,7,'#192d2c','#28423a');tree(w*.49,79,11);tree(w*.58,77,13);
  roundedRect(w*.86,45,w*.2,roadY-65,6,'#172833','#263c48');
  ctx.fillStyle=s.road==='ice'?'#354754':s.road==='wet'?'#2a3947':'#25323f';ctx.fillRect(0,roadY,w,roadH);ctx.fillRect(crossX-43,0,86,roadY+roadH);
  line(0,roadY-7,crossX-49,roadY-7,'#46515a',2);line(crossX+49,roadY-7,w,roadY-7,'#46515a',2);line(0,roadY+roadH+7,w,roadY+roadH+7,'#46515a',2);
  line(crossX-49,0,crossX-49,roadY-7,'#46515a',2);line(crossX+49,0,crossX+49,roadY-7,'#46515a',2);
  line(0,roadY+57,w,roadY+57,'#c3ad6d80',1);line(0,roadY+61,w,roadY+61,'#c3ad6d80',1);
  line(0,roadY+28,w,roadY+28,'#82949c5c',1.3,[18,21]);
  const offset=state.playing?(t*s.speed*.2)%42:0;
  for(let x=-42-offset;x<w;x+=42)line(x,roadY+89,x+20,roadY+89,'#b4c5c730',1.3);
  for(let y=10;y<roadY-15;y+=28)line(crossX,y,crossX,y+12,'#71828b55',1.3);
  for(let y=roadY+4;y<roadY+roadH-1;y+=13)roundedRect(crossX-29,y,10,7,1,'#c1d0d25b');
  line(crossX-47,roadY+66,crossX-47,roadY+116,'#ced8da80',3);
  ctx.fillStyle='#34494e';ctx.fillRect(0,roadY+roadH+16,w,4);
  tree(36,roadY+roadH+40,11);tree(w*.29,roadY+roadH+42,14);tree(w*.59,roadY+roadH+42,12);tree(w*.91,roadY+roadH+39,15);
  const egoX=Math.max(73,w*.27),leadX=Math.min(w-40,egoX+70+s.distance/150*(w-egoX-120));
  if(state.sensors){
    ctx.save();ctx.strokeStyle='#6eebc7';ctx.fillStyle='#6eebc709';ctx.lineWidth=1;
    for(let i=1;i<=3;i++){ctx.globalAlpha=.13;ctx.beginPath();ctx.arc(egoX,laneY,49*i,-.72,.72);ctx.stroke();}
    ctx.globalAlpha=.7;ctx.beginPath();ctx.moveTo(egoX,laneY);ctx.arc(egoX,laneY,150,-.55,.55);ctx.closePath();ctx.fill();
    line(egoX,laneY,egoX+130,laneY-80,'#6eebc71a',1);line(egoX,laneY,egoX+130,laneY+80,'#6eebc71a',1);
    line(egoX+29,laneY,leadX-28,laneY,'#6eebc770',1,[3,4]);ctx.restore();
  }
  const displayMotion=state.playing?Math.sin(t*1.3)*1.4:0;
  ctx.save();ctx.translate(w*.47+Math.sin(t*.3)*9,roadY+13);ctx.rotate(Math.PI);car(0,0,'#3d5362');ctx.restore();
  car(egoX,laneY+displayMotion,'#78e3bc',true);car(leadX,laneY+displayMotion*.6,'#85acdf');
  if(state.sensors){
    const color=state.result?.methods?.hybrid?.label==='danger'?'#e99190':'#83bea9';
    const bx=leadX-30,by=laneY-20;const corners=[[bx,by,1,1],[bx+60,by,-1,1],[bx,by+40,1,-1],[bx+60,by+40,-1,-1]];
    corners.forEach(([x,y,dx,dy])=>{line(x,y,x+8*dx,y,color);line(x,y,x,y+7*dy,color);});
    line(egoX,laneY-35,leadX,laneY-35,'#6eebc75c',1,[3,3]);line(egoX,laneY-39,egoX,laneY-31,'#6eebc77a');line(leadX,laneY-39,leadX,laneY-31,'#6eebc77a');
    const mid=(egoX+leadX)/2;roundedRect(mid-28,laneY-44,56,17,3,'#142b2b','#31574a');ctx.fillStyle='#8ad4bd';ctx.font='8px "DM Sans",sans-serif';ctx.textAlign='center';ctx.fillText(`${s.distance} m`,mid,laneY-32);
    ctx.fillStyle='#93c3b2';ctx.font='7px sans-serif';ctx.textAlign='center';ctx.fillText('EGO VEHICLE',egoX,laneY+34);ctx.fillStyle='#7f9fbe';ctx.fillText(`TARGET · ${s.lead_speed} km/h`,leadX,laneY+34);
  }
  const trafficY=roadY-17,trafficX=crossX-60;line(trafficX,trafficY+5,trafficX,trafficY+18,'#6c7b84',2);
  roundedRect(trafficX-20,trafficY-13,40,16,4,'#0b151c','#3b4b54');
  ['red','yellow','green'].forEach((signal,i)=>{ctx.beginPath();ctx.arc(trafficX-12+i*12,trafficY-5,3.5,0,Math.PI*2);ctx.fillStyle=s.signal===signal?{red:'#f8807d',yellow:'#eec676',green:'#70e2a5'}[signal]:'#33414b';if(s.signal===signal){ctx.shadowColor=ctx.fillStyle;ctx.shadowBlur=10;}ctx.fill();ctx.shadowBlur=0;});
  if(s.pedestrian){const px=crossX-24,py=roadY+57+(state.playing?Math.sin(t*.9)*23:0);ctx.fillStyle='#f1c384';ctx.beginPath();ctx.arc(px,py,4,0,Math.PI*2);ctx.fill();line(px,py+4,px,py+12,'#f1c384',3);line(px,py+8,px-5,py+12,'#f1c384',2);line(px,py+8,px+5,py+5,'#f1c384',2);ctx.strokeStyle='#eab776';ctx.beginPath();ctx.setLineDash([3,3]);ctx.arc(px,py+5,15,0,Math.PI*2);ctx.stroke();ctx.setLineDash([]);ctx.fillStyle='#e9b87c';ctx.font='7px sans-serif';ctx.textAlign='left';ctx.fillText('PEDESTRIAN',px+18,py);}
  if(s.visibility==='rain'){ctx.strokeStyle='#95bdce28';ctx.lineWidth=1;for(let i=0;i<34;i++){const x=(i*53+t*40)%w,y=(i*37+t*80)%(h-78);line(x,y,x-3,y+9,'#95bdce28');}}
  if(s.visibility==='fog'){const fog=ctx.createLinearGradient(0,0,w,0);fog.addColorStop(0,'#c5d8dc00');fog.addColorStop(.5,'#c5d8dc0c');fog.addColorStop(1,'#c5d8dc2b');ctx.fillStyle=fog;ctx.fillRect(0,40,w,h-118);}
  ctx.textAlign='left';ctx.fillStyle='#436075';ctx.font='7px sans-serif';ctx.fillText('N',w-20,68);line(w-17,73,w-17,88,'#46677d');line(w-17,73,w-20,78,'#46677d');line(w-17,73,w-14,78,'#46677d');
}
function animationFrame(time){const delta=lastTime?Math.min((time-lastTime)/1000,.05):0;lastTime=time;if(state.playing)state.animationTime+=delta;if(state.view==='lab')drawScene();requestAnimationFrame(animationFrame);}
$('play-scene').addEventListener('click',()=>{state.playing=!state.playing;$('play-scene').textContent=state.playing?'Ⅱ':'▷';$('play-scene').setAttribute('aria-label',state.playing?'暂停场景动画':'播放场景动画');$('play-scene').title=state.playing?'暂停场景动画':'播放场景动画';document.querySelector('.scene-live').innerHTML=state.playing?'<i></i> SCENE LIVE':'Ⅱ SCENE PAUSED';drawScene();});
$('toggle-sensors').addEventListener('click',()=>{state.sensors=!state.sensors;$('toggle-sensors').classList.toggle('selected',state.sensors);$('toggle-sensors').setAttribute('aria-pressed',String(state.sensors));drawScene();});

async function initialize(){
  syncControls();setView(location.hash.slice(1)||'lab');requestAnimationFrame(animationFrame);
  const settled=await Promise.allSettled([
    import('./engine.js'),
    fetch('./runtime.json').then(r=>{if(!r.ok)throw new Error('runtime');return r.json();}),
    fetch('./data/model.json').then(r=>{if(!r.ok)throw new Error('model');return r.json();}),
    loadExperiments()
  ]);
  if(settled[0].status==='fulfilled')browserInfer=settled[0].value.infer;
  state.api=settled[1].status==='fulfilled'&&settled[1].value.api===true;
  if(settled[2].status==='fulfilled')state.model=settled[2].value;
  $('engine-badge').innerHTML=`<i></i>${state.api?'Python 推理引擎已连接':'浏览器推理引擎'}`;
  $('experiment-mode').textContent=state.api?'本地 Python 实测，可修改配置并重新运行。':'在线展示 Python 预计算结果。下载项目后可在本地修改配置、重新运行。';
  ['experiment-n','experiment-seed','experiment-noise'].forEach(id=>$(id).disabled=!state.api);
  $('run-experiments').innerHTML=state.api?'<span>▷</span>运行实验':'↻ 刷新已计算结果';
  if(!state.api&&state.experiments)renderExperiments();
  if(settled[3].status==='rejected')$('experiment-results').innerHTML='<div class="panel empty-state">实验数据尚未加载。请点击上方按钮重试。</div>';
  if(!state.api&&!browserInfer){$('decision-grid').innerHTML='<div class="panel empty-state">推理引擎加载失败，请通过项目提供的启动脚本打开平台。</div>';$('engine-badge').textContent='推理引擎未连接';return;}
  await runInference();
}
initialize();
