/** Browser mirror of engine/core.py. Pure ES module, no dependencies or network.
 * Teaching simulation only. The Bayesian assumptions and rule scope are in CONTRACT.md.
 */
export const LABELS = ['safe', 'caution', 'danger'];
const ACTIONS = {safe:'cruise',caution:'slow',danger:'brake'};
const ZH = {safe:'安全巡航',caution:'减速观察',danger:'制动避险'};
const DEFAULT = {speed:50,distance:45,lead_speed:40,road:'dry',visibility:'clear',signal:'green',pedestrian:false,camera_risk:.25,radar_risk:.3,reliability:.85};
const STATES = {ttc_bin:['imminent','short','long','none'],margin_bin:['negative','tight','moderate','wide'],signal:['green','yellow','red'],pedestrian:['no','yes'],road:['dry','wet','ice'],visibility:['clear','rain','fog'],camera_bin:['low','medium','high'],radar_bin:['low','medium','high']};
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const sum=values=>values.reduce((a,b)=>a+b,0);
const fmt=(v,n=3)=>v.toFixed(n);

export function normalize_scene(scene={}) {
  const s={...DEFAULT,...scene};
  for(const [key,lo,hi] of [['speed',0,120],['distance',2,150],['lead_speed',0,100],['reliability',.35,1],['camera_risk',0,1],['radar_risk',0,1]]) {
    if((key==='camera_risk'||key==='radar_risk')&&s[key]===null) continue;
    if(typeof s[key]==='boolean'||s[key]===null||!Number.isFinite(Number(s[key]))) throw new Error(`${key} 必须是有限数值`);
    s[key]=clamp(Number(s[key]),lo,hi);
  }
  for(const key of ['road','visibility','signal']) if(!STATES[key].includes(s[key])) throw new Error(`不支持的 ${key}: ${s[key]}`);
  if(typeof s.pedestrian!=='boolean') throw new Error('pedestrian 必须为布尔值');
  return Object.fromEntries(Object.keys(DEFAULT).map(k=>[k,s[k]]));
}

export function features(scene) {
  const s=normalize_scene(scene), speed=s.speed/3.6, closing=Math.max(0,(s.speed-s.lead_speed)/3.6);
  const mu={dry:.75,wet:.45,ice:.18}[s.road], stopping=1.2*speed+speed*speed/(2*mu*9.81);
  const ttc=closing>1e-12?s.distance/closing:null, margin=s.distance-stopping, critical=Math.max(4,stopping);
  const evidence={ttc_bin:ttc===null?'none':ttc<2?'imminent':ttc<4?'short':'long',margin_bin:margin<=0?'negative':margin<=10?'tight':margin<=30?'moderate':'wide',signal:s.signal,pedestrian:s.pedestrian?'yes':'no',road:s.road,visibility:s.visibility};
  for(const source of ['camera','radar']) {const x=s[source+'_risk']; evidence[source+'_bin']=x===null?null:x<1/3?'low':x<2/3?'medium':'high';}
  return {ttc,stopping_distance:stopping,stopping_margin:margin,closing_speed:closing*3.6,critical_distance:critical,friction:mu,hard_pedestrian:s.pedestrian&&s.distance<=Math.max(stopping+5,15),hard_red_light:s.signal==='red'&&s.distance<=stopping+5,imminent:ttc!==null&&ttc<2,unsafe_gap:s.speed-s.lead_speed>2&&s.distance<=critical,short_ttc:ttc!==null&&ttc<4,short_headway:speed>0&&s.distance<2*speed,evidence};
}

export function oracle(scene) {
  const s=normalize_scene(scene),f=features(s);
  if(f.hard_pedestrian||f.hard_red_light||f.imminent||f.unsafe_gap) return 'danger';
  if(f.short_ttc||f.short_headway||s.signal!=='green'||s.pedestrian||s.road!=='dry'||s.visibility!=='clear') return 'caution';
  return 'safe';
}

function method(probabilities,trace,details,label) {
  if(!label) {label='danger'; for(const k of ['caution','safe']) if(probabilities[k]>probabilities[label]) label=k;}
  return {label,action:ACTIONS[label],risk:.5*probabilities.caution+probabilities.danger,confidence:Math.max(...Object.values(probabilities)),probabilities,trace,details};
}

function knowledge(scene,clutter=0) {
  const s=normalize_scene(scene),f=features(s),facts=new Set(['Vehicle(ego)','Observed(ego)']);
  const flags={PedestrianCritical:f.hard_pedestrian,RedCritical:f.hard_red_light,CollisionImminent:f.imminent,GapUnsafe:f.unsafe_gap,TTCShort:f.short_ttc,HeadwayShort:f.short_headway,SignalRestricted:s.signal!=='green',PedestrianPresent:s.pedestrian,RoadSlippery:s.road!=='dry',VisibilityPoor:s.visibility!=='clear'};
  for(const [k,v] of Object.entries(flags)) if(v) facts.add(k+'(ego)');
  if(!Object.values(flags).some(Boolean)) facts.add('ConditionsClear(ego)');
  const rules=[
    ['R01',['Vehicle(ego)','Observed(ego)'],'Assessed(ego)','车辆观测已完成'],
    ['R02',['Assessed(ego)','PedestrianCritical(ego)'],'HardStop(ego)','行人在停车边界内，必须制动'],
    ['R03',['Assessed(ego)','RedCritical(ego)'],'HardStop(ego)','红灯位于停车边界内，必须制动'],
    ['R04',['CollisionImminent(ego)'],'CollisionRisk(ego)','碰撞时间小于 2 秒'],
    ['R05',['GapUnsafe(ego)'],'CollisionRisk(ego)','正在逼近且距离低于停车边界'],
    ['R06',['HardStop(ego)'],'Danger(ego)','硬约束推导危险状态'],
    ['R07',['Assessed(ego)','CollisionRisk(ego)'],'Danger(ego)','碰撞风险推导危险状态'],
    ['R08',['TTCShort(ego)'],'Caution(ego)','碰撞时间小于 4 秒'],
    ['R09',['HeadwayShort(ego)'],'Caution(ego)','车头时距小于 2 秒'],
    ['R10',['SignalRestricted(ego)'],'Caution(ego)','红灯或黄灯要求观察减速'],
    ['R11',['PedestrianPresent(ego)'],'Caution(ego)','检测到行人'],
    ['R12',['RoadSlippery(ego)'],'LowGrip(ego)','湿滑路面降低附着力'],
    ['R13',['LowGrip(ego)'],'Caution(ego)','低附着力要求降低速度'],
    ['R14',['VisibilityPoor(ego)'],'Caution(ego)','能见度不佳'],
    ['R15',['Assessed(ego)','ConditionsClear(ego)'],'Safe(ego)','全部观测条件通过巡航判定']
  ];
  for(let i=0;i<clutter;i++) rules.push(['N'+String(i).padStart(4,'0'),[`Unused${i}(ego)`],`Irrelevant${i}(ego)`,'无关规则']);
  return {facts,rules};
}

export function rule_inference(scene,optimized=true,clutter=0) {
  if(!Number.isInteger(clutter)||clutter<0) throw new Error('clutter 必须是非负整数');
  const {facts,rules}=knowledge(scene,clutter),initial=[...facts].sort(),fired=new Set(),trace=[],order=[];
  let iterations=0,rule_checks=0,fact_checks=0;
  const fire=(rule)=>{const [rid,premises,conclusion,reason]=rule;fired.add(rid);order.push(rid);trace.push(`${rid}: ${premises.join(' ∧ ')} → ${conclusion}；${reason}`);};
  if(optimized) {
    const index=new Map(),remaining=[];
    rules.forEach((rule,i)=>{remaining.push(rule[1].length);for(const fact of rule[1]){if(!index.has(fact))index.set(fact,[]);index.get(fact).push(i);}});
    const agenda=[...facts].sort();
    for(let head=0;head<agenda.length;head++) {
      const fact=agenda[head];iterations++;
      for(const i of index.get(fact)||[]) {rule_checks++;fact_checks++;remaining[i]--;if(remaining[i]===0){const conclusion=rules[i][2];fire(rules[i]);if(!facts.has(conclusion)){facts.add(conclusion);agenda.push(conclusion);}}}
    }
  } else {
    while(true){iterations++;const snapshot=new Set(facts);for(const rule of rules){rule_checks++;if(fired.has(rule[0]))continue;let satisfied=true;for(const p of rule[1]){fact_checks++;if(!snapshot.has(p)){satisfied=false;break;}}if(satisfied){fire(rule);facts.add(rule[2]);}}if(facts.size===snapshot.size)break;}
  }
  const label=facts.has('Danger(ego)')?'danger':facts.has('Caution(ego)')?'caution':'safe';
  trace.unshift('初始事实：'+initial.join('，'));trace.push('到达最小不动点；多结论按 危险 > 谨慎 > 安全 选择动作：'+ZH[label]);
  return method(Object.fromEntries(LABELS.map(k=>[k,Number(k===label)])),trace,{engine:optimized?'agenda':'naive',iterations,iteration_unit:optimized?'agenda_fact_pop':'full_scan_round',rule_checks,fact_checks,facts:[...facts].sort(),initial_facts:initial,rule_order:order,rule_count:rules.length,hard_constraint:facts.has('HardStop(ego)'),probability_semantics:'one-hot decision encoding, not estimated probability'},label);
}

function expertModel() {
  const tables={ttc_bin:[[.01,.04,.45,.5],[.04,.26,.35,.35],[.42,.28,.19,.11]],margin_bin:[[.03,.12,.3,.55],[.18,.35,.32,.15],[.68,.21,.08,.03]],signal:[[.94,.04,.02],[.6,.24,.16],[.48,.14,.38]],pedestrian:[[.99,.01],[.86,.14],[.58,.42]],road:[[.85,.12,.03],[.43,.42,.15],[.33,.39,.28]],visibility:[[.86,.10,.04],[.43,.35,.22],[.38,.33,.29]],camera_bin:[[.82,.16,.02],[.23,.58,.19],[.04,.21,.75]],radar_bin:[[.85,.13,.02],[.24,.57,.19],[.03,.20,.77]]};
  return {version:1,kind:'expert',sample_count:0,priors:{safe:.45,caution:.30,danger:.25},feature_states:STATES,cpt:Object.fromEntries(Object.entries(tables).map(([name,table])=>[name,Object.fromEntries(LABELS.map((label,i)=>[label,Object.fromEntries(STATES[name].map((state,j)=>[state,table[i][j]]))]))]))};
}

export function train_model(samples,alpha=1) {
  if(!Number.isFinite(alpha)||alpha<=0)throw new Error('alpha 必须大于 0');
  if(!samples.length)throw new Error('训练集不能为空');
  const counts={safe:0,caution:0,danger:0},cpt={};
  for(const [name,states]of Object.entries(STATES))cpt[name]=Object.fromEntries(LABELS.map(label=>[label,Object.fromEntries(states.map(state=>[state,alpha]))]));
  for(const [scene,label]of samples){if(!LABELS.includes(label))throw new Error('训练标签须为 safe/caution/danger');counts[label]++;for(const [name,state]of Object.entries(features(scene).evidence))if(state!==null)cpt[name][label][state]++;}
  for(const classes of Object.values(cpt))for(const values of Object.values(classes)){const total=sum(Object.values(values));for(const k of Object.keys(values))values[k]/=total;}
  return {version:1,kind:'fitted',sample_count:samples.length,alpha,feature_states:STATES,priors:Object.fromEntries(LABELS.map(label=>[label,(counts[label]+alpha)/(samples.length+3*alpha)])),cpt};
}

export function bayes_inference(scene,model=null) {
  model=model||expertModel();const evidence=features(scene).evidence;
  const logs=Object.fromEntries(LABELS.map(k=>[k,Math.log(Math.max(1e-300,model.priors[k]))]));
  const trace=['网络结构：决策类别 Y → 各离散观测；给定 Y 时假设观测条件独立。','P(Y|E) ∝ P(Y) × ∏ P(Eᵢ|Y)，使用对数求和避免数值下溢。'],contributions=[];
  for(const [name,state]of Object.entries(evidence)){
    if(state===null){trace.push(`${name} 缺失：对其边缘化，不把缺失当作安全。`);continue;}
    const values={};for(const label of LABELS){const value=model.cpt[name][label][state];logs[label]+=Math.log(Math.max(value,1e-300));values[label]=value;}
    contributions.push({feature:name,state,likelihood:values});trace.push(`观测 ${name}=${state}；条件似然 安全/谨慎/危险：`+LABELS.map(k=>fmt(values[k])).join('/'));
  }
  const largest=Math.max(...Object.values(logs)),weights=Object.fromEntries(LABELS.map(k=>[k,Math.exp(logs[k]-largest)])),total=sum(Object.values(weights));
  const posterior=Object.fromEntries(LABELS.map(k=>[k,weights[k]/total]));trace.push('归一化后验：'+LABELS.map(k=>`${ZH[k]} ${fmt(posterior[k]*100,1)}%`).join('，'));
  return method(posterior,trace,{model:model.kind||'fitted',sample_count:model.sample_count||0,evidence,contributions,log_scores:logs,assumption:'naive conditional independence; probabilities are not calibrated'});
}

function sensorMass(risk,reliability) {
  if(risk===null)return {safe:0,caution:0,danger:0,theta:1};
  const support={safe:Math.max(0,1-2*risk),caution:1-Math.abs(2*risk-1),danger:Math.max(0,2*risk-1)},strength=.85*reliability;
  return {...Object.fromEntries(LABELS.map(k=>[k,support[k]*strength])),theta:1-strength};
}

export function ds_inference(scene,optimized=true) {
  const s=normalize_scene(scene),camera_rel=optimized?s.reliability*{clear:1,rain:.78,fog:.55}[s.visibility]:1,radar_rel=optimized?s.reliability:1;
  const a=sensorMass(s.camera_risk,camera_rel),b=sensorMass(s.radar_risk,radar_rel);
  let conflict=0;for(const i of LABELS)for(const j of LABELS)if(i!==j)conflict+=a[i]*b[j];
  const unnormalized=Object.fromEntries(LABELS.map(k=>[k,a[k]*b[k]+a[k]*b.theta+a.theta*b[k]])),theta=a.theta*b.theta;
  let mass,combination;
  if(optimized&&conflict>.6){mass={...unnormalized,theta:theta+conflict};combination='yager';}
  else{mass={...Object.fromEntries(LABELS.map(k=>[k,unnormalized[k]/(1-conflict)])),theta:theta/(1-conflict)};combination='dempster';}
  const posterior=Object.fromEntries(LABELS.map(k=>[k,mass[k]+mass.theta/3]));
  const trace=[`相机风险观测：${s.camera_risk}；雷达风险观测：${s.radar_risk}。`,`来源可靠性折扣：相机 ${fmt(camera_rel)}，雷达 ${fmt(radar_rel)}。`,'各传感器使用三角形单元素支持分配，并保留基础无知质量 0.15。',`交叉相斥证据质量 K=${fmt(conflict,4)}。`,combination==='yager'?'高冲突采用 Yager：将冲突质量转入 Θ。':'使用 Dempster 归一化合成（除以 1−K）。',`最终无知 m(Θ)=${fmt(mass.theta,4)}；BetP(k)=m(k)+m(Θ)/3。`];
  return method(posterior,trace,{optimized,conflict,ignorance:mass.theta,mass,combination,source_reliabilities:{camera:camera_rel,radar:radar_rel},sources:{camera:a,radar:b},belief:Object.fromEntries(LABELS.map(k=>[k,mass[k]])),plausibility:Object.fromEntries(LABELS.map(k=>[k,mass[k]+mass.theta]))});
}

export function infer(scene,model=null) {
  const s=normalize_scene(scene),f=features(scene),rules=rule_inference(s),bayes=bayes_inference(s,model),ds=ds_inference(s);
  const dsWeight=.35*(1-ds.details.ignorance),weights={rules:.20,bayes:.80-dsWeight,ds:dsWeight};
  let probs=Object.fromEntries(LABELS.map(k=>[k,weights.rules*rules.probabilities[k]+weights.bayes*bayes.probabilities[k]+weights.ds*ds.probabilities[k]]));
  const hard=f.hard_pedestrian||f.hard_red_light,before={...probs};
  const trace=['混合模型先提取正向规则结论，再对概率意见进行加权融合。',`权重：规则 ${fmt(weights.rules)}，贝叶斯 ${fmt(weights.bayes)}，D-S ${fmt(weights.ds)}。`,'D-S 的无知越高，其权重越低；共享证据使用意见池，不重复进行独立性相乘。'];
  if(hard){probs={safe:0,caution:0,danger:1};trace.push('触发已观测的近距行人/红灯硬约束，覆盖融合动作，执行制动。此处 1.0 是约束编码。');}
  else trace.push('未触发硬约束，采用融合结果；一般规则仅作为有限权重的意见。');
  const hybrid=method(probs,trace,{weights,hard_constraint:hard,before_constraint:before,fusion:'reliability-weighted linear opinion pool'});
  return {scene:s,features:f,methods:{rules,bayes,ds,hybrid},decision:hybrid,safety:'仅用于合成场景教学仿真；不是道路自动驾驶控制器。风险指数不等于事故概率。'};
}
