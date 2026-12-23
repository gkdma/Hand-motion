// Pinned releases: keep the MediaPipe JS and WASM versions identical.
const MP = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.32';
const TF = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const TRAINED_MODEL_KEY = 'indexeddb://hand-motion-classifier-two-hands-v2';
const $ = id => document.getElementById(id);
const video = $('video'), canvas = $('overlay'), ctx = canvas.getContext('2d');
const DURATION = 1500, STEPS = 20, MAX_GAP = 150;
// Allow RAF timestamp jitter, but never process the same decoded frame twice.
const DETECT_INTERVAL = 1000 / 30 - 2;
// Short gaps only: require real observations on both sides, no extrapolation.
const MAX_MISSING_RATIO = 0.2;
const DB_NAME = 'hand-motion-studio';
let dbPromise;
function openDB() {
  if (dbPromise) return dbPromise;
  dbPromise = new Promise((resolve,reject) => {
    const request = indexedDB.open(DB_NAME, 1);
    request.onupgradeneeded = () => request.result.createObjectStore('app', {keyPath:'id'});
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
  return dbPromise;
}
async function saveState() {
  try {
    const db = await openDB();
    await new Promise((resolve,reject) => {
      const tx = db.transaction('app','readwrite');
      tx.objectStore('app').put({id:'main',data,names,meanings,library,trainedCounts});
      tx.oncomplete = resolve; tx.onerror = () => reject(tx.error);
    });
  } catch (error) { say(`자동 저장 실패: ${error.message}. 브라우저 저장공간을 확인하세요.`); }
}
async function restoreState() {
  try {
    const db = await openDB();
    const saved = await new Promise((resolve,reject) => {
      const tx = db.transaction('app','readonly');
      const request = tx.objectStore('app').get('main');
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
    if (!saved) return;
    if (Array.isArray(saved.data) && saved.data.length === 2) {
      const compatible = saved.data.every(group => Array.isArray(group) && group.every(sequence => Array.isArray(sequence) && sequence.every(frame => Array.isArray(frame.v) && frame.v.length === 126)));
      if (compatible) data = saved.data;
      else { data = [[],[]]; trainedCounts = null; say('양손 인식으로 변경되어 기존 한 손 학습 데이터는 다시 수집해야 합니다.'); }
    }
    if (Array.isArray(saved.names) && saved.names.length === 2) names = saved.names;
    if (Array.isArray(saved.meanings) && saved.meanings.length === 2) meanings = saved.meanings;
    if (Array.isArray(saved.library) && saved.library.length === 2) library = saved.library;
    if (Array.isArray(saved.trainedCounts) && saved.trainedCounts.length === 2) trainedCounts = saved.trainedCounts;
    for (let c=0;c<2;c++) { $('name'+c).value=names[c]; $('meaning'+c).value=meanings[c] || ''; }
    renderLibrary(); controls(); say('이전에 저장한 기록을 불러왔습니다.');
  } catch (error) { say(`저장된 기록을 불러오지 못했습니다: ${error.message}`); }
}
let trackingSamples = [], lastStats = 0;
const trackingInfo = document.createElement('p');
trackingInfo.id = 'trackingInfo'; trackingInfo.className = 'note';
trackingInfo.textContent = '분석 FPS — · 양손 추적 · 목표 최대 30회/초';
document.querySelector('.view').after(trackingInfo);
function resetTrackingStats() { trackingSamples = []; lastStats = 0; }
function updateTrackingStats(now, found) {
  trackingSamples.push({t:now,found});
  while (trackingSamples.length && trackingSamples[0].t < now-1000) trackingSamples.shift();
  if (now-lastStats < 500) return;
  lastStats = now;
  const n = trackingSamples.length;
  const span = n > 1 ? now-trackingSamples[0].t : 0;
  const fps = span ? (n-1)*1000/span : 0;
  const rate = Math.round(trackingSamples.filter(s=>s.found).length/n*100);
  trackingInfo.textContent = `분석 ${fps.toFixed(1)} FPS · 양손 동시 검출 ${rate}%`;
}
function expiredCapture(now) {
  if (!capture || now < capture.start) return false;
  const last = capture.frames.at(-1)?.t ?? capture.start;
  return now-last > MAX_GAP;
}
let detector, tf, stream, model, loading = false, training = false, predicting = false;
let capture = null, ring = [], lastVideo = -1, lastDetect = 0, lastPredict = 0, raf;
let data = [[], []];
let names = ['좌→우', '위→아래'], meanings = ['', ''], library = [null,null], target = 10, trainedCounts = null;
const libraryObjectUrls = [];
function renderLibrary() {
  const host=$('gestureLibrary'); libraryObjectUrls.splice(0).forEach(url=>URL.revokeObjectURL(url)); host.replaceChildren();
  const items=library.filter(Boolean);
  if(!items.length){const p=document.createElement('p');p.className='empty-library';p.textContent='아직 저장된 수화가 없습니다. 수화 이름과 뜻을 입력하고 첫 동작을 기록해 보세요.';host.append(p);return;}
  items.forEach(item=>{const card=document.createElement('article');card.className='gesture-item';const title=document.createElement('h3');title.textContent=item.name;const desc=document.createElement('p');desc.textContent=item.meaning||'뜻 설명이 아직 입력되지 않았습니다.';card.append(title,desc);const media=document.createElement('div');media.className='gesture-media';const videoBox=document.createElement('div');const videoTitle=document.createElement('strong');videoTitle.textContent='실제 카메라 영상';videoBox.append(videoTitle);if(item.videoBlob){const player=document.createElement('video');const url=URL.createObjectURL(item.videoBlob);libraryObjectUrls.push(url);player.src=url;player.controls=true;player.playsInline=true;videoBox.append(player);}else{const note=document.createElement('p');note.className='note';note.textContent='이 브라우저에서 영상 녹화를 지원하지 않아 좌표만 저장되었습니다.';videoBox.append(note);}const animationBox=document.createElement('div');const animationTitle=document.createElement('strong');animationTitle.textContent='손 좌표 애니메이션';const canvas=document.createElement('canvas');canvas.width=480;canvas.height=360;const play=document.createElement('button');play.className='secondary';play.textContent='애니메이션 재생';play.onclick=()=>playLandmarkAnimation(canvas,item.sequence);animationBox.append(animationTitle,canvas,play);media.append(videoBox,animationBox);card.append(media);host.append(card);});
}
function playLandmarkAnimation(canvas,sequence) {
  if(!Array.isArray(sequence)||!sequence.length||sequence[0].length!==126){const c=canvas.getContext('2d');c.clearRect(0,0,canvas.width,canvas.height);return;}const c=canvas.getContext('2d');const links=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];let start=0;
  const drawFrame=time=>{if(!start)start=time;const index=Math.floor((time-start)/90)%sequence.length;const values=sequence[index];c.fillStyle='#15243a';c.fillRect(0,0,canvas.width,canvas.height);for(let h=0;h<2;h++){const points=Array.from({length:21},(_,i)=>({x:values[(h*63)+i*3]*canvas.width,y:values[(h*63)+i*3+1]*canvas.height}));c.strokeStyle=h?'#ffbd69':'#54f5cf';c.lineWidth=5;links.forEach(([a,b])=>{c.beginPath();c.moveTo(points[a].x,points[a].y);c.lineTo(points[b].x,points[b].y);c.stroke();});c.fillStyle=h?'#ffbd69':'#fff';points.forEach(point=>{c.beginPath();c.arc(point.x,point.y,5,0,Math.PI*2);c.fill();});}if(time-start<1800)requestAnimationFrame(drawFrame);};requestAnimationFrame(drawFrame);
}
function modelSummary() {
  if (!trainedCounts) return '아직 학습한 모델이 없습니다.';
  const counts = names.map((name,c) => `${name} ${trainedCounts[c]}회`).join(' · ');
  const pending = data.some((d,c) => d.length !== trainedCounts[c]);
  return `현재 모델: ${counts}로 학습${pending ? ' · 추가 데이터는 재학습 후 반영됩니다.' : ''}`;
}
function selectTab(mode, scroll = false) {
  for (const key of ['collect', 'predict']) {
    const selected = key === mode;
    $(key+'Panel').hidden = !selected;
    $(key+'Tab').setAttribute('aria-selected', String(selected));
    $(key+'Tab').tabIndex = selected ? 0 : -1;
  }
  if (mode === 'collect') { predicting = false; ring = []; clearPrediction(); controls(); }
  if (scroll) $('workspace').scrollIntoView({behavior:'smooth',block:'start'});
}
for (const key of ['collect', 'predict']) {
  $(key+'Tab').onclick = () => selectTab(key);
  $(key+'Tab').onkeydown = event => {
    if (!['ArrowLeft','ArrowRight','Home','End'].includes(event.key) || capture || training || loading) return;
    event.preventDefault();
    const next = event.key === 'Home' ? 'collect' : event.key === 'End' ? 'predict' : key === 'collect' ? 'predict' : 'collect';
    selectTab(next); $(next+'Tab').focus();
  };
}
function changeTarget(value) {
  const n = Number(value);
  if (!Number.isInteger(n) || n < 1 || n > 100) {
    $('target').value = target; say('목표 횟수는 1~100 사이의 정수로 입력하세요.'); return;
  }
  target = n; $('target').value = n; controls();
}
$('target').onchange = () => changeTarget($('target').value);
for (const n of [5,10,20]) $('goal'+n).onclick = () => changeTarget(n);
for(let c=0;c<2;c++) $('meaning'+c).onchange=()=>{meanings[c]=$('meaning'+c).value.trim();if(library[c])library[c].meaning=meanings[c];saveState();renderLibrary();};
for (let c=0;c<2;c++) $('name'+c).onchange = () => {
  const name = $('name'+c).value.trim();
  if (!name || name === names[1-c]) {
    $('name'+c).value = names[c]; say('두 동작에 서로 다른 이름을 입력하세요.'); return;
  }
  names[c] = name; if(library[c])library[c].name=name; ring = []; clearPrediction(); controls(); saveState(); renderLibrary();
};
const say = text => $('status').textContent = text;
function controls() {
  const busy = loading || training || !!capture;
  $('start').disabled = busy || !!stream;
  $('stop').disabled = !stream || training;
  for (let c = 0; c < 2; c++) {
    $('record'+c).disabled = busy || !stream;
    $('count'+c).textContent = data[c].length;
    $('goal'+c).textContent = target;
    $('name'+c).disabled = busy; $('meaning'+c).disabled = busy;
    $('label'+c).textContent = names[c];
    $('record'+c).setAttribute('aria-label', `${names[c]} 1회 기록`);
  }
  $('train').disabled = busy || data.some(d => d.length < target);
  $('target').disabled = busy;
  for (const n of [5,10,20]) $('goal'+n).disabled = busy;
  $('collectTab').disabled = busy; $('predictTab').disabled = busy;
  $('trainHelp').textContent = `각 동작 ${target}회 이상 모으면 학습할 수 있습니다. 현재 ${data[0].length}회 / ${data[1].length}회 수집.`;
  $('modelInfo').textContent = $('trainedCounts').textContent = modelSummary();
  $('reset').disabled = busy || (!model && !data[0].length && !data[1].length && !library.some(Boolean));
  $('predict').disabled = busy || !model || !stream;
  $('predict').textContent = predicting ? '예측 중지' : '실시간 예측 시작';
}
function clearPrediction(text = '동작 대기 중') {
  $('prediction').textContent = text;
  $('cameraPrediction').hidden = true;
  for (let c=0;c<2;c++) { $('p'+c).textContent = '—'; $('m'+c).value = 0; }
}
function loadTF() {
  return new Promise((resolve,reject) => {
    if (window.tf) return resolve(window.tf);
    const s = document.createElement('script'); s.src = TF; s.crossOrigin = 'anonymous';
    s.onload = () => resolve(window.tf);
    s.onerror = () => { s.remove(); reject(new Error('TensorFlow.js 다운로드 실패. 네트워크를 확인해 주세요.')); };
    document.head.append(s);
  });
}
async function initialize() {
  if (detector && tf) return;
  const [vision, tensorflow] = await Promise.all([import(`${MP}/vision_bundle.mjs`), loadTF()]);
  tf = tensorflow;
  try { await tf.setBackend('webgl'); await tf.ready(); }
  catch { await tf.setBackend('cpu'); await tf.ready(); }
  if (!model && trainedCounts) { try { model = await tf.loadLayersModel(TRAINED_MODEL_KEY); } catch { trainedCounts = null; await saveState(); } }
  const files = await vision.FilesetResolver.forVisionTasks(`${MP}/wasm`);
  const options = {baseOptions:{modelAssetPath:MODEL,delegate:'GPU'},runningMode:'VIDEO',numHands:2,minHandDetectionConfidence:0.6,minHandPresenceConfidence:0.6,minTrackingConfidence:0.6};
  try { detector = await vision.HandLandmarker.createFromOptions(files, options); }
  catch { options.baseOptions.delegate = 'CPU'; detector = await vision.HandLandmarker.createFromOptions(files, options); }
}
$('start').onclick = async () => {
  loading = true; controls(); say('카메라와 손 검출 모델을 준비합니다…');
  try {
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) throw new Error('HTTPS 주소에서 Safari 또는 Chrome으로 열어 주세요.');
    stream = await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:'user',width:{ideal:640},height:{ideal:480},frameRate:{ideal:30,max:30}}});
    video.srcObject = stream; await video.play(); await initialize();
    if (document.hidden) throw new Error('화면이 숨겨졌습니다. 돌아온 뒤 카메라를 다시 켜 주세요.');
    lastVideo = -1; lastDetect = 0; resetTrackingStats(); ring = []; say('준비 완료. 양손을 화면 안에 보이고 동작을 기록하세요.'); $('cue').textContent = '양손을 화면 안에 보여 주세요';
    stream.getVideoTracks()[0].onended = () => stopCamera();
    raf = requestAnimationFrame(loop);
  } catch (e) { stopCamera(); say(e.name === 'NotAllowedError' ? '카메라 권한이 필요합니다. 브라우저 사이트 설정에서 허용한 뒤 다시 켜 주세요.' : `시작 실패: ${e.message}`); }
  finally { loading = false; controls(); }
};
function stopCamera() {
  if(capture?.recorder&&capture.recorder.state!=='inactive'){capture.recorder.onstop=()=>{};try{capture.recorder.stop();}catch{}}
  cancelAnimationFrame(raf); stream?.getTracks().forEach(t => t.stop()); stream = null;
  video.srcObject = null; capture = null; predicting = false; ring = [];
  resetTrackingStats(); trackingInfo.textContent = '분석 FPS — · 카메라 꺼짐';
  ctx.clearRect(0,0,canvas.width,canvas.height); $('cue').textContent = '카메라 꺼짐'; clearPrediction(); controls();
}
$('stop').onclick = () => { stopCamera(); say('카메라를 껐습니다. 수집한 좌표는 이 탭에 남아 있습니다.'); };
document.addEventListener('visibilitychange', () => { if (document.hidden && stream) {stopCamera(); say('화면 전환으로 카메라를 껐습니다. 다시 켜 주세요.');} });
window.addEventListener('pagehide', stopCamera);
function abortCapture(message) { if(capture?.recorder&&capture.recorder.state!=='inactive'){capture.recorder.onstop=()=>{};try{capture.recorder.stop();}catch{}} capture = null; ring = []; $('cue').textContent = '다시 기록해 주세요'; say(message); controls(); }
for (let c=0;c<2;c++) $('record'+c).onclick = () => {
  predicting = false; clearPrediction(); ring = [];
  capture = {label:c,start:performance.now()+3000,frames:[],attempts:0,missing:0,recorder:null,chunks:[],videoBlob:null}; controls(); say('정지 표현은 자세를 유지하고, 움직이는 표현은 기록 시간 안에 수행하세요.');
};
// Interpolate by timestamps, rather than treating variable phone FPS as fixed FPS.
function resample(frames) {
  const start = frames[0].t, end = frames.at(-1).t; let j=0;
  return Array.from({length:STEPS},(_,i) => {
    const t = start+(end-start)*i/(STEPS-1);
    while(j < frames.length-2 && frames[j+1].t < t) j++;
    const a=frames[j], b=frames[j+1], u=(t-a.t)/(b.t-a.t || 1);
    return a.v.map((v,k) => v+(b.v[k]-v)*u);
  });
}
// Each time step stores both hands (21 landmarks x 3 coordinates each).
// Each hand contributes 65 normalized features: 63 shape + 2 trajectory.
const FEATURES_PER_HAND = 65;
const FEATURES_PER_STEP = FEATURES_PER_HAND * 2;
function features(sequence) {
  const origins = [0, 63].map(offset => sequence[0].slice(offset, offset+63));
  return sequence.flatMap(frame => [0, 1].flatMap(hand => {
    const offset = hand * 63, values = frame.slice(offset, offset+63), origin = origins[hand];
    const palm = [5,9,17].map(i => Math.hypot(values[i*3]-values[0], values[i*3+1]-values[1], values[i*3+2]-values[2]));
    const scale = Math.max(0.025, palm.reduce((a,b)=>a+b,0)/palm.length);
    const shape = values.map((v,k) => (v-values[k%3])/scale*0.5);
    return [...shape, (values[0]-origin[0])*3, (values[1]-origin[1])*3];
  }));
}
function draw(hands) {
  if(canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {canvas.width=video.videoWidth;canvas.height=video.videoHeight;}
  ctx.clearRect(0,0,canvas.width,canvas.height);
  if(!hands?.length) return;
  const colors=['#54f5cf','#ffbd69'];
  hands.forEach((points,h)=>{ctx.fillStyle=colors[h];points.forEach(p=>{ctx.beginPath();ctx.arc(p.x*canvas.width,p.y*canvas.height,5,0,Math.PI*2);ctx.fill();});});
}
function getTwoHands(results) {
  const hands=results.landmarks||[];
  if(hands.length<2) return null;
  const handedness=results.handedness||[];
  const paired=hands.map((landmarks,i)=>({landmarks,label:handedness[i]?.[0]?.categoryName||''}));
  // Stable identity across frames: anatomical Left first, then Right.
  paired.sort((a,b)=>{const rank=x=>x.label.toLowerCase()==='left'?0:x.label.toLowerCase()==='right'?1:2;return rank(a)-rank(b)||a.landmarks[0].x-b.landmarks[0].x;});
  return paired.slice(0,2).map(item=>item.landmarks);
}
function processFrame(hands, now) {
  draw(hands);
  if(capture && now < capture.start) { $('cue').textContent = `준비 ${Math.ceil((capture.start-now)/1000)}`; return; }
  if (capture && now >= capture.start && !capture.recorderStarted) {
    capture.recorderStarted = true;
    try {
      if (!window.MediaRecorder) throw new Error('이 브라우저는 영상 녹화를 지원하지 않습니다.');
      const types=['video/mp4;codecs=avc1','video/mp4','video/webm;codecs=vp9','video/webm'];
      const mime=types.find(type=>MediaRecorder.isTypeSupported?.(type));
      capture.recorder = mime ? new MediaRecorder(stream,{mimeType:mime}) : new MediaRecorder(stream);
      const session=capture;
      session.recorder.ondataavailable=event=>{if(event.data?.size)session.chunks.push(event.data);};
      session.recorder.onstop=()=>{session.videoBlob=session.chunks.length?new Blob(session.chunks,{type:session.recorder.mimeType||session.chunks[0].type||'video/webm'}):null;session.onVideoReady?.();};
      capture.recorder.start();
    } catch(error) { capture.videoError=error.message; }
  }
  if (capture) capture.attempts++;
  if(!hands) {
    clearPrediction('양손이 모두 보여야 합니다.');
    if(capture) {
      capture.missing++;
      if (expiredCapture(now)) abortCapture('손 추적이 0.15초 이상 끊겨 저장하지 않았습니다. 밝은 곳에서 다시 기록하세요.');
      else $('cue').textContent='손 추적 복구 대기 · 기록 중';
    } else {
      if (ring.length && now-ring.at(-1).t > MAX_GAP) ring=[];
      $('cue').textContent='양손을 모두 화면 안에 보여 주세요';
    }
    return;
  }
  // Mirror x so the feature coordinates match the mirrored preview.
  const frame = {t:now,v:hands.flatMap(hand=>hand.flatMap(p=>[1-p.x,p.y,p.z]))};
  if(capture) {
    const frames=capture.frames;
    if((frames.length && now-frames.at(-1).t>MAX_GAP) || (!frames.length && now-capture.start>MAX_GAP)) return abortCapture('처리 속도가 너무 느립니다. 다른 앱을 닫고 다시 시도하세요.');
    frames.push(frame); $('cue').textContent = `기록 중 · ${names[capture.label]}`;
    if(now-capture.start>=DURATION) {
      if(frames.length<12) return abortCapture('실제 관찰한 좌표가 부족합니다. 다른 앱을 닫고 다시 시도하세요.');
      if(capture.missing/capture.attempts > MAX_MISSING_RATIO) return abortCapture('손을 놓친 비율이 20%를 넘어 저장하지 않았습니다. 밝은 곳에서 다시 기록하세요.');
      const sequence=resample(frames);
      const finished=capture,label=finished.label,repaired=finished.missing>0;data[label].push(sequence);capture=null;
      const saveVocabulary=()=>{if(!library[label] || !Array.isArray(library[label].sequence?.[0]) || library[label].sequence[0].length!==126){library[label]={name:names[label],meaning:meanings[label],sequence,videoBlob:finished.videoBlob||null,createdAt:Date.now()};}else{library[label].name=names[label];library[label].meaning=meanings[label];}saveState();renderLibrary();};
      if(finished.recorder&&finished.recorder.state!=='inactive') { finished.onVideoReady=saveVocabulary; finished.recorder.stop(); }
      else saveVocabulary();
      $('training').textContent='데이터를 추가했습니다. 목표 횟수를 모은 뒤 재학습하세요.';
      $('cue').textContent='저장 완료';say(`${names[label]} ${data[label].length}회 저장${repaired?' (짧은 누락 보간)':''}. 첫 기록은 수화 사전에 보관됩니다.`);controls();saveState();
    }
    return;
  }
  $('cue').textContent=predicting?'양손으로 표현을 1.5초 동안 보여 주세요':'양손 인식 중';
  if(!predicting) return;
  if(ring.length && now-ring.at(-1).t>MAX_GAP) {ring=[];clearPrediction('추적 대기 중');}
  ring.push(frame);
  while(ring.length>2 && ring[1].t<now-DURATION) ring.shift();
  if(ring.length<8 || now-ring[0].t<DURATION || now-lastPredict<250) return;
  lastPredict=now;
  const recent = trackingSamples;
  if (recent.length && recent.filter(s=>!s.found).length/recent.length > MAX_MISSING_RATIO) return clearPrediction('손 검출이 불안정합니다. 밝은 곳에서 다시 보여 주세요.');
  const sequence=resample(ring);
  const probs=tf.tidy(()=>Array.from(model.predict(tf.tensor2d([features(sequence)])).dataSync()));
  for(let c=0;c<2;c++) {$('p'+c).textContent=`${(probs[c]*100).toFixed(1)}%`;$('m'+c).value=probs[c];}
  const winner = probs[0]>probs[1] ? 0 : 1;
  $('prediction').textContent = names[winner];
  $('cameraPrediction').textContent = `${names[winner]} · ${(probs[winner]*100).toFixed(1)}%`;
  $('cameraPrediction').hidden = false;
}
function loop(now) {
  if(!stream) return;
  try {
    // Also reject a frozen camera, even if no new frame reaches processFrame.
    if (!training && expiredCapture(now)) abortCapture('손 추적 또는 카메라가 0.15초 이상 끊겨 저장하지 않았습니다. 다시 기록하세요.');
    if (!training && predicting && ring.length && now-ring.at(-1).t > MAX_GAP) {
      ring=[]; clearPrediction('추적 대기 중');
    }
    if(!training && video.readyState>=2 && video.currentTime!==lastVideo && now-lastDetect>=DETECT_INTERVAL) {
      lastVideo=video.currentTime; lastDetect=now;
      const results = detector.detectForVideo(video,now);
      const hands = getTwoHands(results);
      updateTrackingStats(now, !!hands);
      processFrame(hands,now);
    }
  } catch(e) {stopCamera();say(`손 추적 오류: ${e.message}. 카메라를 다시 켜 주세요.`);return;}
  raf=requestAnimationFrame(loop);
}
$('train').onclick=async()=>{
  training=true;predicting=false;ring=[];clearPrediction();controls();
  resetTrackingStats(); trackingInfo.textContent = '분석 FPS — · 학습 중 양손 추적 일시 정지';
  model?.dispose(); model=null; trainedCounts=null; $('progress').value=0; controls(); let candidate,x,y;
  try {
    const rows=data.flatMap((sequences,label)=>sequences.map(s=>({x:features(s),y:label})));
    tf.util.shuffle(rows);
    x=tf.tensor2d(rows.map(r=>r.x)); y=tf.tensor2d(rows.map(r=>r.y===0?[1,0]:[0,1]));
    candidate=tf.sequential();
    candidate.add(tf.layers.dense({inputShape:[STEPS*FEATURES_PER_STEP],units:12,activation:'relu',kernelRegularizer:tf.regularizers.l2({l2:0.001})}));
    candidate.add(tf.layers.dense({units:2,activation:'softmax'}));
    candidate.compile({optimizer:tf.train.adam(0.003),loss:'categoricalCrossentropy',metrics:['accuracy']});
    await candidate.fit(x,y,{epochs:60,batchSize:8,shuffle:true,yieldEvery:'batch',callbacks:{onEpochEnd:async(epoch,logs)=>{
      if(!Number.isFinite(logs.loss)) throw new Error('학습 값이 불안정합니다. 데이터를 초기화하고 다시 수집해 주세요.');
      $('progress').value=epoch+1;
      $('training').textContent=`${epoch+1} / 60회 · 학습 데이터 정확도 ${((logs.acc??logs.accuracy??0)*100).toFixed(0)}%`;
      await tf.nextFrame();
    }}});
    model=candidate;candidate=null; trainedCounts=data.map(d=>d.length); try { await model.save(TRAINED_MODEL_KEY); } catch { say('모델은 학습했지만 브라우저 저장공간에 모델을 보관하지 못했습니다.'); } await saveState(); selectTab('predict',true); say('학습 완료. 실시간 예측을 켜고 새로운 동작으로 시험하세요.');
    $('training').textContent+=' · 완료 (새 데이터 성능은 별도 확인 필요)';
  } catch(e) {$('training').textContent=`학습 실패: ${e.message}`;}
  finally {x?.dispose();y?.dispose();candidate?.dispose();training=false;ring=[];resetTrackingStats();controls();}
};
$('predict').onclick=()=>{predicting=!predicting;ring=[];clearPrediction(predicting?'1.5초 동안 손 모양을 유지하거나 동작을 보여 주세요.':'예측 중지');controls();};
$('reset').onclick=async()=>{if(!confirm('수집한 좌표, 저장된 수화 영상과 사전, 학습 모델을 모두 초기화할까요?'))return;data=[[],[]];library=[null,null];model?.dispose();model=null;trainedCounts=null;if(tf){try{await tf.io.removeModel(TRAINED_MODEL_KEY);}catch{}}predicting=false;ring=[];$('progress').value=0;$('training').textContent='학습 데이터 대기 중';clearPrediction();await saveState();renderLibrary();say('수집 데이터와 수화 사전을 초기화했습니다.');controls();};
restoreState();
controls();

