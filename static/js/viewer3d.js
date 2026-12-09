import * as THREE from 'three';
import { OrbitControls } from '/static/vendor/three/OrbitControls.js';
import { GLTFLoader } from '/static/vendor/three/GLTFLoader.js';

// DOM Elements
const deviceBadge = document.getElementById('deviceBadge');
const perfBadge = document.getElementById('perfBadge');
const inputModeTabs = document.getElementById('inputModeTabs');
const imageInputPane = document.getElementById('imageInputPane');
const cameraInputPane = document.getElementById('cameraInputPane');

const dropzone = document.getElementById('dropzone');
const imageFileInput = document.getElementById('imageFileInput');
const dropzonePlaceholder = document.getElementById('dropzonePlaceholder');
const uploadPreviewImg = document.getElementById('uploadPreviewImg');

const webcamVideo = document.getElementById('webcamVideo');
const cameraOverlayHint = document.getElementById('cameraOverlayHint');
const btnStartCam = document.getElementById('btnStartCam');
const btnOpenCVSnap = document.getElementById('btnOpenCVSnap');
const btnCapture3D = document.getElementById('btnCapture3D');
const chkLiveStream = document.getElementById('chkLiveStream');

const selQuality = document.getElementById('selQuality');
const rngDepth = document.getElementById('rngDepth');
const valDepth = document.getElementById('valDepth');
const rngRelief = document.getElementById('rngRelief');
const valRelief = document.getElementById('valRelief');
const rngTear = document.getElementById('rngTear');
const valTear = document.getElementById('valTear');
const rngFov = document.getElementById('rngFov');
const valFov = document.getElementById('valFov');
const chkInpaint = document.getElementById('chkInpaint');
const btnReconstruct = document.getElementById('btnReconstruct');

const btnDownloadGlb = document.getElementById('btnDownloadGlb');
const btnDownloadPly = document.getElementById('btnDownloadPly');
const statsText = document.getElementById('statsText');

const viewModeTabs = document.getElementById('viewModeTabs');
const chkShading = document.getElementById('chkShading');
const chkParallax = document.getElementById('chkParallax');
const btnResetCam = document.getElementById('btnResetCam');

const viewportWrap = document.getElementById('viewport3d');
const emptyState = document.getElementById('emptyState');
const loadingOverlay = document.getElementById('loadingOverlay');
const loadingLabel = document.getElementById('loadingLabel');

const inspOriginal = document.getElementById('inspOriginal');
const inspDepth = document.getElementById('inspDepth');
const inspMask = document.getElementById('inspMask');
const inspInpaint = document.getElementById('inspInpaint');

// State
let activeMode = 'image';
let viewMode = 'mesh';
let selectedFile = null;
let capturedBase64 = null;
let mediaStream = null;
let liveStreaming = false;
let userInteracting = false;
let parallaxTime = 0;

// Three.js Scene Setup
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0f17);

const camera = new THREE.PerspectiveCamera(50, 16 / 10, 0.05, 50);
camera.position.set(0, 0.04, 2.35);

const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
viewportWrap.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.target.set(0, 0, 0);
controls.minDistance = 0.4;
controls.maxDistance = 8.0;
controls.addEventListener('start', () => { userInteracting = true; });
controls.addEventListener('end', () => { userInteracting = false; });

// Studio Lighting (used when "3D Shading" is enabled)
const hemiLight = new THREE.HemisphereLight(0xffffff, 0x26324d, 1.35);
const dirLight = new THREE.DirectionalLight(0xffffff, 1.4);
dirLight.position.set(1.5, 2.0, 2.5);
scene.add(hemiLight, dirLight);

const sceneGroup = new THREE.Group();
scene.add(sceneGroup);

const gltfLoader = new GLTFLoader();
let meshEntries = [];     // [{ mesh, basicMat, shadedMat, wireMesh, pointsObj }]
let liveMeshEntry = null; // Reusable object for live camera stream

function resizeViewport() {
  const w = Math.max(1, viewportWrap.clientWidth);
  const h = Math.max(1, viewportWrap.clientHeight);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h, false);
}
new ResizeObserver(resizeViewport).observe(viewportWrap);
resizeViewport();

function resetCamera() {
  camera.position.set(0, 0.04, 2.35);
  controls.target.set(0, 0, 0);
  controls.update();
  parallaxTime = 0;
}

function clearSceneGroup() {
  for (const entry of meshEntries) {
    entry.mesh?.geometry?.dispose();
    entry.basicMat?.map?.dispose();
    entry.basicMat?.dispose();
    entry.shadedMat?.dispose();
    entry.wireMesh?.material?.dispose();
    entry.pointsObj?.geometry?.dispose();
    entry.pointsObj?.material?.dispose();
  }
  meshEntries = [];
  if (liveMeshEntry) {
    liveMeshEntry.mesh?.geometry?.dispose();
    liveMeshEntry.basicMat?.map?.dispose();
    liveMeshEntry.basicMat?.dispose();
    liveMeshEntry.shadedMat?.dispose();
    liveMeshEntry.wireMesh?.material?.dispose();
    liveMeshEntry.pointsObj?.geometry?.dispose();
    liveMeshEntry.pointsObj?.material?.dispose();
    liveMeshEntry = null;
  }
  while (sceneGroup.children.length > 0) {
    sceneGroup.remove(sceneGroup.children[0]);
  }
}

function buildPointCloudFromMesh(mesh, mapTex) {
  const geom = mesh.geometry;
  const posAttr = geom.getAttribute('position');
  const uvAttr = geom.getAttribute('uv');
  if (!posAttr || !uvAttr || !mapTex || !mapTex.image) return null;

  const img = mapTex.image;
  const iw = img.width || img.naturalWidth;
  const ih = img.height || img.naturalHeight;
  if (!iw || !ih) return null;

  const canvas = document.createElement('canvas');
  canvas.width = iw;
  canvas.height = ih;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, iw, ih);
  const imgData = ctx.getImageData(0, 0, iw, ih).data;

  const count = posAttr.count;
  const colors = new Float32Array(count * 3);
  const flipY = mapTex.flipY;

  for (let i = 0; i < count; i++) {
    const u = Math.min(1, Math.max(0, uvAttr.getX(i)));
    const vRaw = Math.min(1, Math.max(0, uvAttr.getY(i)));
    const vImg = flipY ? 1.0 - vRaw : vRaw;
    const px = Math.min(iw - 1, Math.round(u * (iw - 1)));
    const py = Math.min(ih - 1, Math.round(vImg * (ih - 1)));
    const idx = (py * iw + px) * 4;
    // Convert sRGB byte to linear for Three.js vertexColors
    colors[i * 3] = Math.pow(imgData[idx] / 255.0, 2.2);
    colors[i * 3 + 1] = Math.pow(imgData[idx + 1] / 255.0, 2.2);
    colors[i * 3 + 2] = Math.pow(imgData[idx + 2] / 255.0, 2.2);
  }

  const ptGeom = new THREE.BufferGeometry();
  ptGeom.setAttribute('position', posAttr);
  ptGeom.setAttribute('color', new THREE.BufferAttribute(colors, 3));

  const ptMat = new THREE.PointsMaterial({
    size: 0.015,
    vertexColors: true,
    sizeAttenuation: true,
  });
  return new THREE.Points(ptGeom, ptMat);
}

function applyViewAppearance() {
  const shaded = chkShading.checked;
  const allEntries = liveMeshEntry ? [liveMeshEntry] : meshEntries;

  for (const entry of allEntries) {
    if (!entry.mesh) continue;
    entry.mesh.material = shaded ? entry.shadedMat : entry.basicMat;

    if (viewMode === 'mesh') {
      entry.mesh.visible = true;
      if (entry.wireMesh) entry.wireMesh.visible = false;
      if (entry.pointsObj) entry.pointsObj.visible = false;
    } else if (viewMode === 'wireframe') {
      entry.mesh.visible = true;
      if (entry.wireMesh) entry.wireMesh.visible = true;
      if (entry.pointsObj) entry.pointsObj.visible = false;
    } else if (viewMode === 'points') {
      if (!entry.pointsObj && entry.basicMat.map?.image) {
        entry.pointsObj = buildPointCloudFromMesh(entry.mesh, entry.basicMat.map);
        if (entry.pointsObj) sceneGroup.add(entry.pointsObj);
      }
      entry.mesh.visible = !entry.pointsObj;
      if (entry.wireMesh) entry.wireMesh.visible = false;
      if (entry.pointsObj) entry.pointsObj.visible = true;
    }
  }
}

async function loadGlbIntoViewport(glbUrl) {
  const gltf = await gltfLoader.loadAsync(glbUrl);
  clearSceneGroup();

  gltf.scene.traverse((obj) => {
    if (!obj.isMesh) return;
    obj.geometry.computeVertexNormals();
    const mapTex = obj.material?.map || null;
    if (mapTex) {
      mapTex.colorSpace = THREE.SRGBColorSpace;
      mapTex.needsUpdate = true;
    }

    const basicMat = new THREE.MeshBasicMaterial({
      map: mapTex,
      side: THREE.DoubleSide,
    });
    const shadedMat = new THREE.MeshStandardMaterial({
      map: mapTex,
      roughness: 0.88,
      metalness: 0.03,
      side: THREE.DoubleSide,
    });
    const wireMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      wireframe: true,
      transparent: true,
      opacity: 0.25,
    });

    const mesh = new THREE.Mesh(obj.geometry, basicMat);
    const wireMesh = new THREE.Mesh(obj.geometry, wireMat);
    wireMesh.position.z = 0.001;
    sceneGroup.add(mesh, wireMesh);

    meshEntries.push({
      mesh,
      basicMat,
      shadedMat,
      wireMesh,
      pointsObj: null,
    });
  });

  emptyState.classList.add('hidden');
  applyViewAppearance();
}

async function applyLivePacket(buffer) {
  const view = new DataView(buffer);
  const headerLen = view.getUint32(0, true);
  const headerBytes = new Uint8Array(buffer, 4, headerLen);
  const header = JSON.parse(new TextDecoder().decode(headerBytes));

  let offset = 4 + headerLen;
  const posArr = new Float32Array(buffer.slice(offset, offset + header.posBytes));
  offset += header.posBytes;
  const uvArr = new Float32Array(buffer.slice(offset, offset + header.uvBytes));
  offset += header.uvBytes;
  const idxArr = new Uint32Array(buffer.slice(offset, offset + header.idxBytes));
  offset += header.idxBytes;
  const texBytes = new Uint8Array(buffer, offset, header.texBytes);

  const blob = new Blob([texBytes], { type: 'image/jpeg' });
  const blobUrl = URL.createObjectURL(blob);
  const img = new Image();
  img.src = blobUrl;
  await img.decode();
  URL.revokeObjectURL(blobUrl);

  const tex = new THREE.Texture(img);
  tex.flipY = true;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
  geom.setAttribute('uv', new THREE.BufferAttribute(uvArr, 2));
  geom.setIndex(new THREE.BufferAttribute(idxArr, 1));
  geom.computeVertexNormals();

  if (!liveMeshEntry) {
    clearSceneGroup();
    const basicMat = new THREE.MeshBasicMaterial({ map: tex, side: THREE.DoubleSide });
    const shadedMat = new THREE.MeshStandardMaterial({
      map: tex,
      roughness: 0.88,
      metalness: 0.03,
      side: THREE.DoubleSide,
    });
    const wireMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      wireframe: true,
      transparent: true,
      opacity: 0.25,
    });
    const mesh = new THREE.Mesh(geom, basicMat);
    const wireMesh = new THREE.Mesh(geom, wireMat);
    sceneGroup.add(mesh, wireMesh);
    liveMeshEntry = { mesh, basicMat, shadedMat, wireMesh, pointsObj: null };
    emptyState.classList.add('hidden');
  } else {
    liveMeshEntry.mesh.geometry.dispose();
    liveMeshEntry.basicMat.map?.dispose();
    liveMeshEntry.mesh.geometry = geom;
    liveMeshEntry.wireMesh.geometry = geom;
    liveMeshEntry.basicMat.map = tex;
    liveMeshEntry.shadedMat.map = tex;
    liveMeshEntry.basicMat.needsUpdate = true;
    liveMeshEntry.shadedMat.needsUpdate = true;
    if (liveMeshEntry.pointsObj) {
      sceneGroup.remove(liveMeshEntry.pointsObj);
      liveMeshEntry.pointsObj.geometry.dispose();
      liveMeshEntry.pointsObj.material.dispose();
      liveMeshEntry.pointsObj = null;
    }
  }

  applyViewAppearance();
  perfBadge.textContent = `LIVE • ${header.vertexCount.toLocaleString()} verts`;
  perfBadge.classList.remove('hidden');
}

// Render Loop
let lastTs = performance.now();
function animate(ts) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, (ts - lastTs) / 1000);
  lastTs = ts;

  if (chkParallax.checked && !userInteracting && (meshEntries.length > 0 || liveMeshEntry)) {
    parallaxTime += dt * 1.1;
    sceneGroup.rotation.y = Math.sin(parallaxTime) * 0.22;
    sceneGroup.rotation.x = Math.sin(parallaxTime * 0.7) * 0.05;
  } else {
    sceneGroup.rotation.y *= 0.9;
    sceneGroup.rotation.x *= 0.9;
  }

  controls.update();
  renderer.render(scene, camera);
}
requestAnimationFrame(animate);

// Health Check
fetch('/api/health')
  .then((r) => r.json())
  .then((d) => {
    const label = d.cuda_available ? `GPU: ${d.gpu_name}` : `Device: ${d.device.toUpperCase()}`;
    deviceBadge.textContent = label;
  })
  .catch(() => {
    deviceBadge.textContent = 'Backend offline';
  });

// UI Interactions
inputModeTabs.addEventListener('click', (e) => {
  const btn = e.target.closest('.seg-btn');
  if (!btn) return;
  activeMode = btn.dataset.mode;
  inputModeTabs.querySelectorAll('.seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
  imageInputPane.classList.toggle('hidden', activeMode !== 'image');
  cameraInputPane.classList.toggle('hidden', activeMode !== 'camera');
  if (activeMode !== 'camera' && liveStreaming) {
    chkLiveStream.checked = false;
    liveStreaming = false;
  }
});

viewModeTabs.addEventListener('click', (e) => {
  const btn = e.target.closest('.seg-btn');
  if (!btn) return;
  viewMode = btn.dataset.view;
  viewModeTabs.querySelectorAll('.seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
  applyViewAppearance();
});

chkShading.addEventListener('change', applyViewAppearance);
btnResetCam.addEventListener('click', resetCamera);

// Slider labels
rngDepth.addEventListener('input', () => { valDepth.textContent = `${Number(rngDepth.value).toFixed(2)}x`; });
rngRelief.addEventListener('input', () => { valRelief.textContent = Number(rngRelief.value).toFixed(2); });
rngTear.addEventListener('input', () => { valTear.textContent = Number(rngTear.value).toFixed(2); });
rngFov.addEventListener('input', () => { valFov.textContent = `${rngFov.value}°`; });

// Image Upload / Drag & Drop
function handleFileSelected(file) {
  if (!file) return;
  selectedFile = file;
  capturedBase64 = null;
  const url = URL.createObjectURL(file);
  uploadPreviewImg.src = url;
  uploadPreviewImg.classList.remove('hidden');
  dropzonePlaceholder.classList.add('hidden');
  inspOriginal.src = url;
  runFullReconstruction();
}

imageFileInput.addEventListener('change', (e) => handleFileSelected(e.target.files?.[0]));
dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('dragover'); });
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.classList.remove('dragover');
  handleFileSelected(e.dataTransfer.files?.[0]);
});

// Camera Controls
async function startCamera() {
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
    webcamVideo.srcObject = null;
    cameraOverlayHint.classList.remove('hidden');
    btnStartCam.textContent = 'Start Camera';
    btnCapture3D.disabled = true;
    chkLiveStream.disabled = true;
    chkLiveStream.checked = false;
    liveStreaming = false;
    return;
  }

  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
      audio: false,
    });
    webcamVideo.srcObject = mediaStream;
    await webcamVideo.play();
    cameraOverlayHint.classList.add('hidden');
    btnStartCam.textContent = 'Stop Camera';
    btnCapture3D.disabled = false;
    chkLiveStream.disabled = false;
  } catch (err) {
    alert(`Could not access browser camera: ${err.message}\nYou can try "Local Snap" for OpenCV camera capture.`);
  }
}

function captureVideoFrameDataUrl(maxDim = 1024, quality = 0.92) {
  const vw = webcamVideo.videoWidth;
  const vh = webcamVideo.videoHeight;
  if (!vw || !vh) return null;
  const scale = Math.min(1, maxDim / Math.max(vw, vh));
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(vw * scale);
  canvas.height = Math.round(vh * scale);
  canvas.getContext('2d').drawImage(webcamVideo, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL('image/jpeg', quality);
}

btnStartCam.addEventListener('click', startCamera);

btnCapture3D.addEventListener('click', () => {
  chkLiveStream.checked = false;
  liveStreaming = false;
  const dataUrl = captureVideoFrameDataUrl(1280, 0.94);
  if (!dataUrl) return;
  capturedBase64 = dataUrl;
  selectedFile = null;
  inspOriginal.src = dataUrl;
  runFullReconstruction();
});

btnOpenCVSnap.addEventListener('click', async () => {
  loadingLabel.textContent = 'Capturing from local OpenCV camera...';
  loadingOverlay.classList.remove('hidden');
  try {
    const res = await fetch('/api/opencv_snapshot');
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'OpenCV capture failed');
    capturedBase64 = data.image_base64;
    selectedFile = null;
    inspOriginal.src = capturedBase64;
    await runFullReconstruction();
  } catch (err) {
    loadingOverlay.classList.add('hidden');
    alert(err.message);
  }
});

chkLiveStream.addEventListener('change', () => {
  liveStreaming = chkLiveStream.checked;
  if (liveStreaming) runLiveStreamLoop();
});

async function runLiveStreamLoop() {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');

  while (liveStreaming && mediaStream) {
    const vw = webcamVideo.videoWidth;
    const vh = webcamVideo.videoHeight;
    if (!vw || !vh) {
      await new Promise((r) => setTimeout(r, 80));
      continue;
    }

    const scale = Math.min(1, 480 / Math.max(vw, vh));
    canvas.width = Math.round(vw * scale);
    canvas.height = Math.round(vh * scale);
    ctx.drawImage(webcamVideo, 0, 0, canvas.width, canvas.height);

    const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.82));
    if (!blob || !liveStreaming) break;

    const params = new URLSearchParams({
      depth_strength: rngDepth.value,
      person_relief_boost: rngRelief.value,
      edge_tear_threshold: rngTear.value,
      fov_deg: rngFov.value,
    });

    try {
      const res = await fetch(`/api/reconstruct_live?${params}`, {
        method: 'POST',
        body: blob,
        headers: { 'Content-Type': 'application/octet-stream' },
      });
      if (res.ok && liveStreaming) {
        const buf = await res.arrayBuffer();
        await applyLivePacket(buf);
      }
    } catch (err) {
      console.warn('Live frame error:', err);
      await new Promise((r) => setTimeout(r, 250));
    }
  }
}

async function runFullReconstruction() {
  if (!selectedFile && !capturedBase64) {
    alert('Please upload an image or capture a camera frame first.');
    return;
  }

  loadingLabel.textContent = 'Running Deep Learning Depth, Person Segmentation & 3D Mesh...';
  loadingOverlay.classList.remove('hidden');

  try {
    let res;
    if (selectedFile) {
      const fd = new FormData();
      fd.append('image', selectedFile);
      fd.append('quality', selQuality.value);
      fd.append('depth_strength', rngDepth.value);
      fd.append('person_relief_boost', rngRelief.value);
      fd.append('edge_tear_threshold', rngTear.value);
      fd.append('fov_deg', rngFov.value);
      fd.append('inpaint_background', chkInpaint.checked ? 'true' : 'false');
      res = await fetch('/api/reconstruct', { method: 'POST', body: fd });
    } else {
      res = await fetch('/api/reconstruct', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image_base64: capturedBase64,
          quality: selQuality.value,
          depth_strength: Number(rngDepth.value),
          person_relief_boost: Number(rngRelief.value),
          edge_tear_threshold: Number(rngTear.value),
          fov_deg: Number(rngFov.value),
          inpaint_background: chkInpaint.checked,
        }),
      });
    }

    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Reconstruction failed.');

    await loadGlbIntoViewport(data.glb_url);

    inspDepth.src = data.depth_preview;
    inspMask.src = data.mask_preview;
    if (data.inpaint_preview) {
      inspInpaint.src = data.inpaint_preview;
    } else {
      inspInpaint.removeAttribute('src');
    }

    btnDownloadGlb.href = data.glb_url;
    btnDownloadGlb.classList.remove('disabled');
    btnDownloadPly.href = data.ply_url;
    btnDownloadPly.classList.remove('disabled');

    const s = data.stats;
    perfBadge.textContent = `${s.elapsed_ms} ms • ${s.device.toUpperCase()}`;
    perfBadge.classList.remove('hidden');

    statsText.innerHTML = [
      `<b>Resolution:</b> ${s.image_width}&times;${s.image_height}`,
      `<b>3D Mesh:</b> ${s.vertex_count.toLocaleString()} vertices, ${s.face_count.toLocaleString()} faces`,
      `<b>Point Cloud:</b> ${s.point_count.toLocaleString()} colored points`,
      `<b>Person Detected:</b> ${s.person_detected ? `Yes (${s.person_count})` : 'Scene-wide depth'}`,
      `<b>Model:</b> ${s.model_id.split('/').pop()}`,
    ].join('<br/>');
  } catch (err) {
    alert(`Error: ${err.message}`);
  } finally {
    loadingOverlay.classList.add('hidden');
  }
}

btnReconstruct.addEventListener('click', runFullReconstruction);
