import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';

const DEFAULT_CAM_POS = new THREE.Vector3(0.0, 0.95, 1.35);
const DEFAULT_CAM_TARGET = new THREE.Vector3(0.0, 0.05, -1.25);

function makeTextSprite(text, color = '#9aa8bc', fontSize = 26, scaleHeight = 0.09) {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  const font = `600 ${fontSize}px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace`;
  ctx.font = font;
  const textW = Math.ceil(ctx.measureText(text).width);
  canvas.width = Math.max(64, textW + 20);
  canvas.height = Math.max(36, fontSize + 16);

  ctx.font = font;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = 'rgba(0, 0, 0, 0.55)';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = color;
  ctx.fillText(text, canvas.width / 2, canvas.height / 2);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  const mat = new THREE.SpriteMaterial({
    map: tex,
    transparent: true,
    depthTest: false,
    depthWrite: false,
  });
  const sprite = new THREE.Sprite(mat);
  const aspect = canvas.width / canvas.height;
  sprite.scale.set(scaleHeight * aspect, scaleHeight, 1);
  return sprite;
}

function buildFloorGridAndRings(scene) {
  // Faint floor grid at y = 0 (6 m x 6 m, 0.5 m spacing)
  const grid = new THREE.GridHelper(6.0, 12, 0x263244, 0x151c27);
  grid.position.set(0, 0, -1.5);
  if (Array.isArray(grid.material)) {
    grid.material.forEach((m) => {
      m.transparent = true;
      m.opacity = 0.55;
    });
  } else {
    grid.material.transparent = true;
    grid.material.opacity = 0.55;
  }
  scene.add(grid);

  // Distance rings every 0.5 m centered on the camera origin (0, 0, 0)
  const ringMat = new THREE.LineBasicMaterial({
    color: 0x334761,
    transparent: true,
    opacity: 0.65,
  });
  const radii = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
  const segments = 96;
  for (const r of radii) {
    const pts = [];
    for (let i = 0; i <= segments; i++) {
      const a = (i / segments) * Math.PI * 2;
      pts.push(new THREE.Vector3(Math.cos(a) * r, 0.002, Math.sin(a) * r));
    }
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    const ring = new THREE.Line(geo, ringMat);
    scene.add(ring);

    const lbl = makeTextSprite(`${r.toFixed(1)}m`, '#6c829f', 22, 0.07);
    lbl.position.set(0.06, 0.02, -r);
    scene.add(lbl);
  }
}

function buildOriginAxes(scene) {
  const len = 0.65;
  const axes = new THREE.Group();

  const makeAxis = (to, hex) => {
    const geo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0.004, 0),
      to,
    ]);
    return new THREE.Line(
      geo,
      new THREE.LineBasicMaterial({ color: hex, transparent: true, opacity: 0.85 })
    );
  };

  // +X right (red), +Y up (green), -Z forward (blue)
  axes.add(makeAxis(new THREE.Vector3(len, 0.004, 0), 0xef4444));
  axes.add(makeAxis(new THREE.Vector3(0, len, 0), 0x22c55e));
  axes.add(makeAxis(new THREE.Vector3(0, 0.004, -len), 0x38bdf8));

  const lx = makeTextSprite('+X', '#f87171', 22, 0.075);
  lx.position.set(len + 0.08, 0.02, 0);
  axes.add(lx);

  const ly = makeTextSprite('+Y', '#4ade80', 22, 0.075);
  ly.position.set(0, len + 0.07, 0);
  axes.add(ly);

  const lz = makeTextSprite('-Z (fwd)', '#38bdf8', 22, 0.075);
  lz.position.set(0, 0.02, -(len + 0.14));
  axes.add(lz);

  scene.add(axes);
}

function buildCameraRig(scene) {
  // Hierarchy matches p_world = Ry(pan) * Rx(tilt) * p_cam (tilt first, then pan)
  const panGroup = new THREE.Group();
  panGroup.name = 'camera-pan-group';
  const tiltGroup = new THREE.Group();
  tiltGroup.name = 'camera-tilt-group';
  panGroup.add(tiltGroup);

  // Small camera body at origin looking down -Z
  const bodyMat = new THREE.MeshStandardMaterial({
    color: 0x334155,
    roughness: 0.45,
    metalness: 0.35,
  });
  const body = new THREE.Mesh(new THREE.BoxGeometry(0.065, 0.042, 0.042), bodyMat);
  tiltGroup.add(body);

  const lensMat = new THREE.MeshStandardMaterial({
    color: 0x4ea8de,
    roughness: 0.25,
    metalness: 0.6,
  });
  const lens = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.016, 0.018, 20), lensMat);
  lens.rotation.x = Math.PI / 2;
  lens.position.set(0, 0, -0.028);
  tiltGroup.add(lens);

  // Pi Camera 3 Wide view cone (102 deg H x 67 deg V) extending along -Z
  const depth = 2.0;
  const halfW = Math.tan(THREE.MathUtils.degToRad(102 * 0.5)) * depth;
  const halfH = Math.tan(THREE.MathUtils.degToRad(67 * 0.5)) * depth;

  const apex = new THREE.Vector3(0, 0, 0);
  const tl = new THREE.Vector3(-halfW, halfH, -depth);
  const tr = new THREE.Vector3(halfW, halfH, -depth);
  const br = new THREE.Vector3(halfW, -halfH, -depth);
  const bl = new THREE.Vector3(-halfW, -halfH, -depth);

  const edgePts = [
    apex, tl, apex, tr, apex, br, apex, bl,
    tl, tr, tr, br, br, bl, bl, tl,
  ];
  const frustumGeo = new THREE.BufferGeometry().setFromPoints(edgePts);
  const frustumLines = new THREE.LineSegments(
    frustumGeo,
    new THREE.LineBasicMaterial({ color: 0x4ea8de, transparent: true, opacity: 0.32 })
  );
  tiltGroup.add(frustumLines);

  // Ultra-faint translucent frustum walls
  const conePositions = new Float32Array([
    apex.x, apex.y, apex.z, tl.x, tl.y, tl.z, tr.x, tr.y, tr.z,
    apex.x, apex.y, apex.z, tr.x, tr.y, tr.z, br.x, br.y, br.z,
    apex.x, apex.y, apex.z, br.x, br.y, br.z, bl.x, bl.y, bl.z,
    apex.x, apex.y, apex.z, bl.x, bl.y, bl.z, tl.x, tl.y, tl.z,
  ]);
  const coneGeo = new THREE.BufferGeometry();
  coneGeo.setAttribute('position', new THREE.BufferAttribute(conePositions, 3));
  coneGeo.computeVertexNormals();
  const coneMesh = new THREE.Mesh(
    coneGeo,
    new THREE.MeshBasicMaterial({
      color: 0x4ea8de,
      transparent: true,
      opacity: 0.04,
      side: THREE.DoubleSide,
      depthWrite: false,
    })
  );
  tiltGroup.add(coneMesh);

  scene.add(panGroup);
  return { panGroup, tiltGroup };
}

export function createView3D(containerEl, hudEls = {}) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x000000);

  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.domElement.style.width = '100%';
  renderer.domElement.style.height = '100%';
  renderer.domElement.style.display = 'block';
  containerEl.appendChild(renderer.domElement);

  const camera = new THREE.PerspectiveCamera(52, 16 / 9, 0.02, 40.0);
  camera.position.copy(DEFAULT_CAM_POS);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.minDistance = 0.35;
  controls.maxDistance = 8.0;
  controls.target.copy(DEFAULT_CAM_TARGET);
  controls.update();

  // Soft studio lighting for yellow spheres
  scene.add(new THREE.AmbientLight(0xffffff, 0.65));
  scene.add(new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.45));
  const keyLight = new THREE.DirectionalLight(0xffffff, 1.05);
  keyLight.position.set(1.8, 3.2, 1.5);
  scene.add(keyLight);

  buildFloorGridAndRings(scene);
  buildOriginAxes(scene);
  const rig = buildCameraRig(scene);

  // Live 3D yellow ball entities + vertical drop-lines + floor rings + camera sightline ray
  const ballGroup = new THREE.Group();
  scene.add(ballGroup);

  const sharedSphereGeo = new THREE.SphereGeometry(0.045, 28, 20);
  const sharedRingGeo = new THREE.RingGeometry(0.055, 0.072, 32);
  sharedRingGeo.rotateX(-Math.PI / 2);

  const rayPositions = new Float32Array([0, 0, 0, 0, 0, -1]);
  const rayGeo = new THREE.BufferGeometry();
  rayGeo.setAttribute('position', new THREE.BufferAttribute(rayPositions, 3));
  const sightline = new THREE.Line(
    rayGeo,
    new THREE.LineBasicMaterial({ color: 0xffe600, transparent: true, opacity: 0.72 })
  );
  sightline.visible = false;
  scene.add(sightline);

  const ballEntries = new Map(); // id -> { group, sphere, mat, floorRing, dropLine, dropGeo, label, labelText, targetPos, currentPos, locked }

  function createBallEntry(id) {
    const group = new THREE.Group();
    const mat = new THREE.MeshStandardMaterial({
      color: 0xeaff00,
      emissive: 0x99aa00,
      emissiveIntensity: 0.55,
      roughness: 0.32,
      metalness: 0.08,
    });
    const sphere = new THREE.Mesh(sharedSphereGeo, mat);
    group.add(sphere);

    const floorRing = new THREE.Mesh(
      sharedRingGeo,
      new THREE.MeshBasicMaterial({ color: 0xeaff00, transparent: true, opacity: 0.75, side: THREE.DoubleSide })
    );
    group.add(floorRing);

    const dropGeo = new THREE.BufferGeometry();
    dropGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, 0, 0, 0, 0, 0]), 3));
    const dropLine = new THREE.Line(
      dropGeo,
      new THREE.LineBasicMaterial({ color: 0xeaff00, transparent: true, opacity: 0.55 })
    );
    group.add(dropLine);

    const label = makeTextSprite(`${id}`, '#f7ff6b', 24, 0.095);
    group.add(label);

    ballGroup.add(group);
    return {
      group,
      sphere,
      mat,
      floorRing,
      dropLine,
      dropGeo,
      label,
      labelText: id,
      targetPos: new THREE.Vector3(0, 0.1, -1),
      currentPos: null,
      locked: false,
    };
  }

  function updateEntryVisuals(entry, pos) {
    entry.sphere.position.copy(pos);
    entry.floorRing.position.set(pos.x, 0.004, pos.z);
    entry.label.position.set(pos.x, pos.y + 0.11, pos.z);

    const arr = entry.dropGeo.attributes.position.array;
    arr[0] = pos.x;
    arr[1] = pos.y;
    arr[2] = pos.z;
    arr[3] = pos.x;
    arr[4] = 0.004;
    arr[5] = pos.z;
    entry.dropGeo.attributes.position.needsUpdate = true;
  }

  let primaryBallId = null;

  function setBalls(balls = [], lockedId = null) {
    const activeIds = new Set();
    primaryBallId = null;

    for (const b of balls) {
      if (b.x_m == null || b.y_m == null || b.z_m == null) continue;
      const id = String(b.id || 'YELLOW');
      activeIds.add(id);

      const isLocked = lockedId != null && id === String(lockedId);
      if (isLocked || primaryBallId === null) {
        primaryBallId = id;
      }

      let entry = ballEntries.get(id);
      if (!entry) {
        entry = createBallEntry(id);
        ballEntries.set(id, entry);
      }

      // Lift slightly (+0.22m camera height above floor) so balls hover cleanly over the floor grid
      const worldY = Math.max(0.05, Number(b.y_m) + 0.22);
      entry.targetPos.set(Number(b.x_m), worldY, Number(b.z_m));
      if (entry.currentPos === null) {
        entry.currentPos = entry.targetPos.clone();
        updateEntryVisuals(entry, entry.currentPos);
      }

      entry.locked = isLocked;
      if (isLocked) {
        entry.mat.color.setHex(0x4ade80);
        entry.mat.emissive.setHex(0x16a34a);
        entry.floorRing.material.color.setHex(0x4ade80);
        entry.dropLine.material.color.setHex(0x4ade80);
      } else {
        entry.mat.color.setHex(0xeaff00);
        entry.mat.emissive.setHex(0x99aa00);
        entry.floorRing.material.color.setHex(0xeaff00);
        entry.dropLine.material.color.setHex(0xeaff00);
      }

      const depthVal = b.depth_m != null ? Number(b.depth_m).toFixed(2) : Math.abs(Number(b.z_m)).toFixed(2);
      const nextLabel = `${isLocked ? 'LOCK ' : ''}${depthVal}m`;
      if (entry.labelText !== nextLabel) {
        entry.group.remove(entry.label);
        entry.label.material.map?.dispose();
        entry.label.material.dispose();
        entry.label = makeTextSprite(nextLabel, isLocked ? '#86efac' : '#f7ff6b', 24, 0.095);
        entry.labelText = nextLabel;
        entry.group.add(entry.label);
        updateEntryVisuals(entry, entry.currentPos);
      }
    }

    for (const [id, entry] of ballEntries.entries()) {
      if (!activeIds.has(id)) {
        ballGroup.remove(entry.group);
        entry.dropGeo.dispose();
        entry.mat.dispose();
        entry.floorRing.material.dispose();
        entry.dropLine.material.dispose();
        entry.label.material.map?.dispose();
        entry.label.material.dispose();
        ballEntries.delete(id);
      }
    }

    if (hudEls.empty) {
      hudEls.empty.style.display = activeIds.size > 0 ? 'none' : 'block';
    }
  }

  let visible = false;
  let rafId = 0;
  let frameCount = 0;
  let fpsTimer = performance.now();
  let renderFps = 0;

  function resize() {
    const w = Math.max(1, containerEl.clientWidth);
    const h = Math.max(1, containerEl.clientHeight);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
  }

  function resetView() {
    camera.position.copy(DEFAULT_CAM_POS);
    controls.target.copy(DEFAULT_CAM_TARGET);
    controls.update();
  }

  function setCameraAngles(panDeg, tiltDeg) {
    // Three.js camera looks down -Z; +panDeg (turn right) = negative rotation around +Y
    rig.panGroup.rotation.y = -THREE.MathUtils.degToRad(Number(panDeg) || 0);
    rig.tiltGroup.rotation.x = THREE.MathUtils.degToRad(Number(tiltDeg) || 0);
  }

  function updateHud({
    ballCount = 0,
    xyzText = '--',
    updateHz = 0.0,
    latencyMs = null,
    connStatus = 'Standby',
  } = {}) {
    if (hudEls.count) hudEls.count.textContent = String(ballCount);
    if (hudEls.xyz) hudEls.xyz.textContent = xyzText;
    if (hudEls.rate) hudEls.rate.textContent = `${Number(updateHz).toFixed(1)} Hz (${renderFps.toFixed(0)} fps)`;
    if (hudEls.latency) hudEls.latency.textContent = latencyMs == null ? '-- ms' : `${Math.round(latencyMs)} ms`;
    if (hudEls.conn) hudEls.conn.textContent = connStatus;
    if (hudEls.empty) hudEls.empty.style.display = ballCount > 0 ? 'none' : 'block';
  }

  function animate(now) {
    rafId = requestAnimationFrame(animate);
    if (!visible) return;

    // Smoothly interpolate 3D yellow spheres & update sightline ray to primary/locked ball
    let rayTarget = null;
    for (const [id, entry] of ballEntries.entries()) {
      if (entry.currentPos) {
        entry.currentPos.lerp(entry.targetPos, 0.35);
        updateEntryVisuals(entry, entry.currentPos);
        if (id === primaryBallId) {
          rayTarget = entry.currentPos;
        }
      }
    }
    if (rayTarget) {
      const rArr = rayGeo.attributes.position.array;
      rArr[0] = 0;
      rArr[1] = 0.08;
      rArr[2] = 0;
      rArr[3] = rayTarget.x;
      rArr[4] = rayTarget.y;
      rArr[5] = rayTarget.z;
      rayGeo.attributes.position.needsUpdate = true;
      sightline.visible = true;
    } else {
      sightline.visible = false;
    }

    controls.update();
    renderer.render(scene, camera);

    frameCount += 1;
    if (now - fpsTimer >= 1000) {
      renderFps = (frameCount * 1000) / (now - fpsTimer);
      frameCount = 0;
      fpsTimer = now;
      if (hudEls.rate) {
        const cur = hudEls.rate.dataset.updateHz || '0.0';
        hudEls.rate.textContent = `${cur} Hz (${renderFps.toFixed(0)} fps)`;
      }
    }
  }

  const ro = new ResizeObserver(() => {
    if (visible) resize();
  });
  ro.observe(containerEl);

  function setVisible(isVisible) {
    visible = Boolean(isVisible);
    if (visible) {
      resize();
      if (!rafId) rafId = requestAnimationFrame(animate);
    }
  }

  updateHud({
    ballCount: 0,
    xyzText: '--',
    updateHz: 0.0,
    latencyMs: null,
    connStatus: 'Standby',
  });

  return {
    scene,
    camera,
    controls,
    rig,
    setVisible,
    resize,
    resetView,
    setCameraAngles,
    setBalls,
    updateHud,
  };
}
