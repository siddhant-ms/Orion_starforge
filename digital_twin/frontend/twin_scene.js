/**
 * Taurus Real-Time 3D Digital Twin — Standalone Three.js Scene Module
 *
 * Designed as an independent, embeddable block (`DigitalTwinViewport`) that
 * renders at 60 FPS in a pure black void using numbers-only WebSocket state:
 *   - Real-scale 3D object mesh with 60 FPS interpolation & dropout fade
 *   - Reused-buffer GPU particle streamlines opposite velocity (adaptive count)
 *   - Reused-buffer fading ribbon trail colored by Google Turbo speed colormap
 *   - 3D velocity vector arrow & UnrealBloomPass post-processing
 *   - Hierarchical pan-tilt camera rig & view frustum (camera->tilt->pan->base->world)
 *   - Orbit, Follow, and Top-Down camera views
 */

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";

/** Google Turbo colormap polynomial approximation (t in [0, 1] -> [r, g, b]) */
export function turboColor(t, out = [0, 0, 0]) {
  const x = Math.max(0, Math.min(1, t));
  const r = Math.max(0, Math.min(1, 0.13572138 + x * (4.6153926 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))))));
  const g = Math.max(0, Math.min(1, 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))))));
  const b = Math.max(0, Math.min(1, 0.1066733 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))))));
  out[0] = r;
  out[1] = g;
  out[2] = b;
  return out;
}

const STREAMLINE_VERTEX_SHADER = /* glsl */ `
  attribute float aAlpha;
  attribute float aSize;
  attribute vec3 aColor;
  varying float vAlpha;
  varying vec3 vColor;

  void main() {
    vAlpha = aAlpha;
    vColor = aColor;
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    float dist = max(0.35, -mvPos.z);
    gl_PointSize = clamp(aSize * (280.0 / dist), 1.5, 22.0);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const STREAMLINE_FRAGMENT_SHADER = /* glsl */ `
  varying float vAlpha;
  varying vec3 vColor;

  void main() {
    vec2 uv = gl_PointCoord - vec2(0.5);
    float d2 = dot(uv, uv);
    if (d2 > 0.25) discard;
    float glow = exp(-d2 * 14.0);
    gl_FragColor = vec4(vColor, vAlpha * glow);
  }
`;

const RIBBON_VERTEX_SHADER = /* glsl */ `
  attribute float aAlpha;
  attribute vec3 aColor;
  varying float vAlpha;
  varying vec3 vColor;

  void main() {
    vAlpha = aAlpha;
    vColor = aColor;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const RIBBON_FRAGMENT_SHADER = /* glsl */ `
  varying float vAlpha;
  varying vec3 vColor;

  void main() {
    if (vAlpha <= 0.005) discard;
    gl_FragColor = vec4(vColor, vAlpha);
  }
`;

export class DigitalTwinViewport {
  constructor(container, config = {}) {
    this.container = container;
    this.config = config;

    const vis = config.visuals || {};
    this.maxParticles = vis.max_particles || 1400;
    this.minParticles = vis.min_particles || 320;
    this.activeParticleCap = this.maxParticles;
    this.trailMaxPoints = vis.trail_points || 90;
    this.speedColorMax = vis.speed_color_max_mps || 3.0;

    this.viewMode = "orbit"; // "orbit" | "follow" | "top"
    this.renderFps = 60;
    this._fpsFrames = 0;
    this._fpsLastT = performance.now();

    // Latest network state for 60 FPS interpolation
    this._netTargetPos = new THREE.Vector3(0, 0.5, -1.5);
    this._netVel = new THREE.Vector3(0, 0, 0);
    this._netStatus = "TRACKING";
    this._netConfidence = 1.0;
    this._netRadius = (config.object?.diameter_m || 0.0762) / 2;
    this._netLastRecvMs = performance.now();
    this._netPanDeg = 0;
    this._netTiltDeg = 0;
    this._hasNetData = false;

    // Interpolated render state
    this.objPos = new THREE.Vector3(0, 0.5, -1.5);
    this.objVel = new THREE.Vector3(0, 0, 0);
    this.rigPanDeg = 0;
    this.rigTiltDeg = 0;

    // Reusable scratch vectors (zero per-frame allocations)
    this._tmpA = new THREE.Vector3();
    this._tmpB = new THREE.Vector3();
    this._tmpC = new THREE.Vector3();
    this._tmpSide = new THREE.Vector3();
    this._tmpUp = new THREE.Vector3(0, 1, 0);
    this._tmpRight = new THREE.Vector3();
    this._tmpOrtho = new THREE.Vector3();
    this._tmpRgb = [0, 0, 0];

    this._initRendererAndScene();
    this._initReferenceEnvironment();
    this._initPanTiltRig();
    this._initTrackedObject();
    this._initVelocityArrow();
    this._initSpeedRibbon();
    this._initGpuStreamlines();

    this._resizeObserver = new ResizeObserver(() => this.resize());
    this._resizeObserver.observe(this.container);
    this.resize();

    this._lastFrameMs = performance.now();
    this._rafId = null;
  }

  _initRendererAndScene() {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x000000);

    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    this.camera = new THREE.PerspectiveCamera(52, w / h, 0.03, 40);
    this.camera.position.set(1.85, 1.35, 1.35);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: "high-performance",
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(w, h);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.container.appendChild(this.renderer.domElement);

    // Subtle bloom post-processing
    const vis = this.config.visuals || {};
    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloomPass = new UnrealBloomPass(
      new THREE.Vector2(w, h),
      vis.bloom_strength ?? 0.65,
      vis.bloom_radius ?? 0.45,
      vis.bloom_threshold ?? 0.25
    );
    this.composer.addPass(this.bloomPass);
    this.composer.addPass(new OutputPass());

    // Orbit controls
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.target.set(0, 0.45, -1.3);
    this.controls.minDistance = 0.25;
    this.controls.maxDistance = 12.0;

    // Minimal crisp lighting in the black void
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.42));
    const key = new THREE.DirectionalLight(0xffffff, 1.35);
    key.position.set(2.5, 4.0, 2.0);
    this.scene.add(key);
    const rim = new THREE.DirectionalLight(0x38bdf8, 0.55);
    rim.position.set(-2.5, 1.2, -3.5);
    this.scene.add(rim);
  }

  _initReferenceEnvironment() {
    // Faint metric floor grid (6m x 6m, 0.25m subdivisions) at y = 0
    const minorGrid = new THREE.GridHelper(6, 24, 0x162230, 0x0d151e);
    minorGrid.position.set(0, 0, -1.5);
    minorGrid.material.transparent = true;
    minorGrid.material.opacity = 0.55;
    this.scene.add(minorGrid);

    // 1-meter accent rings on floor around rig base
    [1.0, 2.0, 3.0].forEach((r) => {
      const pts = [];
      const segs = 72;
      for (let i = 0; i <= segs; i++) {
        const a = (i / segs) * Math.PI * 2;
        pts.push(new THREE.Vector3(Math.cos(a) * r, 0.002, Math.sin(a) * r));
      }
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      const mat = new THREE.LineBasicMaterial({
        color: r === 1.0 ? 0x1e3a52 : 0x122230,
        transparent: true,
        opacity: 0.55,
      });
      this.scene.add(new THREE.Line(geo, mat));
    });

    // Subtle metric world axes at origin (0.35 m)
    const axes = new THREE.AxesHelper(0.35);
    axes.position.set(0, 0.003, 0);
    this.scene.add(axes);
  }

  _initPanTiltRig() {
    // Full kinematic chain: world -> base -> pan -> tilt -> camera
    const kin = this.config.rig_kinematics || {};
    const b2p = kin.base_to_pan_m || [0, 0.04, 0];
    const p2t = kin.pan_to_tilt_m || [0, 0.035, 0];
    const t2c = kin.tilt_to_camera_m || [0, 0.02, 0.025];

    this.rigBaseGroup = new THREE.Group();
    this.scene.add(this.rigBaseGroup);

    // Base plinth (represents Pi / future RC car mount)
    const baseMesh = new THREE.Mesh(
      new THREE.CylinderGeometry(0.048, 0.056, 0.036, 24),
      new THREE.MeshStandardMaterial({ color: 0x1d2633, metalness: 0.5, roughness: 0.4 })
    );
    baseMesh.position.set(0, 0.018, 0);
    this.rigBaseGroup.add(baseMesh);

    // Pan group
    this.rigPanGroup = new THREE.Group();
    this.rigPanGroup.position.set(b2p[0], b2p[1], b2p[2]);
    this.rigBaseGroup.add(this.rigPanGroup);

    const panBody = new THREE.Mesh(
      new THREE.BoxGeometry(0.032, 0.034, 0.024),
      new THREE.MeshStandardMaterial({ color: 0x26384d, metalness: 0.3, roughness: 0.5 })
    );
    panBody.position.set(0, 0.017, 0);
    this.rigPanGroup.add(panBody);

    // Tilt group
    this.rigTiltGroup = new THREE.Group();
    this.rigTiltGroup.position.set(p2t[0], p2t[1], p2t[2]);
    this.rigPanGroup.add(this.rigTiltGroup);

    // Camera group
    this.rigCameraGroup = new THREE.Group();
    this.rigCameraGroup.position.set(t2c[0], t2c[1], -t2c[2]);
    this.rigTiltGroup.add(this.rigCameraGroup);

    // Pi Camera Module 3 board + lens barrel
    const camBoard = new THREE.Mesh(
      new THREE.BoxGeometry(0.032, 0.028, 0.012),
      new THREE.MeshStandardMaterial({ color: 0x0f5132, metalness: 0.2, roughness: 0.6 })
    );
    this.rigCameraGroup.add(camBoard);

    const lens = new THREE.Mesh(
      new THREE.CylinderGeometry(0.009, 0.011, 0.014, 20),
      new THREE.MeshStandardMaterial({ color: 0x0a0d12, metalness: 0.7, roughness: 0.2 })
    );
    lens.rotation.x = Math.PI / 2;
    lens.position.set(0, 0, -0.011);
    this.rigCameraGroup.add(lens);

    // View Frustum Cone (matches 16:9 Pi Cam 3 Wide FOV)
    this._buildFrustumCone(
      this.config.camera?.fov_vertical_deg || 67.0,
      (this.config.camera?.width || 1280) / (this.config.camera?.height || 720),
      2.6
    );
  }

  _buildFrustumCone(fovVDeg, aspect, depth) {
    const halfH = Math.tan(THREE.MathUtils.degToRad(fovVDeg * 0.5)) * depth;
    const halfW = halfH * aspect;

    const apex = new THREE.Vector3(0, 0, 0);
    const tl = new THREE.Vector3(-halfW, halfH, -depth);
    const tr = new THREE.Vector3(halfW, halfH, -depth);
    const br = new THREE.Vector3(halfW, -halfH, -depth);
    const bl = new THREE.Vector3(-halfW, -halfH, -depth);

    // Wireframe frustum edges
    const edgePts = [
      apex, tl, apex, tr, apex, br, apex, bl,
      tl, tr, tr, br, br, bl, bl, tl,
    ];
    const edgeGeo = new THREE.BufferGeometry().setFromPoints(edgePts);
    const edgeMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.34,
    });
    this.rigCameraGroup.add(new THREE.LineSegments(edgeGeo, edgeMat));

    // Faint translucent side planes
    const planeGeo = new THREE.BufferGeometry().setFromPoints([
      apex, tl, tr,
      apex, tr, br,
      apex, br, bl,
      apex, bl, tl,
    ]);
    const planeMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.04,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    this.rigCameraGroup.add(new THREE.Mesh(planeGeo, planeMat));

    // Optical center ray
    const rayGeo = new THREE.BufferGeometry().setFromPoints([apex, new THREE.Vector3(0, 0, -depth)]);
    const rayMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.22,
    });
    this.rigCameraGroup.add(new THREE.Line(rayGeo, rayMat));
  }

  _initTrackedObject() {
    const colorHex = this.config.object?.color_hex || "#ffe600";
    this.objMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(colorHex),
      emissive: new THREE.Color(colorHex),
      emissiveIntensity: 0.32,
      roughness: 0.26,
      metalness: 0.08,
      transparent: true,
      opacity: 1.0,
    });
    this.objMesh = new THREE.Mesh(new THREE.SphereGeometry(1, 32, 32), this.objMat);
    this.objMesh.scale.setScalar(this._netRadius);
    this.scene.add(this.objMesh);

    // Subtle vertical drop-line to y = 0 floor for instant 3D height reading
    this._dropPositions = new Float32Array(6);
    const dropGeo = new THREE.BufferGeometry();
    dropGeo.setAttribute("position", new THREE.BufferAttribute(this._dropPositions, 3));
    this.dropLine = new THREE.Line(
      dropGeo,
      new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.28 })
    );
    this.scene.add(this.dropLine);

    this.floorDot = new THREE.Mesh(
      new THREE.RingGeometry(0.018, 0.032, 28),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8, side: THREE.DoubleSide, transparent: true, opacity: 0.4 })
    );
    this.floorDot.rotation.x = -Math.PI / 2;
    this.scene.add(this.floorDot);
  }

  _initVelocityArrow() {
    this.velArrowGroup = new THREE.Group();
    this.velArrowMat = new THREE.MeshBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.92 });
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.0055, 0.0055, 1, 12), this.velArrowMat);
    shaft.position.y = 0.5;
    this.velShaft = shaft;

    const tip = new THREE.Mesh(new THREE.ConeGeometry(0.016, 0.055, 14), this.velArrowMat);
    tip.position.y = 1.0;
    this.velTip = tip;

    this.velArrowGroup.add(shaft, tip);
    this.scene.add(this.velArrowGroup);
  }

  _initSpeedRibbon() {
    // Ring buffer of trail history samples (reused fixed GPU buffers)
    this._trailHistory = [];
    this._trailSampleAccum = 0;

    const maxVerts = this.trailMaxPoints * 2;
    this._ribbonPos = new Float32Array(maxVerts * 3);
    this._ribbonCol = new Float32Array(maxVerts * 3);
    this._ribbonAlpha = new Float32Array(maxVerts);

    const indices = [];
    for (let i = 0; i < this.trailMaxPoints - 1; i++) {
      const a = i * 2;
      const b = a + 1;
      const c = a + 2;
      const d = a + 3;
      indices.push(a, b, c, b, d, c);
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(this._ribbonPos, 3).setUsage(THREE.DynamicDrawUsage));
    geo.setAttribute("aColor", new THREE.BufferAttribute(this._ribbonCol, 3).setUsage(THREE.DynamicDrawUsage));
    geo.setAttribute("aAlpha", new THREE.BufferAttribute(this._ribbonAlpha, 1).setUsage(THREE.DynamicDrawUsage));
    geo.setIndex(indices);
    geo.setDrawRange(0, 0);

    const mat = new THREE.ShaderMaterial({
      vertexShader: RIBBON_VERTEX_SHADER,
      fragmentShader: RIBBON_FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    });

    this.ribbonMesh = new THREE.Mesh(geo, mat);
    this.ribbonMesh.frustumCulled = false;
    this.scene.add(this.ribbonMesh);
  }

  _initGpuStreamlines() {
    // Pre-allocated GPU buffers for aerodynamic particle streamlines flowing opposite velocity
    const N = this.maxParticles;
    this._pPos = new Float32Array(N * 3);
    this._pVel = new Float32Array(N * 3);
    this._pCol = new Float32Array(N * 3);
    this._pAlpha = new Float32Array(N);
    this._pSize = new Float32Array(N);
    this._pAge = new Float32Array(N);
    this._pLife = new Float32Array(N);
    this._pSeed = new Float32Array(N);

    for (let i = 0; i < N; i++) {
      this._pAge[i] = Math.random();
      this._pLife[i] = 0.25 + Math.random() * 0.45;
      this._pSeed[i] = Math.random() * Math.PI * 2;
      this._pAlpha[i] = 0;
      this._pSize[i] = 1.0;
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(this._pPos, 3).setUsage(THREE.DynamicDrawUsage));
    geo.setAttribute("aColor", new THREE.BufferAttribute(this._pCol, 3).setUsage(THREE.DynamicDrawUsage));
    geo.setAttribute("aAlpha", new THREE.BufferAttribute(this._pAlpha, 1).setUsage(THREE.DynamicDrawUsage));
    geo.setAttribute("aSize", new THREE.BufferAttribute(this._pSize, 1).setUsage(THREE.DynamicDrawUsage));

    const mat = new THREE.ShaderMaterial({
      vertexShader: STREAMLINE_VERTEX_SHADER,
      fragmentShader: STREAMLINE_FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });

    this.particlePoints = new THREE.Points(geo, mat);
    this.particlePoints.frustumCulled = false;
    this.scene.add(this.particlePoints);
  }

  /** Ingest latest WebSocket state (30 Hz numbers-only payload) */
  pushState(state) {
    const obj = state.object;
    if (obj && Array.isArray(obj.pos)) {
      this._netTargetPos.set(obj.pos[0], obj.pos[1], obj.pos[2]);
      this._netVel.set(obj.vel[0], obj.vel[1], obj.vel[2]);
      this._netStatus = obj.status || "TRACKING";
      this._netConfidence = obj.confidence ?? 1.0;
      if (obj.diameter_m) {
        this._netRadius = obj.diameter_m * 0.5;
      }
      this._netLastRecvMs = performance.now();
      if (!this._hasNetData) {
        this.objPos.copy(this._netTargetPos);
        this.objVel.copy(this._netVel);
        this._hasNetData = true;
      }
    }

    const rig = state.rig;
    if (rig) {
      this._netPanDeg = rig.pan_deg ?? 0;
      this._netTiltDeg = rig.tilt_deg ?? 0;
      if (Array.isArray(rig.base_pos)) {
        this.rigBaseGroup.position.set(rig.base_pos[0], rig.base_pos[1], rig.base_pos[2]);
      }
      if (Array.isArray(rig.base_quat)) {
        this.rigBaseGroup.quaternion.set(
          rig.base_quat[0],
          rig.base_quat[1],
          rig.base_quat[2],
          rig.base_quat[3]
        );
      }
    }
  }

  setViewMode(mode) {
    if (!["orbit", "follow", "top"].includes(mode)) return;
    this.viewMode = mode;
    if (mode === "orbit") {
      this.controls.enabled = true;
      this.camera.position.set(1.85, 1.35, 1.35);
      this.controls.target.set(0, 0.45, -1.3);
      this.controls.update();
    } else if (mode === "top") {
      this.controls.enabled = false;
    } else if (mode === "follow") {
      this.controls.enabled = false;
    }
  }

  clearTrail() {
    this._trailHistory.length = 0;
    this.ribbonMesh.geometry.setDrawRange(0, 0);
  }

  resize() {
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    this.composer.setSize(w, h);
    this.bloomPass.setSize(w, h);
  }

  start() {
    if (this._rafId !== null) return;
    this._lastFrameMs = performance.now();
    const tick = (nowMs) => {
      this._rafId = requestAnimationFrame(tick);
      this._step(nowMs);
    };
    this._rafId = requestAnimationFrame(tick);
  }

  stop() {
    if (this._rafId !== null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
  }

  _step(nowMs) {
    const dt = Math.min(0.05, Math.max(0.001, (nowMs - this._lastFrameMs) / 1000));
    this._lastFrameMs = nowMs;

    // Render FPS & adaptive GPU particle budget
    this._fpsFrames++;
    if (nowMs - this._fpsLastT >= 500) {
      this.renderFps = (this._fpsFrames * 1000) / (nowMs - this._fpsLastT);
      this._fpsFrames = 0;
      this._fpsLastT = nowMs;
      if (this.renderFps < 50) {
        this.activeParticleCap = Math.max(this.minParticles, Math.floor(this.activeParticleCap * 0.85));
      } else if (this.renderFps > 57) {
        this.activeParticleCap = Math.min(this.maxParticles, Math.floor(this.activeParticleCap * 1.06));
      }
    }

    // 1. Interpolate 3D object state smoothly at 60 FPS between 30 Hz WS packets
    const sinceRecvS = Math.min(0.08, Math.max(0, (nowMs - this._netLastRecvMs) / 1000));
    this._tmpA.copy(this._netTargetPos).addScaledVector(this._netVel, sinceRecvS * 0.65);
    const lerpFactor = 1 - Math.exp(-24 * dt);
    this.objPos.lerp(this._tmpA, lerpFactor);
    this.objVel.lerp(this._netVel, 1 - Math.exp(-18 * dt));

    const speed = this.objVel.length();
    const isLost = this._netStatus === "LOST";
    const visAlpha = isLost ? 0.0 : Math.max(0.15, this._netConfidence);

    // 2. Update object mesh, floor drop-line & shadow ring
    this.objMesh.visible = !isLost;
    this.objMesh.scale.setScalar(this._netRadius);
    this.objMesh.position.copy(this.objPos);
    this.objMat.opacity = visAlpha;
    this.objMat.emissiveIntensity = this._netStatus === "PREDICTING" ? 0.14 : 0.34;

    this.dropLine.visible = !isLost;
    this.floorDot.visible = !isLost;
    if (!isLost) {
      this._dropPositions[0] = this.objPos.x;
      this._dropPositions[1] = this.objPos.y;
      this._dropPositions[2] = this.objPos.z;
      this._dropPositions[3] = this.objPos.x;
      this._dropPositions[4] = 0.003;
      this._dropPositions[5] = this.objPos.z;
      this.dropLine.geometry.attributes.position.needsUpdate = true;
      this.floorDot.position.set(this.objPos.x, 0.004, this.objPos.z);
    }

    // 3. Update pan-tilt camera rig hierarchy
    const rigLerp = 1 - Math.exp(-20 * dt);
    this.rigPanDeg += (this._netPanDeg - this.rigPanDeg) * rigLerp;
    this.rigTiltDeg += (this._netTiltDeg - this.rigTiltDeg) * rigLerp;
    this.rigPanGroup.rotation.y = THREE.MathUtils.degToRad(-this.rigPanDeg);
    this.rigTiltGroup.rotation.x = THREE.MathUtils.degToRad(this.rigTiltDeg);

    // 4. Update 3D velocity vector arrow
    if (!isLost && speed > 0.06) {
      this.velArrowGroup.visible = true;
      this.velArrowGroup.position.copy(this.objPos);
      this._tmpB.copy(this.objVel).normalize();
      this.velArrowGroup.quaternion.setFromUnitVectors(this._tmpUp, this._tmpB);

      const arrowLen = Math.min(0.75, 0.08 + speed * 0.19);
      this.velShaft.scale.set(1, arrowLen, 1);
      this.velShaft.position.y = arrowLen * 0.5;
      this.velTip.position.y = arrowLen + 0.02;

      turboColor(speed / this.speedColorMax, this._tmpRgb);
      this.velArrowMat.color.setRGB(this._tmpRgb[0], this._tmpRgb[1], this._tmpRgb[2]);
      this.velArrowMat.opacity = 0.9 * visAlpha;
    } else {
      this.velArrowGroup.visible = false;
    }

    // 5. Update Turbo-colored fading speed ribbon trail (zero allocations)
    this._updateRibbon(dt, speed, isLost, visAlpha);

    // 6. Update GPU particle streamlines flowing opposite velocity
    this._updateStreamlines(dt, nowMs * 0.001, speed, isLost, visAlpha);

    // 7. Update active camera view
    this._updateCameraView(dt);

    // 8. Render with bloom
    this.composer.render();
  }

  _updateRibbon(dt, speed, isLost, visAlpha) {
    this._trailSampleAccum += dt;
    if (!isLost && this._trailSampleAccum >= 0.014) {
      this._trailSampleAccum = 0;
      if (this._trailHistory.length >= this.trailMaxPoints) {
        const recycled = this._trailHistory.shift();
        recycled.x = this.objPos.x;
        recycled.y = this.objPos.y;
        recycled.z = this.objPos.z;
        recycled.speed = speed;
        this._trailHistory.push(recycled);
      } else {
        this._trailHistory.push({
          x: this.objPos.x,
          y: this.objPos.y,
          z: this.objPos.z,
          speed,
        });
      }
    } else if (isLost && this._trailHistory.length > 0 && this._trailSampleAccum >= 0.025) {
      this._trailSampleAccum = 0;
      this._trailHistory.shift();
    }

    const count = this._trailHistory.length;
    if (count < 2) {
      this.ribbonMesh.geometry.setDrawRange(0, 0);
      return;
    }

    const camPos = this.camera.position;
    for (let i = 0; i < count; i++) {
      const pt = this._trailHistory[i];
      const frac = i / (count - 1); // 0 = oldest tail, 1 = newest head

      const prev = this._trailHistory[Math.max(0, i - 1)];
      const next = this._trailHistory[Math.min(count - 1, i + 1)];
      this._tmpA.set(next.x - prev.x, next.y - prev.y, next.z - prev.z);
      if (this._tmpA.lengthSq() < 1e-8) {
        this._tmpA.set(0, 0, -1);
      } else {
        this._tmpA.normalize();
      }

      // Billboard ribbon perpendicular to camera view direction
      this._tmpB.set(camPos.x - pt.x, camPos.y - pt.y, camPos.z - pt.z).normalize();
      this._tmpSide.crossVectors(this._tmpA, this._tmpB);
      if (this._tmpSide.lengthSq() < 1e-6) {
        this._tmpSide.set(1, 0, 0);
      } else {
        this._tmpSide.normalize();
      }

      const halfWidth = this._netRadius * (0.14 + 0.56 * frac);
      const vIdx = i * 2;
      const pOff = vIdx * 3;

      this._ribbonPos[pOff] = pt.x + this._tmpSide.x * halfWidth;
      this._ribbonPos[pOff + 1] = pt.y + this._tmpSide.y * halfWidth;
      this._ribbonPos[pOff + 2] = pt.z + this._tmpSide.z * halfWidth;

      this._ribbonPos[pOff + 3] = pt.x - this._tmpSide.x * halfWidth;
      this._ribbonPos[pOff + 4] = pt.y - this._tmpSide.y * halfWidth;
      this._ribbonPos[pOff + 5] = pt.z - this._tmpSide.z * halfWidth;

      turboColor(pt.speed / this.speedColorMax, this._tmpRgb);
      this._ribbonCol[pOff] = this._tmpRgb[0];
      this._ribbonCol[pOff + 1] = this._tmpRgb[1];
      this._ribbonCol[pOff + 2] = this._tmpRgb[2];
      this._ribbonCol[pOff + 3] = this._tmpRgb[0];
      this._ribbonCol[pOff + 4] = this._tmpRgb[1];
      this._ribbonCol[pOff + 5] = this._tmpRgb[2];

      const alpha = Math.pow(frac, 1.8) * 0.72 * visAlpha;
      this._ribbonAlpha[vIdx] = alpha;
      this._ribbonAlpha[vIdx + 1] = alpha;
    }

    const geo = this.ribbonMesh.geometry;
    geo.attributes.position.needsUpdate = true;
    geo.attributes.aColor.needsUpdate = true;
    geo.attributes.aAlpha.needsUpdate = true;
    geo.setDrawRange(0, (count - 1) * 6);
  }

  _updateStreamlines(dt, timeSec, speed, isLost, visAlpha) {
    // Adaptive particle count scales with both speed and FPS cap
    const speedNorm = Math.min(1.0, speed / this.speedColorMax);
    const desiredCount = isLost
      ? 0
      : Math.min(
          this.activeParticleCap,
          Math.floor(this.minParticles * 0.45 + (this.activeParticleCap - this.minParticles * 0.45) * Math.pow(speedNorm, 0.65))
        );

    const geo = this.particlePoints.geometry;
    geo.setDrawRange(0, desiredCount);
    if (desiredCount === 0) return;

    // Flow direction is opposite to object velocity (-v_hat)
    if (speed > 0.04) {
      this._tmpA.copy(this.objVel).normalize().negate();
    } else {
      this._tmpA.set(0, -1, 0);
    }

    // Orthonormal basis around flow axis for radial spawn + swirl turbulence
    if (Math.abs(this._tmpA.y) < 0.9) {
      this._tmpRight.crossVectors(this._tmpA, this._tmpUp).normalize();
    } else {
      this._tmpRight.set(1, 0, 0);
    }
    this._tmpOrtho.crossVectors(this._tmpA, this._tmpRight).normalize();

    const flowSpeed = 0.25 + speed * 1.35;
    const turbulence = 0.04 + speedNorm * 0.48;
    const baseRadius = this._netRadius * 1.15;

    turboColor(speedNorm, this._tmpRgb);
    const cr = this._tmpRgb[0] * 0.65 + 0.35;
    const cg = this._tmpRgb[1] * 0.65 + 0.35;
    const cb = this._tmpRgb[2] * 0.65 + 0.35;

    for (let i = 0; i < desiredCount; i++) {
      this._pAge[i] += dt;
      const life = this._pLife[i];
      const i3 = i * 3;

      if (this._pAge[i] >= life || this._pAlpha[i] <= 0.001) {
        // Respawn particle around leading hemisphere of the ball
        this._pAge[i] = Math.random() * 0.05;
        this._pLife[i] = (0.18 + Math.random() * 0.34) * (0.7 + 0.6 * speedNorm);

        const angle = Math.random() * Math.PI * 2;
        const radial = baseRadius * (0.35 + Math.random() * 1.15);
        const axialLead = -this._netRadius * (0.2 + Math.random() * 0.8);

        this._pPos[i3] =
          this.objPos.x +
          this._tmpA.x * axialLead +
          (this._tmpRight.x * Math.cos(angle) + this._tmpOrtho.x * Math.sin(angle)) * radial;
        this._pPos[i3 + 1] =
          this.objPos.y +
          this._tmpA.y * axialLead +
          (this._tmpRight.y * Math.cos(angle) + this._tmpOrtho.y * Math.sin(angle)) * radial;
        this._pPos[i3 + 2] =
          this.objPos.z +
          this._tmpA.z * axialLead +
          (this._tmpRight.z * Math.cos(angle) + this._tmpOrtho.z * Math.sin(angle)) * radial;

        const jitter = (0.75 + Math.random() * 0.55) * flowSpeed;
        this._pVel[i3] = this._tmpA.x * jitter;
        this._pVel[i3 + 1] = this._tmpA.y * jitter;
        this._pVel[i3 + 2] = this._tmpA.z * jitter;
      } else {
        // Advect opposite velocity with speed-scaled curl/sinusoidal wake turbulence
        const phase = this._pSeed[i] + timeSec * (4.0 + speed * 2.5);
        const swirlR = Math.sin(phase) * turbulence;
        const swirlO = Math.cos(phase * 1.17) * turbulence;

        this._pPos[i3] += (this._pVel[i3] + this._tmpRight.x * swirlR + this._tmpOrtho.x * swirlO) * dt;
        this._pPos[i3 + 1] += (this._pVel[i3 + 1] + this._tmpRight.y * swirlR + this._tmpOrtho.y * swirlO) * dt;
        this._pPos[i3 + 2] += (this._pVel[i3 + 2] + this._tmpRight.z * swirlR + this._tmpOrtho.z * swirlO) * dt;
      }

      const normAge = Math.min(1, this._pAge[i] / this._pLife[i]);
      const fadeIn = Math.min(1, normAge * 5.0);
      const fadeOut = 1.0 - normAge;
      this._pAlpha[i] = fadeIn * fadeOut * (0.28 + 0.65 * speedNorm) * visAlpha;
      this._pSize[i] = (0.65 + 1.35 * speedNorm) * (1.0 - 0.5 * normAge);

      this._pCol[i3] = cr;
      this._pCol[i3 + 1] = cg;
      this._pCol[i3 + 2] = cb;
    }

    geo.attributes.position.needsUpdate = true;
    geo.attributes.aColor.needsUpdate = true;
    geo.attributes.aAlpha.needsUpdate = true;
    geo.attributes.aSize.needsUpdate = true;
  }

  _updateCameraView(dt) {
    if (this.viewMode === "orbit") {
      this.controls.update();
      return;
    }

    const smooth = 1 - Math.exp(-6.0 * dt);
    if (this.viewMode === "follow") {
      // Glide smoothly behind & slightly above the ball
      this._tmpA.set(this.objPos.x + 0.72, Math.max(0.28, this.objPos.y + 0.36), this.objPos.z + 0.92);
      this.camera.position.lerp(this._tmpA, smooth);
      this.camera.lookAt(this.objPos);
    } else if (this.viewMode === "top") {
      this._tmpA.set(0.0, 4.4, -1.35);
      this.camera.position.lerp(this._tmpA, smooth);
      this.camera.lookAt(0.0, 0.0, -1.35);
    }
  }
}
