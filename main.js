import * as THREE from 'three/webgpu';
import {
  Fn, storage, time, instanceIndex, vec3, uniform, float,
  smoothstep, uv, positionLocal, select, color, texture
} from 'three/tsl';

const HERO_TEXTURE_PATH = './image_optimized.webp';
const CAMERA_Z = 15;
const MOUSE_PUSH_RADIUS = 3.5;
const MAX_POINTER_VELOCITY = 2.5;
const PARALLAX_MARGIN = 1.08;
const SNOW_BOUNDS = {
  halfWidth: 16,
  halfHeight: 7.5,
  minZ: 0.3,
  maxZ: 12.8
};

const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const isMobileViewport = window.innerWidth <= 768;
const particleCount = (isMobileViewport || prefersReducedMotion) ? 3500 : 8000;

let renderer, scene, camera, imageMesh;
let snowComputeNode, snowMesh, snowTexture;
let currentTexture = null;
let imageAspect = 16 / 9;
let isDisposed = false;

// GPU uniforms updated once per frame from CPU
const mousePosition = uniform(new THREE.Vector3(9999, 9999, 0));
const mouseVelocity = uniform(new THREE.Vector3(0, 0, 0));
const deltaTime = uniform(0);
const windGust = uniform(0);

// Reusable scratch objects (zero per-event allocations)
const _ndcVec = new THREE.Vector3();
const _dirVec = new THREE.Vector3();
const _worldPos = new THREE.Vector3();
const pointerNDC = { x: 0, y: 0 };
let hasPointerMoved = false;

let lastFrameTime = performance.now();

/**
 * Generates a soft organic bokeh/snowflake sprite once on the CPU so the
 * fragment shader only performs a single texture lookup instead of per-pixel noise.
 */
function createSnowflakeTexture() {
  const size = 64;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const half = size * 0.5;

  const grad = ctx.createRadialGradient(half, half, 0, half, half, half);
  grad.addColorStop(0.0, 'rgba(255, 255, 255, 1.0)');
  grad.addColorStop(0.28, 'rgba(237, 247, 250, 0.85)');
  grad.addColorStop(0.62, 'rgba(220, 240, 248, 0.25)');
  grad.addColorStop(1.0, 'rgba(220, 240, 248, 0.0)');

  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Builds the GPU compute snow simulation and instanced billboard renderer.
 * All particles live strictly in front of the hero plane (Z > 0) and within
 * the visible camera frustum for maximum visual density per GPU thread.
 */
function setupSnow() {
  const initialData = new Float32Array(particleCount * 4);
  const widthSpan = SNOW_BOUNDS.halfWidth * 2;
  const heightSpan = SNOW_BOUNDS.halfHeight * 2;
  const zSpan = SNOW_BOUNDS.maxZ - SNOW_BOUNDS.minZ;

  for (let i = 0; i < particleCount; i++) {
    const base = i * 4;
    initialData[base + 0] = (Math.random() - 0.5) * widthSpan;
    initialData[base + 1] = (Math.random() - 0.5) * heightSpan;
    initialData[base + 2] = SNOW_BOUNDS.minZ + Math.random() * zSpan;
    initialData[base + 3] = Math.random() * 0.75 + 0.45;
  }

  const particleAttribute = new THREE.StorageInstancedBufferAttribute(initialData, 4);
  const particleBuffer = storage(particleAttribute, 'vec4', particleCount);

  const FPS_REFERENCE = float(60.0);
  const frameScale = deltaTime.mul(FPS_REFERENCE);
  const cameraZNode = float(CAMERA_Z);
  const halfWidthNode = float(SNOW_BOUNDS.halfWidth);
  const fullWidthNode = float(widthSpan);
  const halfHeightNode = float(SNOW_BOUNDS.halfHeight);
  const fullHeightNode = float(heightSpan);
  const pushRadiusBase = float(MOUSE_PUSH_RADIUS);

  snowComputeNode = Fn(() => {
    const pData = particleBuffer.element(instanceIndex);
    const pos = pData.xyz.toVar();
    const idx = instanceIndex.toFloat();

    // Fall speed scaled by deltaTime for frame-rate independence
    const fallSpeed = idx.mul(31.415).sin().fract().mul(0.012).add(0.008).mul(frameScale);
    pos.y.subAssign(fallSpeed);

    // Global gust (computed once on CPU) + per-particle harmonic sway
    const swayX = time.mul(1.1).add(idx.mul(0.13)).sin().mul(0.005).mul(frameScale);
    const swayZ = time.mul(0.8).add(idx.mul(0.17)).cos().mul(0.003).mul(frameScale);
    pos.x.addAssign(windGust.mul(frameScale).add(swayX));
    pos.z.addAssign(swayZ);

    // Keep Z clamped in front of the hero image
    pos.z.assign(pos.z.clamp(float(SNOW_BOUNDS.minZ), float(SNOW_BOUNDS.maxZ)));

    // Perspective-accurate pointer projection onto each particle's depth plane
    const depthRatio = cameraZNode.sub(pos.z).div(cameraZNode);
    const mouseAtZ = mousePosition.xy.mul(depthRatio);
    const effectiveRadius = pushRadiusBase.mul(depthRatio.max(0.25));

    const deltaX = pos.x.sub(mouseAtZ.x);
    const deltaY = pos.y.sub(mouseAtZ.y);
    const distToMouse = deltaX.mul(deltaX).add(deltaY.mul(deltaY)).sqrt();

    // Guard against division by zero (prevents permanent NaN particle death)
    const safeDist = distToMouse.max(0.0001);
    const dirX = deltaX.div(safeDist);
    const dirY = deltaY.div(safeDist);

    const inRange = distToMouse.lessThan(effectiveRadius);
    const pushForce = effectiveRadius
      .sub(distToMouse)
      .mul(0.04)
      .add(mouseVelocity.length().mul(0.12))
      .mul(frameScale);

    pos.x.addAssign(select(inRange, dirX.mul(pushForce), float(0.0)));
    pos.y.addAssign(select(inRange, dirY.mul(pushForce), float(0.0)));

    // Seamless toroidal wrapping inside visible bounds
    pos.y.assign(select(pos.y.lessThan(halfHeightNode.negate()), pos.y.add(fullHeightNode), pos.y));
    pos.x.assign(select(pos.x.greaterThan(halfWidthNode), pos.x.sub(fullWidthNode), pos.x));
    pos.x.assign(select(pos.x.lessThan(halfWidthNode.negate()), pos.x.add(fullWidthNode), pos.x));

    // Single write back to storage buffer
    pData.xyz.assign(pos);
  })().compute(particleCount);

  snowTexture = createSnowflakeTexture();

  const particleGeometry = new THREE.PlaneGeometry(0.06, 0.06);
  const particleMaterial = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.FrontSide
  });

  const pData = particleBuffer.element(instanceIndex);
  const particlePos = pData.xyz;
  const particleSize = pData.w;

  // Depth-of-field bokeh scaling as flakes approach the camera
  const distToCamera = cameraZNode.sub(particlePos.z);
  const isTooClose = smoothstep(8.0, 2.0, distToCamera);
  const bokehScale = isTooClose.mul(0.9).add(1.0);
  const bokehSoftness = float(1.0).sub(isTooClose.mul(0.35));
  const finalScale = particleSize.mul(bokehScale);

  const spriteSample = texture(snowTexture, uv());

  particleMaterial.positionNode = positionLocal.mul(finalScale).add(particlePos);
  particleMaterial.colorNode = color(0xedf7fa);
  particleMaterial.opacityNode = spriteSample.a.mul(bokehSoftness).mul(0.85);

  snowMesh = new THREE.InstancedMesh(particleGeometry, particleMaterial, particleCount);
  snowMesh.frustumCulled = false;
  snowMesh.renderOrder = 10;
  scene.add(snowMesh);
}

/**
 * Scales and frames the hero sword plane responsively so it always covers
 * the viewport with parallax margin on desktop, tablet, and portrait mobile.
 */
function applyImageTransform() {
  if (!imageMesh || !camera) return;

  const vFov = THREE.MathUtils.degToRad(camera.fov);
  const frustumHeight = 2 * Math.tan(vFov / 2) * CAMERA_Z;
  const frustumWidth = frustumHeight * camera.aspect;

  const targetHeight = frustumHeight * PARALLAX_MARGIN;
  const targetWidth = frustumWidth * PARALLAX_MARGIN;

  let width = targetWidth;
  let height = width / imageAspect;

  if (height < targetHeight) {
    height = targetHeight;
    width = height * imageAspect;
  }

  imageMesh.scale.set(width, height, 1);

  // Center on mobile/tablet; gently shift right on desktop away from hero copy
  const isDesktop = window.innerWidth > 1024;
  if (isDesktop) {
    const maxSafeOffset = Math.max(0, (width - frustumWidth) * 0.42);
    const desiredOffset = Math.min(frustumWidth * 0.12, maxSafeOffset);
    imageMesh.position.set(desiredOffset, 0, 0);
  } else {
    imageMesh.position.set(0, 0, 0);
  }
}

async function init() {
  const container = document.getElementById('canvas-container');
  if (!container) return;

  try {
    renderer = new THREE.WebGPURenderer({ antialias: true, powerPreference: 'high-performance' });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.toneMapping = THREE.NoToneMapping;

    container.appendChild(renderer.domElement);

    scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0a0c10);

    camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 100);
    camera.position.set(0, 0, CAMERA_Z);
    camera.lookAt(0, 0, 0);

    setupSnow();

    const textureLoader = new THREE.TextureLoader();
    const [, loadedTexture] = await Promise.all([
      renderer.init(),
      textureLoader.loadAsync(HERO_TEXTURE_PATH)
    ]);

    if (isDisposed) {
      loadedTexture.dispose();
      return;
    }

    loadedTexture.colorSpace = THREE.SRGBColorSpace;
    imageAspect = loadedTexture.image.width / loadedTexture.image.height;
    currentTexture = loadedTexture;

    const geometry = new THREE.PlaneGeometry(1, 1);
    const material = new THREE.MeshBasicNodeMaterial({
      map: loadedTexture,
      transparent: false
    });

    imageMesh = new THREE.Mesh(geometry, material);
    imageMesh.renderOrder = 0;
    scene.add(imageMesh);
    applyImageTransform();

    window.addEventListener('pointermove', onPointerMove, { passive: true });
    window.addEventListener('pointerdown', onPointerMove, { passive: true });
    window.addEventListener('pointerleave', resetPointer, { passive: true });
    window.addEventListener('pointercancel', resetPointer, { passive: true });
    window.addEventListener('resize', onWindowResize);
    window.addEventListener('pagehide', disposeScene);
    document.addEventListener('visibilitychange', onVisibilityChange);

    lastFrameTime = performance.now();
    document.body.classList.add('is-ready');
    renderer.setAnimationLoop(animate);
  } catch (error) {
    console.error('WebGPU initialization failed, falling back to static hero image:', error);
    document.body.classList.add('is-fallback');
  }
}

function onPointerMove(event) {
  if (!camera) return;

  const ndcX = (event.clientX / window.innerWidth) * 2 - 1;
  const ndcY = -(event.clientY / window.innerHeight) * 2 + 1;

  pointerNDC.x = ndcX;
  pointerNDC.y = ndcY;

  _ndcVec.set(ndcX, ndcY, 0.5).unproject(camera);
  _dirVec.copy(_ndcVec).sub(camera.position).normalize();

  if (Math.abs(_dirVec.z) < 1e-5) return;
  const dist = -camera.position.z / _dirVec.z;
  _worldPos.copy(camera.position).addScaledVector(_dirVec, dist);

  if (hasPointerMoved) {
    const velX = (_worldPos.x - mousePosition.value.x) * 0.25;
    const velY = (_worldPos.y - mousePosition.value.y) * 0.25;
    mouseVelocity.value.set(velX, velY, 0);

    if (mouseVelocity.value.lengthSq() > MAX_POINTER_VELOCITY * MAX_POINTER_VELOCITY) {
      mouseVelocity.value.setLength(MAX_POINTER_VELOCITY);
    }
  } else {
    mouseVelocity.value.set(0, 0, 0);
    hasPointerMoved = true;
  }

  mousePosition.value.copy(_worldPos);
}

function resetPointer() {
  hasPointerMoved = false;
  mousePosition.value.set(9999, 9999, 0);
  mouseVelocity.value.set(0, 0, 0);
  pointerNDC.x = 0;
  pointerNDC.y = 0;
}

function onWindowResize() {
  if (!camera || !renderer) return;
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  applyImageTransform();
}

function onVisibilityChange() {
  if (!document.hidden) {
    lastFrameTime = performance.now();
  }
}

function disposeScene() {
  if (isDisposed) return;
  isDisposed = true;

  window.removeEventListener('pointermove', onPointerMove);
  window.removeEventListener('pointerdown', onPointerMove);
  window.removeEventListener('pointerleave', resetPointer);
  window.removeEventListener('pointercancel', resetPointer);
  window.removeEventListener('resize', onWindowResize);
  window.removeEventListener('pagehide', disposeScene);
  document.removeEventListener('visibilitychange', onVisibilityChange);

  renderer?.setAnimationLoop(null);

  scene?.traverse((obj) => {
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material) {
      if (Array.isArray(obj.material)) {
        obj.material.forEach((m) => m.dispose());
      } else {
        obj.material.dispose();
      }
    }
  });

  snowTexture?.dispose();
  currentTexture?.dispose();
  renderer?.dispose();
}

function animate() {
  if (document.hidden || isDisposed) return;

  const now = performance.now();
  const dt = Math.min((now - lastFrameTime) / 1000, 1 / 30);
  lastFrameTime = now;

  deltaTime.value = dt;
  windGust.value = (Math.sin(now * 0.0006) + 1.0) * 0.005;

  if (snowComputeNode && !prefersReducedMotion) {
    renderer.compute(snowComputeNode);
  }

  // Frame-rate independent velocity damping
  mouseVelocity.value.multiplyScalar(Math.pow(0.92, dt * 60));

  // Subtle 3D camera parallax
  if (!prefersReducedMotion) {
    const targetX = pointerNDC.x * 0.35;
    const targetY = pointerNDC.y * 0.2;
    const lerpAlpha = 1 - Math.exp(-4.0 * dt);
    camera.position.x += (targetX - camera.position.x) * lerpAlpha;
    camera.position.y += (targetY - camera.position.y) * lerpAlpha;
    camera.lookAt(0, 0, 0);
  }

  renderer.render(scene, camera);
}

init();
