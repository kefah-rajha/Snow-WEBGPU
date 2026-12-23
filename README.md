# Arming Sword — Interactive WebGPU & TSL Snow

An atmospheric, portfolio-ready hero experience showcasing a medieval European arming sword with real-time GPU snow simulation powered by **Three.js WebGPU (`r188`)** and **TSL (Three.js Shading Language) Compute Shaders**.

## Highlights

- **100% GPU Snow Simulation:** Instanced particles live in a `StorageInstancedBufferAttribute` updated entirely on the GPU via a TSL Compute Shader (`snowComputeNode`) and rendered in a single `InstancedMesh` draw call.
- **Perspective-Accurate Interaction:** Pointer movement is projected onto each particle's depth plane (`Z`), so foreground bokeh flakes react directly under the cursor with smooth, frame-rate independent momentum.
- **Subtle 3D Camera Parallax:** Smooth damped camera drift reveals depth between the falling snow and the hero blade.
- **Graceful Fallback & Responsive Framing:** Dynamic cover-scaling keeps the sword framed cleanly on ultrawide, desktop, tablet, and portrait mobile screens, with an automatic static hero fallback if WebGPU initialization fails.
- **Accessibility & Performance:** Respects `prefers-reduced-motion`, pauses simulation when the tab is hidden, uses `pagehide` for `bfcache` compatibility, and uses a pinned Three.js import map (`0.188.0`).

## Key Optimizations Applied

| Area | Before | After |
| :--- | :--- | :--- |
| Hero image (`image_optimized.webp`) | Lossless WebP (`~801 KB`) | Lossy WebP q85 (`~41 KB`, **-95%**) |
| Particle distribution | 20,000 across wide volume (`Z < 0` occluded) | 8,000 desktop / 3,500 mobile, 100% in front of blade (`Z > 0.3`) |
| Snowflake shading | Per-pixel `mx_noise_float` + `DoubleSide` | Single `64×64` procedural sprite texture lookup + `FrontSide` |
| Hero material | `transparent: true` (`MeshBasicMaterial`) | Opaque `MeshBasicNodeMaterial` (`transparent: false`) |
| Compute shader | Multiple buffer writes, CPU-constant `gustFactor`, potential `NaN` on zero distance | Single `pData.xyz.assign(pos)`, CPU `windGust` uniform, `safeDist` guard |
| Pointer handling | Per-event `Vector3` allocations, initial `9999` velocity spike | Zero-allocation scratch vectors, `hasPointerMoved` guard, `dt`-scaled damping |

## Run Locally

Because the project uses ES Modules and an import map, serve it over HTTP rather than opening `index.html` directly via `file://`:

```bash
# Option 1: Node
npx serve .

# Option 2: Python
python -m http.server 8000
```

Then open `http://localhost:8000` in a WebGPU-capable browser (Chrome, Edge, or modern Safari).

## Tech Stack

- **Three.js `0.188.0`** (`three/webgpu` & `three/tsl`)
- **Vanilla ES Modules**, **HTML5**, **CSS3**
- **Google Fonts:** `Cinzel Decorative` & `Montserrat`

