/**
 * Self-contained WebGL 3D True-Color Hologram Engine for PINN-Depth.
 *
 * Features:
 * - Full-resolution original RGB UV texturing (preserves authentic colors)
 * - Perspective camera unprojection from 16-bit depth + physics sky mask
 * - Discontinuity edge cutting (separates foreground/midground objects without stretching)
 * - Object depth-range slicing ([depthMin, depthMax]) and auto sky exclusion
 * - Cursor-follow rotation, click-drag 360° orbit, pan, scroll zoom, auto-spin
 * - Sub-pixel GPU 1x1 UV picking for synchronized 3D coordinate inspection (X, Y, Z)
 * - Modes: Solid Relief (True RGB), Point Cloud, Holo Scanline, 4x Pepper's Ghost Pyramid
 */

(function (global) {
  "use strict";

  function mat4Perspective(fovRad, aspect, near, far) {
    const f = 1.0 / Math.tan(fovRad * 0.5);
    const nf = 1.0 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0,
    ]);
  }

  function mat4Multiply(a, b) {
    const out = new Float32Array(16);
    for (let col = 0; col < 4; col++) {
      for (let row = 0; row < 4; row++) {
        out[col * 4 + row] =
          a[0 * 4 + row] * b[col * 4 + 0] +
          a[1 * 4 + row] * b[col * 4 + 1] +
          a[2 * 4 + row] * b[col * 4 + 2] +
          a[3 * 4 + row] * b[col * 4 + 3];
      }
    }
    return out;
  }

  function mat4LookAt(eye, center, up) {
    let zx = eye[0] - center[0];
    let zy = eye[1] - center[1];
    let zz = eye[2] - center[2];
    const zLen = Math.hypot(zx, zy, zz) || 1;
    zx /= zLen; zy /= zLen; zz /= zLen;

    let xx = up[1] * zz - up[2] * zy;
    let xy = up[2] * zx - up[0] * zz;
    let xz = up[0] * zy - up[1] * zx;
    const xLen = Math.hypot(xx, xy, xz) || 1;
    xx /= xLen; xy /= xLen; xz /= xLen;

    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;

    return new Float32Array([
      xx, yx, zx, 0,
      xy, yy, zy, 0,
      xz, yz, zz, 0,
      -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
      -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
      -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
      1,
    ]);
  }

  function mat4RotateZ(angleRad) {
    const c = Math.cos(angleRad);
    const s = Math.sin(angleRad);
    return new Float32Array([
      c, s, 0, 0,
      -s, c, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
    ]);
  }

  function compileShader(gl, type, source) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, source);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error("Shader compile failed: " + log);
    }
    return sh;
  }

  function createProgram(gl, vsSrc, fsSrc) {
    const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(prog);
      throw new Error("Program link failed: " + log);
    }
    return prog;
  }

  const VS_SCENE = `
    attribute vec3 aPos;
    attribute vec2 aUv;
    attribute float aDepth;
    attribute float aShade;

    uniform mat4 uMvp;
    uniform float uPointSize;

    varying vec2 vUv;
    varying float vDepth;
    varying float vShade;
    varying vec3 vWorldPos;

    void main() {
      gl_Position = uMvp * vec4(aPos, 1.0);
      gl_PointSize = max(1.5, uPointSize * (2.6 / max(0.6, gl_Position.w)));
      vUv = aUv;
      vDepth = aDepth;
      vShade = aShade;
      vWorldPos = aPos;
    }
  `;

  const FS_SCENE = `
    precision mediump float;
    uniform sampler2D uTexColor;
    uniform int uHoloStyle;
    uniform float uTime;
    uniform int uIsPoints;

    varying vec2 vUv;
    varying float vDepth;
    varying float vShade;
    varying vec3 vWorldPos;

    void main() {
      if (uIsPoints == 1) {
        vec2 pc = gl_PointCoord - vec2(0.5);
        if (dot(pc, pc) > 0.25) discard;
      }

      vec4 rgb = texture2D(uTexColor, vUv);
      vec3 shaded = clamp(rgb.rgb * vShade, 0.0, 1.0);

      if (uHoloStyle == 2) {
        // Holo Contour Mode: preserve original RGB + crisp cyan elevation scanlines
        float scanWave = 0.5 + 0.5 * sin(vDepth * 55.0 - uTime * 2.2);
        float contour = smoothstep(0.92, 0.99, abs(sin(vDepth * 44.0)));
        vec3 holoCyan = vec3(0.08, 0.85, 1.0);
        vec3 col = shaded * (0.90 + 0.14 * scanWave) + holoCyan * (contour * 0.34);
        gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
      } else {
        gl_FragColor = vec4(shaded, 1.0);
      }
    }
  `;

  const VS_PICK = `
    attribute vec3 aPos;
    attribute vec2 aUv;
    uniform mat4 uMvp;
    uniform float uPointSize;
    varying vec2 vUv;
    void main() {
      gl_Position = uMvp * vec4(aPos, 1.0);
      gl_PointSize = max(3.0, uPointSize * (2.6 / max(0.6, gl_Position.w)));
      vUv = aUv;
    }
  `;

  // Packs UV at 12-bit precision per axis into RGBA8 so picking resolves ~4096x4096
  const FS_PICK = `
    precision highp float;
    varying vec2 vUv;
    void main() {
      float uInt = floor(clamp(vUv.x, 0.0, 1.0) * 4095.0 + 0.5);
      float vInt = floor(clamp(vUv.y, 0.0, 1.0) * 4095.0 + 0.5);
      float r = floor(uInt / 16.0) / 255.0;
      float g = floor(vInt / 16.0) / 255.0;
      float b = (mod(uInt, 16.0) * 16.0 + mod(vInt, 16.0)) / 255.0;
      gl_FragColor = vec4(r, g, b, 1.0);
    }
  `;

  const VS_LINE = `
    attribute vec3 aPos;
    attribute vec4 aColor;
    uniform mat4 uMvp;
    varying vec4 vColor;
    void main() {
      gl_Position = uMvp * vec4(aPos, 1.0);
      vColor = aColor;
    }
  `;

  const FS_LINE = `
    precision mediump float;
    varying vec4 vColor;
    void main() {
      gl_FragColor = vColor;
    }
  `;

  class Hologram3DViewer {
    constructor(canvas, options = {}) {
      this.canvas = canvas;
      this.onHover3D = options.onHover3D || null;
      this.onClick3D = options.onClick3D || null;
      this.onLeave3D = options.onLeave3D || null;
      this.onStatsChange = options.onStatsChange || null;

      const ctxOpts = { antialias: true, alpha: false, preserveDrawingBuffer: false };
      this.gl = canvas.getContext("webgl", ctxOpts) || canvas.getContext("experimental-webgl", ctxOpts);
      if (!this.gl) {
        this.supported = false;
        return;
      }
      this.supported = true;

      this._initGL();
      this._initState();
      this._bindEvents();
      this._startLoop();
    }

    _initGL() {
      const gl = this.gl;
      this.progScene = createProgram(gl, VS_SCENE, FS_SCENE);
      this.progPick = createProgram(gl, VS_PICK, FS_PICK);
      this.progLine = createProgram(gl, VS_LINE, FS_LINE);

      this.vboPos = gl.createBuffer();
      this.vboBgPos = gl.createBuffer();
      this.vboUv = gl.createBuffer();
      this.vboDepth = gl.createBuffer();
      this.vboShade = gl.createBuffer();
      this.iboMesh = gl.createBuffer();
      this.iboBgMesh = gl.createBuffer();
      this.iboPoints = gl.createBuffer();
      this.vboGrid = gl.createBuffer();
      this.vboPins = gl.createBuffer();

      this.texColor = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this.texColor);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

      this.texBgColor = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this.texBgColor);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

      // Offscreen picking FBO (resized dynamically to canvas dimensions)
      this.pickFbo = gl.createFramebuffer();
      this.pickTex = gl.createTexture();
      this.pickDepthRb = gl.createRenderbuffer();
      this.pickWidth = 0;
      this.pickHeight = 0;

      // Scratch canvas for decoding 16-bit depth + sky PNG cleanly
      this._decodeCanvas = document.createElement("canvas");
      this._decodeCtx = this._decodeCanvas.getContext("2d", { willReadFrequently: true });
    }

    _initState() {
      this.gridW = 0;
      this.gridH = 0;
      this.aspect = 1.5;
      this.depthArray = null;
      this.skyArray = null;
      this.rgbSmallArray = null;
      this.bgRgbaArray = null;
      this.bgDepthArray = null;
      this.shadeArray = null;
      this.posArray = null;
      this.bgPosArray = null;
      this._triIndices = null;
      this._bgTriIndices = null;
      this.meshIndexCount = 0;
      this.bgMeshIndexCount = 0;
      this.pointIndexCount = 0;

      // Hologram filtering & rendering options
      this.displayMode = "mesh"; // 'mesh', 'points', 'holo_contour', 'pyramid'
      this.filterSky = false;
      this.depthMin = 0.0;
      this.depthMax = 1.0;
      this.reliefScale = 1.15;
      this.edgeCut = 0.095;

      // Camera & cursor interaction state
      this.baseYaw = 0.0;
      this.basePitch = 0.05;
      this.targetYaw = 0.0;
      this.targetPitch = 0.05;
      this.yaw = 0.0;
      this.pitch = 0.05;
      this.dist = 2.08;
      this.targetDist = 2.08;
      this.panX = 0.0;
      this.panY = 0.0;

      this.followCursor = true;
      this.autoSpin = true;
      this.autoSpinMaxRad = (30 * Math.PI) / 180; // +-30 degrees sweep
      this.autoSpinPhase = 0.0;
      this.autoSpinOffsetYaw = 0.0;
      this.isCursorInside = false;
      this.cursorOffsetYaw = 0.0;
      this.cursorOffsetPitch = 0.0;

      this.isDragging = false;
      this.isPanning = false;
      this.dragMoved = false;
      this.lastMouseX = 0;
      this.lastMouseY = 0;
      this.hoverClientX = -1;
      this.hoverClientY = -1;
      this.lastPickTime = 0;

      // Synchronized 3D coordinates for hover & pins A/B
      this.hoverUv = null; // {u, v}
      this.pinsUv = []; // [{u, v, color}]
      this.startTime = performance.now();
      this.lastFrameTime = this.startTime;
      this.visible = true;
    }

    _bindEvents() {
      const c = this.canvas;

      c.addEventListener("contextmenu", (e) => e.preventDefault());

      c.addEventListener("mousedown", (e) => {
        if (e.button === 2 || e.shiftKey) {
          this.isPanning = true;
        } else if (e.button === 0) {
          this.isDragging = true;
        }
        this.dragMoved = false;
        this.lastMouseX = e.clientX;
        this.lastMouseY = e.clientY;
      });

      window.addEventListener("mousemove", (e) => {
        if (this.isDragging) {
          const dx = e.clientX - this.lastMouseX;
          const dy = e.clientY - this.lastMouseY;
          if (Math.hypot(dx, dy) > 2) this.dragMoved = true;
          this.baseYaw += dx * 0.0075;
          this.basePitch = Math.max(-1.25, Math.min(1.25, this.basePitch + dy * 0.0065));
          this.lastMouseX = e.clientX;
          this.lastMouseY = e.clientY;
        } else if (this.isPanning) {
          const dx = e.clientX - this.lastMouseX;
          const dy = e.clientY - this.lastMouseY;
          if (Math.hypot(dx, dy) > 2) this.dragMoved = true;
          this.panX -= dx * 0.0025 * this.dist;
          this.panY += dy * 0.0025 * this.dist;
          this.lastMouseX = e.clientX;
          this.lastMouseY = e.clientY;
        }
      });

      window.addEventListener("mouseup", () => {
        this.isDragging = false;
        this.isPanning = false;
      });

      c.addEventListener("mousemove", (e) => {
        const rect = c.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return;

        this.isCursorInside = true;
        const nx = ((e.clientX - rect.left) / rect.width) * 2.0 - 1.0;
        const ny = ((e.clientY - rect.top) / rect.height) * 2.0 - 1.0;

        if (this.followCursor && !this.isDragging && !this.isPanning) {
          // Smooth angular orbit directly driven by cursor position
          this.cursorOffsetYaw = nx * 0.34;
          this.cursorOffsetPitch = ny * 0.22;
        }

        this.hoverClientX = e.clientX - rect.left;
        this.hoverClientY = e.clientY - rect.top;

        if (!this.isDragging && !this.isPanning && this.posArray) {
          const now = performance.now();
          if (now - this.lastPickTime >= 35) {
            this.lastPickTime = now;
            const hit = this._pickSurface(this.hoverClientX, this.hoverClientY);
            if (hit) {
              this.hoverUv = { u: hit.u, v: hit.v };
              if (this.onHover3D) this.onHover3D(hit);
            } else {
              this.hoverUv = null;
              if (this.onLeave3D) this.onLeave3D();
            }
          }
        }
      });

      c.addEventListener("mouseleave", () => {
        this.isCursorInside = false;
        this.hoverClientX = -1;
        this.hoverUv = null;
        if (this.followCursor) {
          this.cursorOffsetYaw = 0.0;
          this.cursorOffsetPitch = 0.0;
        }
        if (this.onLeave3D) this.onLeave3D();
      });

      c.addEventListener("click", (e) => {
        if (this.dragMoved || !this.posArray) return;
        const rect = c.getBoundingClientRect();
        const hit = this._pickSurface(e.clientX - rect.left, e.clientY - rect.top);
        if (hit && this.onClick3D) {
          this.onClick3D(hit);
        }
      });

      c.addEventListener("dblclick", () => this.resetCamera());

      c.addEventListener("wheel", (e) => {
        e.preventDefault();
        const factor = e.deltaY > 0 ? 1.09 : 0.91;
        this.targetDist = Math.max(0.95, Math.min(5.2, this.targetDist * factor));
      }, { passive: false });

      // Touch drag support
      let lastTouchDist = null;
      c.addEventListener("touchstart", (e) => {
        if (e.touches.length === 1) {
          this.isDragging = true;
          this.lastMouseX = e.touches[0].clientX;
          this.lastMouseY = e.touches[0].clientY;
        } else if (e.touches.length === 2) {
          this.isDragging = false;
          lastTouchDist = Math.hypot(
            e.touches[0].clientX - e.touches[1].clientX,
            e.touches[0].clientY - e.touches[1].clientY
          );
        }
      }, { passive: true });

      c.addEventListener("touchmove", (e) => {
        if (e.touches.length === 1 && this.isDragging) {
          const dx = e.touches[0].clientX - this.lastMouseX;
          const dy = e.touches[0].clientY - this.lastMouseY;
          this.baseYaw += dx * 0.008;
          this.basePitch = Math.max(-1.25, Math.min(1.25, this.basePitch + dy * 0.007));
          this.lastMouseX = e.touches[0].clientX;
          this.lastMouseY = e.touches[0].clientY;
        } else if (e.touches.length === 2 && lastTouchDist) {
          const d = Math.hypot(
            e.touches[0].clientX - e.touches[1].clientX,
            e.touches[0].clientY - e.touches[1].clientY
          );
          this.targetDist = Math.max(0.95, Math.min(5.2, this.targetDist * (lastTouchDist / Math.max(10, d))));
          lastTouchDist = d;
        }
      }, { passive: true });

      c.addEventListener("touchend", () => {
        this.isDragging = false;
        lastTouchDist = null;
      });
    }

    resetCamera() {
      this.baseYaw = 0.0;
      this.basePitch = 0.05;
      this.autoSpinPhase = 0.0;
      this.autoSpinOffsetYaw = 0.0;
      this.cursorOffsetYaw = 0.0;
      this.cursorOffsetPitch = 0.0;
      this.targetDist = 2.08;
      this.panX = 0.0;
      this.panY = 0.0;
    }

    captureSnapshot() {
      if (!this.supported) return null;
      this._renderFrame();
      return this.canvas.toDataURL("image/png");
    }

    exportPLY() {
      if (!this.posArray || !this._triIndices || !this.rgbSmallArray) return null;
      const nVerts = this.gridW * this.gridH;
      const fgTris = this._triIndices;
      const bgTris = this._bgTriIndices || new Uint16Array(0);
      const fgRgb = this.rgbSmallArray;
      const bgRgb = this.bgRgbaArray || this.rgbSmallArray;

      const fgMap = new Int32Array(nVerts).fill(-1);
      const bgMap = new Int32Array(nVerts).fill(-1);
      const verts = [];
      const faces = [];

      const pushVert = (idx, posSrc, rgbSrc, map) => {
        if (map[idx] >= 0) return map[idx];
        const outIdx = verts.length;
        map[idx] = outIdx;
        const x = posSrc[idx * 3].toFixed(5);
        const y = posSrc[idx * 3 + 1].toFixed(5);
        const z = posSrc[idx * 3 + 2].toFixed(5);
        const r = rgbSrc[idx * 4];
        const g = rgbSrc[idx * 4 + 1];
        const b = rgbSrc[idx * 4 + 2];
        verts.push(`${x} ${y} ${z} ${r} ${g} ${b}`);
        return outIdx;
      };

      for (let t = 0; t < fgTris.length; t += 3) {
        const a = pushVert(fgTris[t], this.posArray, fgRgb, fgMap);
        const b = pushVert(fgTris[t + 1], this.posArray, fgRgb, fgMap);
        const c = pushVert(fgTris[t + 2], this.posArray, fgRgb, fgMap);
        faces.push(`3 ${a} ${b} ${c}`);
      }

      if (this.bgPosArray) {
        for (let t = 0; t < bgTris.length; t += 3) {
          const a = pushVert(bgTris[t], this.bgPosArray, bgRgb, bgMap);
          const b = pushVert(bgTris[t + 1], this.bgPosArray, bgRgb, bgMap);
          const c = pushVert(bgTris[t + 2], this.bgPosArray, bgRgb, bgMap);
          faces.push(`3 ${a} ${b} ${c}`);
        }
      }

      const header = [
        "ply",
        "format ascii 1.0",
        `element vertex ${verts.length}`,
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        `element face ${faces.length}`,
        "property list uchar int vertex_indices",
        "end_header",
      ].join("\n");

      return new Blob([header + "\n" + verts.join("\n") + "\n" + faces.join("\n") + "\n"], {
        type: "application/octet-stream",
      });
    }

    setVisible(isVisible) {
      this.visible = Boolean(isVisible);
    }

    setOptions(opts = {}) {
      let needGeo = false;
      let needIdx = false;
      let needBg = false;

      if (opts.displayMode !== undefined) this.displayMode = opts.displayMode;
      if (opts.followCursor !== undefined) {
        this.followCursor = Boolean(opts.followCursor);
        if (!this.followCursor) {
          this.cursorOffsetYaw = 0.0;
          this.cursorOffsetPitch = 0.0;
        }
      }
      if (opts.autoSpin !== undefined) this.autoSpin = Boolean(opts.autoSpin);
      if (opts.filterSky !== undefined && opts.filterSky !== this.filterSky) {
        this.filterSky = Boolean(opts.filterSky);
        needBg = true;
        needGeo = true;
        needIdx = true;
      }
      if (opts.depthMin !== undefined && opts.depthMin !== this.depthMin) {
        this.depthMin = Number(opts.depthMin);
        needIdx = true;
      }
      if (opts.depthMax !== undefined && opts.depthMax !== this.depthMax) {
        this.depthMax = Number(opts.depthMax);
        needIdx = true;
      }
      if (opts.edgeCut !== undefined && opts.edgeCut !== this.edgeCut) {
        this.edgeCut = Number(opts.edgeCut);
        needBg = true;
        needGeo = true;
        needIdx = true;
      }
      if (opts.reliefScale !== undefined && opts.reliefScale !== this.reliefScale) {
        this.reliefScale = Number(opts.reliefScale);
        needGeo = true;
      }

      if (needBg && this.depthArray) this._rebuildBackgroundLayer();
      if (needGeo && this.depthArray) this._rebuildPositions();
      if (needIdx && this.depthArray) this._rebuildIndices();
    }

    setPins(pinsList) {
      // pinsList: [{relX, relY, color: [r,g,b]}]
      this.pinsUv = (pinsList || []).map((p) => ({
        u: p.relX,
        v: p.relY,
        color: p.color || [0.15, 0.55, 1.0],
      }));
    }

    setExternalHover(relX, relY) {
      if (relX === null || relY === null) {
        this.hoverUv = null;
      } else {
        this.hoverUv = { u: relX, v: relY };
      }
    }

    loadSceneData(originalImgSrc, hologramDataPngSrc) {
      if (!this.supported) return Promise.resolve();

      const loadImage = (src) =>
        new Promise((resolve, reject) => {
          const im = new Image();
          im.crossOrigin = "anonymous";
          im.onload = () => resolve(im);
          im.onerror = reject;
          im.src = src;
        });

      return Promise.all([loadImage(originalImgSrc), loadImage(hologramDataPngSrc)]).then(([origIm, dataIm]) => {
        const gl = this.gl;
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        gl.bindTexture(gl.TEXTURE_2D, this.texColor);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, origIm);

        const gw = dataIm.width;
        const gh = dataIm.height;
        this.gridW = gw;
        this.gridH = gh;
        this.aspect = gw / Math.max(1, gh);

        this._decodeCanvas.width = gw;
        this._decodeCanvas.height = gh;
        this._decodeCtx.drawImage(dataIm, 0, 0);
        const raw = this._decodeCtx.getImageData(0, 0, gw, gh).data;

        const nVerts = gw * gh;
        this.depthArray = new Float32Array(nVerts);
        this.skyArray = new Uint8Array(nVerts);
        this.uvArray = new Float32Array(nVerts * 2);

        for (let y = 0; y < gh; y++) {
          for (let x = 0; x < gw; x++) {
            const idx = y * gw + x;
            const p = idx * 4;
            const u16 = (raw[p] << 8) | raw[p + 1];
            this.depthArray[idx] = u16 / 65535.0;
            this.skyArray[idx] = raw[p + 2] > 127 ? 1 : 0;
            this.uvArray[idx * 2] = x / Math.max(1, gw - 1);
            this.uvArray[idx * 2 + 1] = y / Math.max(1, gh - 1);
          }
        }

        gl.bindBuffer(gl.ARRAY_BUFFER, this.vboUv);
        gl.bufferData(gl.ARRAY_BUFFER, this.uvArray, gl.STATIC_DRAW);

        gl.bindBuffer(gl.ARRAY_BUFFER, this.vboDepth);
        gl.bufferData(gl.ARRAY_BUFFER, this.depthArray, gl.STATIC_DRAW);

        // Sample RGB at grid resolution for fast depth-aware background inpainting
        this._decodeCtx.drawImage(origIm, 0, 0, gw, gh);
        this.rgbSmallArray = new Uint8ClampedArray(this._decodeCtx.getImageData(0, 0, gw, gh).data);

        this._rebuildBackgroundLayer();
        this._rebuildPositions();
        this._rebuildIndices();
        this._buildFloorGrid();
      });
    }

    _computeVertexXYZ(u, v, d) {
      const relief = this.reliefScale;
      const zMin = 1.15;
      const zSpan = 1.45 * relief;
      const zMid = zMin + 0.5 * zSpan;
      const zCam = zMin + d * zSpan;

      const nx = (u - 0.5) * 2.0;
      const ny = -(v - 0.5) * (2.0 / Math.max(0.25, this.aspect));

      const px = nx * (zCam / 1.55);
      const py = ny * (zCam / 1.55);
      const pz = zMid - zCam;
      return [px, py, pz];
    }

    queryCoordAtUV(u, v) {
      if (!this.depthArray || !this.gridW || !this.gridH) return null;
      const uc = Math.max(0, Math.min(1, u));
      const vc = Math.max(0, Math.min(1, v));
      const x = Math.min(this.gridW - 1, Math.round(uc * (this.gridW - 1)));
      const y = Math.min(this.gridH - 1, Math.round(vc * (this.gridH - 1)));
      const idx = y * this.gridW + x;
      const d = this.depthArray[idx];
      const isSky = this.skyArray[idx] === 1;
      const xyz = this._computeVertexXYZ(uc, vc, d);
      return {
        u: uc,
        v: vc,
        depth: d,
        isSky,
        worldPos: xyz,
      };
    }

    _rebuildBackgroundLayer() {
      const gl = this.gl;
      const gw = this.gridW;
      const gh = this.gridH;
      const dArr = this.depthArray;
      const sArr = this.skyArray;
      const rgb = this.rgbSmallArray;
      if (!dArr || !rgb || !gw || !gh) return;

      const nVerts = gw * gh;
      const validSrc = new Uint8Array(nVerts);
      for (let i = 0; i < nVerts; i++) {
        validSrc[i] = (sArr[i] === 1 && this.filterSky) ? 0 : 1;
      }

      // 1. O(N) separable sliding-window maximum depth dilation to bridge locally behind foreground edges
      const rDilate = 8;
      const tmpMax = new Float32Array(nVerts);
      const dilMax = new Float32Array(nVerts);
      const deque = new Int32Array(Math.max(gw, gh));

      for (let y = 0; y < gh; y++) {
        const row = y * gw;
        let head = 0, tail = 0;
        for (let x = 0; x < gw + rDilate; x++) {
          if (x < gw) {
            const idx = row + x;
            const val = validSrc[idx] ? dArr[idx] : -1.0;
            if (val >= 0.0) {
              while (tail > head && dArr[row + deque[tail - 1]] <= val) tail--;
              deque[tail++] = x;
            }
          }
          const outX = x - rDilate;
          if (outX >= 0) {
            while (head < tail && deque[head] < outX - rDilate) head++;
            tmpMax[row + outX] = head < tail ? dArr[row + deque[head]] : dArr[row + outX];
          }
        }
      }

      for (let x = 0; x < gw; x++) {
        let head = 0, tail = 0;
        for (let y = 0; y < gh + rDilate; y++) {
          if (y < gh) {
            const idx = y * gw + x;
            const val = validSrc[idx] ? tmpMax[idx] : -1.0;
            if (val >= 0.0) {
              while (tail > head && tmpMax[deque[tail - 1] * gw + x] <= val) tail--;
              deque[tail++] = y;
            }
          }
          const outY = y - rDilate;
          if (outY >= 0) {
            while (head < tail && deque[head] < outY - rDilate) head++;
            const outIdx = outY * gw + x;
            dilMax[outIdx] = head < tail ? tmpMax[deque[head] * gw + x] : dArr[outIdx];
          }
        }
      }

      // Light 3-pass smoothing on dilated depth, clamped >= d + 0.004 so backplate sits cleanly behind
      let bufA = dilMax;
      let bufB = tmpMax;
      for (let pass = 0; pass < 3; pass++) {
        for (let y = 0; y < gh; y++) {
          for (let x = 0; x < gw; x++) {
            let sum = 0.0;
            let cnt = 0;
            for (let dy = -1; dy <= 1; dy++) {
              const yy = y + dy;
              if (yy < 0 || yy >= gh) continue;
              for (let dx = -1; dx <= 1; dx++) {
                const xx = x + dx;
                if (xx < 0 || xx >= gw) continue;
                const idx = yy * gw + xx;
                if (validSrc[idx]) {
                  sum += bufA[idx];
                  cnt++;
                }
              }
            }
            bufB[y * gw + x] = cnt > 0 ? sum / cnt : bufA[y * gw + x];
          }
        }
        const swap = bufA;
        bufA = bufB;
        bufB = swap;
      }

      this.bgDepthArray = new Float32Array(nVerts);
      for (let i = 0; i < nVerts; i++) {
        this.bgDepthArray[i] = Math.min(1.0, Math.max(dArr[i] + 0.004, bufA[i]));
      }

      // 2. Mark foreground-side edge/occluded pixels that need background color inpainting
      const needInfill = new Uint8Array(nVerts);
      const jumpThresh = Math.min(0.024, this.edgeCut * 0.45);
      for (let y = 0; y < gh; y++) {
        const row = y * gw;
        for (let x = 0; x < gw; x++) {
          const i = row + x;
          if (!validSrc[i]) continue;
          if (this.bgDepthArray[i] - dArr[i] > jumpThresh) {
            needInfill[i] = 1;
            continue;
          }
          const di = dArr[i];
          if (
            (x > 0 && validSrc[i - 1] && dArr[i - 1] - di > jumpThresh) ||
            (x + 1 < gw && validSrc[i + 1] && dArr[i + 1] - di > jumpThresh) ||
            (y > 0 && validSrc[i - gw] && dArr[i - gw] - di > jumpThresh) ||
            (y + 1 < gh && validSrc[i + gw] && dArr[i + gw] - di > jumpThresh)
          ) {
            needInfill[i] = 1;
          }
        }
      }

      // 3. Depth-weighted directional propagation + boundary-mirrored texture synthesis
      const bgR = new Float32Array(nVerts);
      const bgG = new Float32Array(nVerts);
      const bgB = new Float32Array(nVerts);
      const bgW = new Float32Array(nVerts);
      const srcD = new Float32Array(nVerts);
      const srcX = new Int16Array(nVerts).fill(-1);
      const srcY = new Int16Array(nVerts).fill(-1);

      for (let y = 0; y < gh; y++) {
        for (let x = 0; x < gw; x++) {
          const i = y * gw + x;
          if (validSrc[i] && !needInfill[i]) {
            bgR[i] = rgb[i * 4];
            bgG[i] = rgb[i * 4 + 1];
            bgB[i] = rgb[i * 4 + 2];
            bgW[i] = 1.0;
            srcD[i] = dArr[i];
            srcX[i] = x;
            srcY[i] = y;
          }
        }
      }

      const fwdOffsets = [-1, -gw, -gw - 1, -gw + 1];
      const bwdOffsets = [1, gw, gw + 1, gw - 1];

      const stepPixel = (x, y, offsets) => {
        const i = y * gw + x;
        if (!needInfill[i]) return;
        let sumR = 0.0, sumG = 0.0, sumB = 0.0, sumW = 0.0;
        let maxW = 0.0, bestD = 0.0, bestAx = srcX[i], bestAy = srcY[i];
        for (let k = 0; k < offsets.length; k++) {
          const nb = i + offsets[k];
          if (nb < 0 || nb >= nVerts) continue;
          const nbx = nb % gw;
          if (Math.abs(nbx - x) > 1) continue;
          const w = bgW[nb];
          if (w <= 0.0) continue;
          const weight = w * (0.75 + 0.25 * srcD[nb]);
          sumR += bgR[nb] * weight;
          sumG += bgG[nb] * weight;
          sumB += bgB[nb] * weight;
          sumW += weight;
          if (w > maxW) {
            maxW = w;
            bestD = srcD[nb];
            bestAx = srcX[nb];
            bestAy = srcY[nb];
          }
        }
        if (sumW > 0.0) {
          if (bgW[i] > 0.0) {
            const curW = bgW[i] * (0.75 + 0.25 * srcD[i]);
            sumR += bgR[i] * curW;
            sumG += bgG[i] * curW;
            sumB += bgB[i] * curW;
            sumW += curW;
          }
          bgR[i] = sumR / sumW;
          bgG[i] = sumG / sumW;
          bgB[i] = sumB / sumW;
          bgW[i] = Math.max(bgW[i], maxW * 0.72);
          srcD[i] = Math.max(srcD[i], bestD);
          if (bestAx >= 0) {
            srcX[i] = bestAx;
            srcY[i] = bestAy;
          }
        }
      };

      for (let iter = 0; iter < 3; iter++) {
        for (let y = 0; y < gh; y++) {
          for (let x = 0; x < gw; x++) stepPixel(x, y, fwdOffsets);
        }
        for (let y = gh - 1; y >= 0; y--) {
          for (let x = gw - 1; x >= 0; x--) stepPixel(x, y, bwdOffsets);
        }
      }

      // Sample reflected background texture across the discontinuity boundary to preserve natural detail
      for (let y = 0; y < gh; y++) {
        for (let x = 0; x < gw; x++) {
          const i = y * gw + x;
          if (!needInfill[i] || bgW[i] <= 0.0 || srcX[i] < 0) continue;
          const mx = Math.max(0, Math.min(gw - 1, 2 * srcX[i] - x));
          const my = Math.max(0, Math.min(gh - 1, 2 * srcY[i] - y));
          const mIdx = my * gw + mx;
          if (validSrc[mIdx] && !needInfill[mIdx]) {
            bgR[i] = bgR[i] * 0.42 + rgb[mIdx * 4] * 0.58;
            bgG[i] = bgG[i] * 0.42 + rgb[mIdx * 4 + 1] * 0.58;
            bgB[i] = bgB[i] * 0.42 + rgb[mIdx * 4 + 2] * 0.58;
          }
        }
      }

      // Light 25% blend at edges so mirrored texture stays crisp without harsh seams
      for (let y = 1; y < gh - 1; y++) {
        for (let x = 1; x < gw - 1; x++) {
          const i = y * gw + x;
          if (!needInfill[i] || bgW[i] <= 0.0) continue;
          let sr = 0.0, sg = 0.0, sb = 0.0, cnt = 0;
          const nbs = [i - 1, i + 1, i - gw, i + gw];
          for (let k = 0; k < 4; k++) {
            const nb = nbs[k];
            if (bgW[nb] > 0.0) {
              sr += bgR[nb];
              sg += bgG[nb];
              sb += bgB[nb];
              cnt++;
            }
          }
          if (cnt > 0) {
            bgR[i] = bgR[i] * 0.72 + (sr / cnt) * 0.28;
            bgG[i] = bgG[i] * 0.72 + (sg / cnt) * 0.28;
            bgB[i] = bgB[i] * 0.72 + (sb / cnt) * 0.28;
          }
        }
      }

      const bgRgba = new Uint8Array(nVerts * 4);
      for (let i = 0; i < nVerts; i++) {
        const p = i * 4;
        if (bgW[i] > 0.0) {
          bgRgba[p] = Math.max(0, Math.min(255, Math.round(bgR[i])));
          bgRgba[p + 1] = Math.max(0, Math.min(255, Math.round(bgG[i])));
          bgRgba[p + 2] = Math.max(0, Math.min(255, Math.round(bgB[i])));
        } else {
          bgRgba[p] = rgb[p];
          bgRgba[p + 1] = rgb[p + 1];
          bgRgba[p + 2] = rgb[p + 2];
        }
        bgRgba[p + 3] = 255;
      }
      this.bgRgbaArray = bgRgba;

      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.bindTexture(gl.TEXTURE_2D, this.texBgColor);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gw, gh, 0, gl.RGBA, gl.UNSIGNED_BYTE, bgRgba);

      // 4. Subtle per-vertex ambient occlusion + relief shading
      this.shadeArray = new Float32Array(nVerts);
      for (let y = 0; y < gh; y++) {
        const ym = Math.max(0, y - 1);
        const yp = Math.min(gh - 1, y + 1);
        for (let x = 0; x < gw; x++) {
          const xm = Math.max(0, x - 1);
          const xp = Math.min(gw - 1, x + 1);
          const i = y * gw + x;
          const dCenter = dArr[i];
          const dAvg =
            (dArr[ym * gw + x] + dArr[yp * gw + x] + dArr[y * gw + xm] + dArr[y * gw + xp]) * 0.25;
          const ao = 1.0 - Math.max(0.0, dCenter - dAvg) * 1.5;
          const gx = dArr[y * gw + xp] - dArr[y * gw + xm];
          const gy = dArr[yp * gw + x] - dArr[ym * gw + x];
          const light = Math.max(-0.06, Math.min(0.06, (-gx * 0.65 - gy * 0.65) * 0.5));
          this.shadeArray[i] = Math.max(0.84, Math.min(1.05, ao + light));
        }
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vboShade);
      gl.bufferData(gl.ARRAY_BUFFER, this.shadeArray, gl.STATIC_DRAW);
    }

    _rebuildPositions() {
      const gl = this.gl;
      const gw = this.gridW;
      const gh = this.gridH;
      const nVerts = gw * gh;
      this.posArray = new Float32Array(nVerts * 3);
      this.bgPosArray = this.bgDepthArray ? new Float32Array(nVerts * 3) : null;

      for (let i = 0; i < nVerts; i++) {
        const u = this.uvArray[i * 2];
        const v = this.uvArray[i * 2 + 1];
        const d = this.depthArray[i];
        const xyz = this._computeVertexXYZ(u, v, d);
        this.posArray[i * 3] = xyz[0];
        this.posArray[i * 3 + 1] = xyz[1];
        this.posArray[i * 3 + 2] = xyz[2];

        if (this.bgPosArray) {
          const bxyz = this._computeVertexXYZ(u, v, this.bgDepthArray[i]);
          this.bgPosArray[i * 3] = bxyz[0];
          this.bgPosArray[i * 3 + 1] = bxyz[1];
          this.bgPosArray[i * 3 + 2] = bxyz[2];
        }
      }

      gl.bindBuffer(gl.ARRAY_BUFFER, this.vboPos);
      gl.bufferData(gl.ARRAY_BUFFER, this.posArray, gl.STATIC_DRAW);

      if (this.bgPosArray) {
        gl.bindBuffer(gl.ARRAY_BUFFER, this.vboBgPos);
        gl.bufferData(gl.ARRAY_BUFFER, this.bgPosArray, gl.STATIC_DRAW);
      }
    }

    _rebuildIndices() {
      const gl = this.gl;
      const gw = this.gridW;
      const gh = this.gridH;
      const dArr = this.depthArray;
      const bgDArr = this.bgDepthArray || dArr;
      const sArr = this.skyArray;
      const nVerts = gw * gh;

      const valid = new Uint8Array(nVerts);
      let validCount = 0;
      let skyRemoved = 0;

      for (let i = 0; i < nVerts; i++) {
        if (sArr[i] === 1 && this.filterSky) {
          skyRemoved++;
          continue;
        }
        const d = dArr[i];
        if (d >= this.depthMin && d <= this.depthMax) {
          valid[i] = 1;
          validCount++;
        }
      }

      // Build point cloud indices
      const ptIdx = new Uint16Array(validCount);
      let pCursor = 0;
      for (let i = 0; i < nVerts; i++) {
        if (valid[i]) ptIdx[pCursor++] = i;
      }
      this.pointIndexCount = validCount;
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.iboPoints);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, ptIdx, gl.STATIC_DRAW);

      // Build edge-discontinuity-cut triangle mesh indices and track seam gaps
      const maxTris = (gw - 1) * (gh - 1) * 2;
      const triBuf = new Uint16Array(maxTris * 3);
      const seam = new Uint8Array(nVerts);
      let tCursor = 0;
      const cut = this.edgeCut;

      for (let y = 0; y < gh - 1; y++) {
        const row0 = y * gw;
        const row1 = (y + 1) * gw;
        for (let x = 0; x < gw - 1; x++) {
          const tl = row0 + x;
          const tr = tl + 1;
          const bl = row1 + x;
          const br = bl + 1;

          // Triangle 1: tl, bl, tr
          if (valid[tl] && valid[bl] && valid[tr]) {
            const dMax = Math.max(dArr[tl], dArr[bl], dArr[tr]);
            const dMin = Math.min(dArr[tl], dArr[bl], dArr[tr]);
            if (dMax - dMin <= cut) {
              triBuf[tCursor++] = tl;
              triBuf[tCursor++] = bl;
              triBuf[tCursor++] = tr;
            } else {
              seam[tl] = seam[bl] = seam[tr] = 1;
            }
          }

          // Triangle 2: tr, bl, br
          if (valid[tr] && valid[bl] && valid[br]) {
            const dMax = Math.max(dArr[tr], dArr[bl], dArr[br]);
            const dMin = Math.min(dArr[tr], dArr[bl], dArr[br]);
            if (dMax - dMin <= cut) {
              triBuf[tCursor++] = tr;
              triBuf[tCursor++] = bl;
              triBuf[tCursor++] = br;
            } else {
              seam[tr] = seam[bl] = seam[br] = 1;
            }
          }
        }
      }

      this.meshIndexCount = tCursor;
      this._triIndices = triBuf.subarray(0, tCursor);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.iboMesh);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, this._triIndices, gl.STATIC_DRAW);

      // Dilate seam zones so the background infill mesh spans smoothly behind cut edges
      const rSeam = 8;
      const tmpZone = new Uint8Array(nVerts);
      const bgZone = new Uint8Array(nVerts);
      for (let y = 0; y < gh; y++) {
        const row = y * gw;
        let count = 0;
        for (let x = 0; x < Math.min(gw, rSeam + 1); x++) count += seam[row + x];
        for (let x = 0; x < gw; x++) {
          if (count > 0) tmpZone[row + x] = 1;
          const left = x - rSeam;
          const right = x + rSeam + 1;
          if (left >= 0) count -= seam[row + left];
          if (right < gw) count += seam[row + right];
        }
      }
      for (let x = 0; x < gw; x++) {
        let count = 0;
        for (let y = 0; y < Math.min(gh, rSeam + 1); y++) count += tmpZone[y * gw + x];
        for (let y = 0; y < gh; y++) {
          if (count > 0) bgZone[y * gw + x] = 1;
          const top = y - rSeam;
          const bot = y + rSeam + 1;
          if (top >= 0) count -= tmpZone[top * gw + x];
          if (bot < gh) count += tmpZone[bot * gw + x];
        }
      }

      const bgTriBuf = new Uint16Array(maxTris * 3);
      let bgCursor = 0;
      const bgCut = Math.max(0.65, cut * 5.0);
      for (let y = 0; y < gh - 1; y++) {
        const row0 = y * gw;
        const row1 = (y + 1) * gw;
        for (let x = 0; x < gw - 1; x++) {
          const tl = row0 + x;
          const tr = tl + 1;
          const bl = row1 + x;
          const br = bl + 1;

          if (valid[tl] && valid[bl] && valid[tr] && (bgZone[tl] || bgZone[bl] || bgZone[tr])) {
            const bMax = Math.max(bgDArr[tl], bgDArr[bl], bgDArr[tr]);
            const bMin = Math.min(bgDArr[tl], bgDArr[bl], bgDArr[tr]);
            if (bMax - bMin <= bgCut) {
              bgTriBuf[bgCursor++] = tl;
              bgTriBuf[bgCursor++] = bl;
              bgTriBuf[bgCursor++] = tr;
            }
          }
          if (valid[tr] && valid[bl] && valid[br] && (bgZone[tr] || bgZone[bl] || bgZone[br])) {
            const bMax = Math.max(bgDArr[tr], bgDArr[bl], bgDArr[br]);
            const bMin = Math.min(bgDArr[tr], bgDArr[bl], bgDArr[br]);
            if (bMax - bMin <= bgCut) {
              bgTriBuf[bgCursor++] = tr;
              bgTriBuf[bgCursor++] = bl;
              bgTriBuf[bgCursor++] = br;
            }
          }
        }
      }

      this.bgMeshIndexCount = bgCursor;
      this._bgTriIndices = bgTriBuf.subarray(0, bgCursor);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.iboBgMesh);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, this._bgTriIndices, gl.STATIC_DRAW);

      if (this.onStatsChange) {
        this.onStatsChange({
          visiblePoints: validCount,
          totalPoints: nVerts,
          triangles: Math.floor(tCursor / 3),
          skyRemovedPct: Number(((skyRemoved / Math.max(1, nVerts)) * 100).toFixed(1)),
        });
      }
    }

    _buildFloorGrid() {
      const gl = this.gl;
      const floorY = -(1.15 / Math.max(0.4, this.aspect)) - 0.14;
      const extent = 1.35;
      const lines = 12;
      const data = [];

      const pushSeg = (x1, y1, z1, x2, y2, z2, r, g, b, a) => {
        data.push(x1, y1, z1, r, g, b, a, x2, y2, z2, r, g, b, a);
      };

      for (let i = 0; i <= lines; i++) {
        const t = -extent + (2 * extent * i) / lines;
        const alpha = i === lines / 2 ? 0.34 : 0.14;
        pushSeg(t, floorY, -extent, t, floorY, extent, 0.2, 0.78, 0.98, alpha);
        pushSeg(-extent, floorY, t, extent, floorY, t, 0.2, 0.78, 0.98, alpha);
      }

      // Subtle holographic spatial axis triad near front-left corner
      const ox = -extent, oy = floorY + 0.01, oz = extent;
      pushSeg(ox, oy, oz, ox + 0.32, oy, oz, 0.95, 0.35, 0.35, 0.75); // X
      pushSeg(ox, oy, oz, ox, oy + 0.32, oz, 0.25, 0.92, 0.55, 0.75); // Y
      pushSeg(ox, oy, oz, ox, oy, oz - 0.32, 0.22, 0.76, 1.0, 0.85);  // Z

      const arr = new Float32Array(data);
      this.gridVertexCount = data.length / 7;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vboGrid);
      gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
    }

    _resizeCanvasIfNeeded() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const displayW = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
      const displayH = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
      if (this.canvas.width !== displayW || this.canvas.height !== displayH) {
        this.canvas.width = displayW;
        this.canvas.height = displayH;
      }
      return { w: this.canvas.width, h: this.canvas.height, dpr };
    }

    _ensurePickFbo(w, h) {
      const gl = this.gl;
      if (this.pickWidth === w && this.pickHeight === h) return;
      this.pickWidth = w;
      this.pickHeight = h;

      gl.bindTexture(gl.TEXTURE_2D, this.pickTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

      gl.bindRenderbuffer(gl.RENDERBUFFER, this.pickDepthRb);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, w, h);

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.pickFbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.pickTex, 0);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.pickDepthRb);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }

    _computeMVP(aspect) {
      const eyeX = this.panX + this.dist * Math.cos(this.pitch) * Math.sin(this.yaw);
      const eyeY = this.panY + this.dist * Math.sin(this.pitch);
      const eyeZ = this.dist * Math.cos(this.pitch) * Math.cos(this.yaw);

      const proj = mat4Perspective((46 * Math.PI) / 180, aspect, 0.05, 30.0);
      const view = mat4LookAt([eyeX, eyeY, eyeZ], [this.panX, this.panY, 0], [0, 1, 0]);
      return mat4Multiply(proj, view);
    }

    _pickSurface(cssX, cssY) {
      if (!this.supported || !this.posArray || this.displayMode === "pyramid") return null;
      const gl = this.gl;
      const w = this.canvas.width;
      const h = this.canvas.height;
      if (w < 2 || h < 2) return null;

      this._ensurePickFbo(w, h);
      const dprX = (cssX / Math.max(1, this.canvas.clientWidth)) * w;
      const dprY = (cssY / Math.max(1, this.canvas.clientHeight)) * h;
      const px = Math.max(0, Math.min(w - 1, Math.floor(dprX)));
      const py = Math.max(0, Math.min(h - 1, Math.floor(h - 1 - dprY)));

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.pickFbo);
      gl.viewport(0, 0, w, h);
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(px, py, 1, 1);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);

      const mvp = this._computeMVP(w / h);
      gl.useProgram(this.progPick);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.progPick, "uMvp"), false, mvp);
      gl.uniform1f(gl.getUniformLocation(this.progPick, "uPointSize"), Math.max(4.5, (w / Math.max(120, this.gridW)) * 1.4));

      const locPos = gl.getAttribLocation(this.progPick, "aPos");
      const locUv = gl.getAttribLocation(this.progPick, "aUv");
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vboUv);
      gl.enableVertexAttribArray(locUv);
      gl.vertexAttribPointer(locUv, 2, gl.FLOAT, false, 0, 0);

      if (this.displayMode === "points" && this.pointIndexCount > 0) {
        gl.bindBuffer(gl.ARRAY_BUFFER, this.vboPos);
        gl.enableVertexAttribArray(locPos);
        gl.vertexAttribPointer(locPos, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.iboPoints);
        gl.drawElements(gl.POINTS, this.pointIndexCount, gl.UNSIGNED_SHORT, 0);
      } else {
        if (this.bgMeshIndexCount > 0 && this.bgPosArray) {
          gl.bindBuffer(gl.ARRAY_BUFFER, this.vboBgPos);
          gl.enableVertexAttribArray(locPos);
          gl.vertexAttribPointer(locPos, 3, gl.FLOAT, false, 0, 0);
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.iboBgMesh);
          gl.drawElements(gl.TRIANGLES, this.bgMeshIndexCount, gl.UNSIGNED_SHORT, 0);
        }
        if (this.meshIndexCount > 0) {
          gl.bindBuffer(gl.ARRAY_BUFFER, this.vboPos);
          gl.enableVertexAttribArray(locPos);
          gl.vertexAttribPointer(locPos, 3, gl.FLOAT, false, 0, 0);
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.iboMesh);
          gl.drawElements(gl.TRIANGLES, this.meshIndexCount, gl.UNSIGNED_SHORT, 0);
        }
      }

      const pixel = new Uint8Array(4);
      gl.readPixels(px, py, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
      gl.disable(gl.SCISSOR_TEST);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);

      if (pixel[3] < 200) return null;

      const uInt = (pixel[0] << 4) | (pixel[2] >> 4);
      const vInt = (pixel[1] << 4) | (pixel[2] & 0x0f);
      const u = uInt / 4095.0;
      const v = vInt / 4095.0;
      return this.queryCoordAtUV(u, v);
    }

    _drawMarkers(mvp) {
      const markers = [];
      if (this.hoverUv) {
        markers.push({ u: this.hoverUv.u, v: this.hoverUv.v, color: [0.15, 0.92, 1.0, 0.95], r: 0.032 });
      }
      this.pinsUv.forEach((p) => {
        markers.push({ u: p.u, v: p.v, color: [p.color[0], p.color[1], p.color[2], 1.0], r: 0.044 });
      });
      if (markers.length === 0) return;

      const gl = this.gl;
      const lineVerts = [];
      for (const m of markers) {
        const q = this.queryCoordAtUV(m.u, m.v);
        if (!q) continue;
        const [x, y, z] = q.worldPos;
        const [cr, cg, cb, ca] = m.color;
        const s = m.r;
        // 3D crosshair + normal laser stem projecting toward camera
        lineVerts.push(x - s, y, z, cr, cg, cb, ca, x + s, y, z, cr, cg, cb, ca);
        lineVerts.push(x, y - s, z, cr, cg, cb, ca, x, y + s, z, cr, cg, cb, ca);
        lineVerts.push(x, y, z, cr, cg, cb, ca, x, y, z + s * 2.2, 1.0, 1.0, 1.0, ca);
      }
      if (lineVerts.length === 0) return;

      gl.useProgram(this.progLine);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.progLine, "uMvp"), false, mvp);
      const locPos = gl.getAttribLocation(this.progLine, "aPos");
      const locCol = gl.getAttribLocation(this.progLine, "aColor");
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vboPins);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lineVerts), gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(locPos);
      gl.vertexAttribPointer(locPos, 3, gl.FLOAT, false, 28, 0);
      gl.enableVertexAttribArray(locCol);
      gl.vertexAttribPointer(locCol, 4, gl.FLOAT, false, 28, 12);
      gl.drawArrays(gl.LINES, 0, lineVerts.length / 7);
    }

    _drawScenePass(mvp, elapsedSec) {
      const gl = this.gl;

      // 1. Subtle holographic coordinate floor grid
      if (this.gridVertexCount > 0 && this.displayMode !== "pyramid") {
        gl.useProgram(this.progLine);
        gl.uniformMatrix4fv(gl.getUniformLocation(this.progLine, "uMvp"), false, mvp);
        const locPos = gl.getAttribLocation(this.progLine, "aPos");
        const locCol = gl.getAttribLocation(this.progLine, "aColor");
        gl.bindBuffer(gl.ARRAY_BUFFER, this.vboGrid);
        gl.enableVertexAttribArray(locPos);
        gl.vertexAttribPointer(locPos, 3, gl.FLOAT, false, 28, 0);
        gl.enableVertexAttribArray(locCol);
        gl.vertexAttribPointer(locCol, 4, gl.FLOAT, false, 28, 12);
        gl.drawArrays(gl.LINES, 0, this.gridVertexCount);
      }

      // 2. Main 3D true-color geometry
      const isPoints = this.displayMode === "points";
      const holoStyle = this.displayMode === "holo_contour" ? 2 : 0;

      gl.useProgram(this.progScene);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.progScene, "uMvp"), false, mvp);
      gl.uniform1f(gl.getUniformLocation(this.progScene, "uTime"), elapsedSec);
      gl.uniform1i(gl.getUniformLocation(this.progScene, "uHoloStyle"), holoStyle);
      gl.uniform1i(gl.getUniformLocation(this.progScene, "uIsPoints"), isPoints ? 1 : 0);
      gl.uniform1f(
        gl.getUniformLocation(this.progScene, "uPointSize"),
        Math.max(2.6, (this.canvas.width / Math.max(120, this.gridW)) * 1.15)
      );

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.texColor);
      gl.uniform1i(gl.getUniformLocation(this.progScene, "uTexColor"), 0);

      const locPos = gl.getAttribLocation(this.progScene, "aPos");
      const locUv = gl.getAttribLocation(this.progScene, "aUv");
      const locDepth = gl.getAttribLocation(this.progScene, "aDepth");
      const locShade = gl.getAttribLocation(this.progScene, "aShade");

      gl.bindBuffer(gl.ARRAY_BUFFER, this.vboUv);
      gl.enableVertexAttribArray(locUv);
      gl.vertexAttribPointer(locUv, 2, gl.FLOAT, false, 0, 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.vboDepth);
      gl.enableVertexAttribArray(locDepth);
      gl.vertexAttribPointer(locDepth, 1, gl.FLOAT, false, 0, 0);

      if (locShade >= 0 && this.shadeArray) {
        gl.bindBuffer(gl.ARRAY_BUFFER, this.vboShade);
        gl.enableVertexAttribArray(locShade);
        gl.vertexAttribPointer(locShade, 1, gl.FLOAT, false, 0, 0);
      }

      if (isPoints && this.pointIndexCount > 0) {
        gl.bindBuffer(gl.ARRAY_BUFFER, this.vboPos);
        gl.enableVertexAttribArray(locPos);
        gl.vertexAttribPointer(locPos, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.iboPoints);
        gl.drawElements(gl.POINTS, this.pointIndexCount, gl.UNSIGNED_SHORT, 0);
      } else {
        // Draw background infill layer first to fill disocclusion gaps behind foreground edges
        if (this.bgMeshIndexCount > 0 && this.bgPosArray) {
          gl.bindTexture(gl.TEXTURE_2D, this.texBgColor);
          gl.bindBuffer(gl.ARRAY_BUFFER, this.vboBgPos);
          gl.enableVertexAttribArray(locPos);
          gl.vertexAttribPointer(locPos, 3, gl.FLOAT, false, 0, 0);
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.iboBgMesh);
          gl.drawElements(gl.TRIANGLES, this.bgMeshIndexCount, gl.UNSIGNED_SHORT, 0);
        }
        if (this.meshIndexCount > 0) {
          gl.bindTexture(gl.TEXTURE_2D, this.texColor);
          gl.bindBuffer(gl.ARRAY_BUFFER, this.vboPos);
          gl.enableVertexAttribArray(locPos);
          gl.vertexAttribPointer(locPos, 3, gl.FLOAT, false, 0, 0);
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.iboMesh);
          gl.drawElements(gl.TRIANGLES, this.meshIndexCount, gl.UNSIGNED_SHORT, 0);
        }
      }

      if (this.displayMode !== "pyramid") {
        this._drawMarkers(mvp);
      }
    }

    _renderFrame() {
      if (!this.supported || !this.visible) return;
      const { w, h } = this._resizeCanvasIfNeeded();
      if (w < 4 || h < 4) return;

      const now = performance.now();
      const elapsed = (now - this.startTime) * 0.001;
      const dt = Math.min(0.05, Math.max(0.0, (now - this.lastFrameTime) * 0.001));
      this.lastFrameTime = now;

      const cursorSteering = this.followCursor && this.isCursorInside;
      if (this.autoSpin && !this.isDragging && !this.isPanning && !cursorSteering) {
        this.autoSpinPhase += dt * 1.1;
        this.autoSpinOffsetYaw = Math.sin(this.autoSpinPhase) * this.autoSpinMaxRad;
      } else if (!this.autoSpin || cursorSteering) {
        this.autoSpinOffsetYaw *= 0.88;
        if (Math.abs(this.autoSpinOffsetYaw) < 0.0005) this.autoSpinOffsetYaw = 0.0;
      }

      const combinedYawOffset = Math.max(
        -this.autoSpinMaxRad,
        Math.min(this.autoSpinMaxRad, this.autoSpinOffsetYaw + this.cursorOffsetYaw)
      );
      this.targetYaw = this.baseYaw + combinedYawOffset;
      this.targetPitch = Math.max(-1.25, Math.min(1.25, this.basePitch + this.cursorOffsetPitch));

      // Smooth spring damping
      this.yaw += (this.targetYaw - this.yaw) * 0.14;
      this.pitch += (this.targetPitch - this.pitch) * 0.14;
      this.dist += (this.targetDist - this.dist) * 0.16;

      const gl = this.gl;
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.disable(gl.SCISSOR_TEST);
      gl.enable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

      if (this.displayMode === "pyramid") {
        // Pure pitch-black 4-quadrant Pepper's Ghost Hologram Pyramid layout
        gl.clearColor(0.0, 0.0, 0.0, 1.0);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        if (!this.posArray) return;

        const size = Math.floor(Math.min(w, h) * 0.34);
        const cx = Math.floor(w * 0.5);
        const cy = Math.floor(h * 0.5);
        const gap = Math.floor(size * 0.42);
        const mvpBase = this._computeMVP(1.0);

        const quadrants = [
          { vx: cx - size / 2, vy: cy + gap, yawOff: 0.0, rotZ: 0.0 },
          { vx: cx - size / 2, vy: cy - gap - size, yawOff: Math.PI, rotZ: Math.PI },
          { vx: cx - gap - size, vy: cy - size / 2, yawOff: -Math.PI * 0.5, rotZ: Math.PI * 0.5 },
          { vx: cx + gap, vy: cy - size / 2, yawOff: Math.PI * 0.5, rotZ: -Math.PI * 0.5 },
        ];

        const savedYaw = this.yaw;
        for (const q of quadrants) {
          gl.viewport(Math.floor(q.vx), Math.floor(q.vy), size, size);
          this.yaw = savedYaw + q.yawOff;
          const mvpQ = mat4Multiply(mat4RotateZ(q.rotZ), this._computeMVP(1.0));
          this._drawScenePass(mvpQ, elapsed);
        }
        this.yaw = savedYaw;
        gl.viewport(0, 0, w, h);
        return;
      }

      gl.viewport(0, 0, w, h);
      gl.clearColor(0.025, 0.052, 0.11, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      if (!this.posArray) return;
      const mvp = this._computeMVP(w / h);
      this._drawScenePass(mvp, elapsed);
    }

    _startLoop() {
      const tick = () => {
        this._renderFrame();
        this._rafId = requestAnimationFrame(tick);
      };
      this._rafId = requestAnimationFrame(tick);
    }
  }

  global.Hologram3DViewer = Hologram3DViewer;
})(window);
